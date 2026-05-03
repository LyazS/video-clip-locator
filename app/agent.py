from __future__ import annotations

from loguru import logger

from app.config import Settings
from app.dashscope import DashScopeTempFileStore, DashScopeVisionClient
from app.errors import PipelineError
from app.models import BoundaryRefineResult, CoarseCandidateResult, PipelineResult
from app.tools import BoundaryRefineTool, CoarseCandidateTool
from app.video import FrameSampler, VideoMetadata


class PipelineController:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def run(
        self,
        video_path: str,
        query: str,
        max_vlm_calls: int = 12,
    ) -> PipelineResult:
        logger.info("初始化定位控制器")
        metadata = VideoMetadata(video_path)
        sampler = FrameSampler(metadata, frame_image_max_side=self.settings.frame_image_max_side)
        try:
            # 临时文件存储负责把采样帧上传到 DashScope 可访问的位置；
            # 两个阶段使用独立 VLM client，以便分别配置模型和 token 费率。
            store = DashScopeTempFileStore(self.settings)
            coarse_vision = DashScopeVisionClient(self.settings, stage="coarse_candidate")
            boundary_vision = DashScopeVisionClient(self.settings, stage="boundary_refine")
            visions = [coarse_vision, boundary_vision]

            # 粗召回工具先在全视频范围内找出最可能匹配 query 的候选片段。
            coarse_tool = CoarseCandidateTool(metadata, sampler, store, coarse_vision)

            vlm_calls = 0

            # 第一次 VLM 调用做“粗定位”：根据用户 query 和全局采样帧，
            # 返回目标片段开始/结束边界所在的两个秒级区间。
            coarse = await coarse_tool.run(query)
            vlm_calls += 1

            run_boundary_refine = True
            if not run_boundary_refine:
                logger.info("阶段一调试模式：跳过边界细化，直接输出粗召回边界区间")
                return self._pipeline_result(
                    start_timecode=coarse.start_right,
                    end_timecode=coarse.end_left,
                    coarse=coarse,
                    fps=metadata.fps_base,
                    confidence=0.0,
                    boundary_verified=False,
                    vlm_calls=vlm_calls,
                    visions=visions,
                )

            boundary_tool = BoundaryRefineTool(metadata, sampler, store, boundary_vision)

            # 阶段一已经返回两个边界区间，阶段二直接在这两个区间内继续细化。
            left_interval, right_interval = self._initial_intervals(metadata, coarse)
            logger.debug(
                f"初始边界区间：左={metadata.frame_to_timecode(left_interval[0])} 到 {metadata.frame_to_timecode(left_interval[1])}，"
                f"右={metadata.frame_to_timecode(right_interval[0])} 到 {metadata.frame_to_timecode(right_interval[1])}"
            )

            final_result: BoundaryRefineResult | None = None
            no_improvement_rounds = 0
            while vlm_calls < max_vlm_calls:
                logger.info(f"开始第 {vlm_calls} 次之后的边界细化轮次，已用 VLM 调用 {vlm_calls}/{max_vlm_calls}")

                # 保存本轮开始前的左右搜索区间，用于后面判断 VLM 是否真的把范围缩小了。
                # left_interval 表示“候选片段开始边界”可能落入的帧范围；
                # right_interval 表示“候选片段结束边界”可能落入的帧范围。
                previous = (left_interval, right_interval)
                left_allowed_interval = boundary_tool.boundary_zoom_interval(left_interval)
                right_allowed_interval = boundary_tool.boundary_zoom_interval(right_interval)

                # 将当前边界搜索区间、用户查询和采样帧交给 VLM。
                # 工具会要求模型分别判断开始/结束边界更可能位于哪个子区间，
                # 因此多轮调用会形成“粗召回 -> 边界二分/收窄 -> 精确帧”的闭环。
                result = await boundary_tool.run_round(query, left_interval, right_interval)
                vlm_calls += 1

                # VLM 返回的是时间码区间，但循环内部用帧号做比较和收敛判断。
                # _interval_from_timecodes 会处理三类保护：
                # 1. 模型未给出某侧区间时沿用 fallback；
                # 2. start/end 顺序反了时自动交换；
                # 3. 模型给出的时间码越过本轮实际 zoom 采样范围时夹回采样范围内。
                left_interval = self._interval_from_timecodes(
                    metadata,
                    result.start_left,
                    result.start_right,
                    fallback=left_interval,
                    clamp_bounds=left_allowed_interval,
                )
                right_interval = self._interval_from_timecodes(
                    metadata,
                    result.end_left,
                    result.end_right,
                    fallback=right_interval,
                    clamp_bounds=right_allowed_interval,
                )

                # 保留最后一次 VLM 的结构化结果。若循环因预算耗尽或无改进退出，
                # 后面仍可用当前左右区间推导最佳 start/end。
                final_result = result

                # 只要左边界或右边界任一侧区间宽度缩小，就认为本轮有进展。
                # 如果模型连续返回同样宽度的区间，说明它已经无法从当前采样信息里继续细分，
                # 继续消耗 VLM 调用通常不会改善结果。
                improved = self._width(left_interval) < self._width(previous[0]) or self._width(right_interval) < self._width(previous[1])
                no_improvement_rounds = 0 if improved else no_improvement_rounds + 1
                logger.debug(
                    f"边界区间更新：左宽度 {self._width(previous[0])}->{self._width(left_interval)}，"
                    f"右宽度 {self._width(previous[1])}->{self._width(right_interval)}，"
                    f"连续未缩小次数={no_improvement_rounds}"
                )

                # 当左右两侧搜索区间都小于等于 1 帧，继续细化已没有实际空间。
                # left_interval[1] 是开始边界的右端，right_interval[0] 是结束边界的左端。
                if self._width(left_interval) <= 1 and self._width(right_interval) <= 1:
                    logger.info("边界已验证，输出最终结果")
                    return self._pipeline_result(
                        start_timecode=metadata.frame_to_timecode(left_interval[1]),
                        end_timecode=metadata.frame_to_timecode(right_interval[0]),
                        boundary_interval=self._boundary_interval_from_frames(metadata, left_interval, right_interval),
                        fps=metadata.fps_base,
                        confidence=0.0,
                        boundary_verified=True,
                        vlm_calls=vlm_calls,
                        visions=visions,
                    )

                # 给模型一次波动空间：单轮没缩小可能只是采样点或判断不稳定；
                # 连续两轮没有任何边界缩小，再退出以避免在同一范围里空转。
                if no_improvement_rounds >= 2:
                    logger.warning("边界连续两轮未缩小，停止细化")
                    break

            if final_result is not None:
                logger.info("达到停止条件，输出当前最佳边界结果")
                return self._pipeline_result(
                    start_timecode=metadata.frame_to_timecode(left_interval[1]),
                    end_timecode=metadata.frame_to_timecode(right_interval[0]),
                    boundary_interval=self._boundary_interval_from_frames(metadata, left_interval, right_interval),
                    fps=metadata.fps_base,
                    confidence=0.0,
                    boundary_verified=False,
                    vlm_calls=vlm_calls,
                    visions=visions,
                )

            logger.warning("没有进入边界细化结果，回退输出粗召回边界区间")
            return self._pipeline_result(
                start_timecode=coarse.start_right,
                end_timecode=coarse.end_left,
                coarse=coarse,
                fps=metadata.fps_base,
                confidence=0.0,
                boundary_verified=False,
                vlm_calls=vlm_calls,
                visions=visions,
            )
        finally:
            sampler.close()

    def _initial_intervals(self, metadata: VideoMetadata, coarse: CoarseCandidateResult) -> tuple[tuple[int, int], tuple[int, int]]:
        left_interval = (
            metadata.timecode_to_frame(coarse.start_left),
            metadata.timecode_to_frame(coarse.start_right),
        )
        right_interval = (
            metadata.timecode_to_frame(coarse.end_left),
            metadata.timecode_to_frame(coarse.end_right),
        )
        return self._normalize_interval(left_interval), self._normalize_interval(right_interval)

    def _interval_from_timecodes(
        self,
        metadata: VideoMetadata,
        start_timecode: str,
        end_timecode: str,
        fallback: tuple[int, int],
        clamp_bounds: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        if not start_timecode or not end_timecode:
            return fallback
        start = metadata.timecode_to_frame(start_timecode)
        end = metadata.timecode_to_frame(end_timecode)
        if start > end:
            start, end = end, start
        clamp_start, clamp_end = clamp_bounds or fallback
        start = max(clamp_start, min(start, clamp_end))
        end = max(clamp_start, min(end, clamp_end))
        return (start, end)

    def _boundary_interval_from_frames(
        self,
        metadata: VideoMetadata,
        left_interval: tuple[int, int],
        right_interval: tuple[int, int],
    ) -> CoarseCandidateResult:
        return CoarseCandidateResult(
            start_left=metadata.frame_to_timecode(left_interval[0]),
            start_right=metadata.frame_to_timecode(left_interval[1]),
            end_left=metadata.frame_to_timecode(right_interval[0]),
            end_right=metadata.frame_to_timecode(right_interval[1]),
        )

    def _width(self, interval: tuple[int, int]) -> int:
        return max(0, interval[1] - interval[0])

    def _normalize_interval(self, interval: tuple[int, int]) -> tuple[int, int]:
        start, end = interval
        if start > end:
            start, end = end, start
        return (start, end)

    def _pipeline_result(
        self,
        start_timecode: str,
        end_timecode: str,
        fps: int,
        confidence: float,
        boundary_verified: bool,
        vlm_calls: int,
        visions: list[DashScopeVisionClient],
        coarse: CoarseCandidateResult | None = None,
        boundary_interval: CoarseCandidateResult | None = None,
    ) -> PipelineResult:
        output_interval = boundary_interval or coarse
        input_tokens = sum(vision.input_tokens for vision in visions)
        output_tokens = sum(vision.output_tokens for vision in visions)
        input_cost_cny = sum(vision.input_cost_cny for vision in visions)
        output_cost_cny = sum(vision.output_cost_cny for vision in visions)
        return PipelineResult(
            start_timecode=start_timecode,
            end_timecode=end_timecode,
            start_left=output_interval.start_left if output_interval else None,
            start_right=output_interval.start_right if output_interval else None,
            end_left=output_interval.end_left if output_interval else None,
            end_right=output_interval.end_right if output_interval else None,
            fps=fps,
            confidence=confidence,
            boundary_verified=boundary_verified,
            vlm_calls=vlm_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            input_cost_cny=round(input_cost_cny, 6),
            output_cost_cny=round(output_cost_cny, 6),
            total_cost_cny=round(input_cost_cny + output_cost_cny, 6),
        )
