from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import ValidationError

from app.dashscope import DashScopeTempFileStore, DashScopeVisionClient
from app.errors import PipelineError
from app.models import BoundaryRefineResult, CoarseCandidateResult
from app.video import FrameSampler, VideoMetadata


@dataclass(frozen=True)
class PromptParts:
    system_prompt: str
    user_context: str


PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATE_FILES = {
    "coarse_candidate": {
        "system_prompt": PROMPTS_DIR / "coarse_candidate_system.md",
        "user_context": PROMPTS_DIR / "coarse_candidate_user_context.md",
    },
    "boundary_refine": {
        "system_prompt": PROMPTS_DIR / "boundary_refine_system.md",
        "user_context": PROMPTS_DIR / "boundary_refine_user_context.md",
    },
}


class PromptTemplateLoader:
    @classmethod
    def load(cls, template_name: str, **context: str) -> PromptParts:
        return PromptParts(
            system_prompt=cls._read(template_name, "system_prompt"),
            user_context=cls._read(template_name, "user_context").format_map(context),
        )

    @classmethod
    def _read(cls, template_name: str, part_name: str) -> str:
        try:
            path = PROMPT_TEMPLATE_FILES[template_name][part_name]
        except KeyError as exc:
            raise PipelineError("PROMPT_TEMPLATE_NOT_FOUND", f"Unknown prompt template {template_name}/{part_name}") from exc
        return path.read_text(encoding="utf-8").strip()


class CoarseCandidateTool:
    def __init__(self, metadata: VideoMetadata, sampler: FrameSampler, store: DashScopeTempFileStore, vision: DashScopeVisionClient):
        self.metadata = metadata
        self.sampler = sampler
        self.store = store
        self.vision = vision

    async def run(self, query: str) -> CoarseCandidateResult:
        logger.info("进入阶段一：秒级粗召回")
        frames = self.sampler.sample_coarse()
        urls = await self.store.upload_many([frame.path for frame in frames], model=self.vision.model)
        prompt = self._prompt(query)
        response = await self.vision.analyze_video_frames(
            urls,
            [frame.timecode for frame in frames],
            prompt.system_prompt,
            prompt.user_context,
        )
        result = parse_model_json(response, CoarseCandidateResult)
        clamped = self._clamp_candidate_result(result)
        logger.info(
            "粗召回完成："
            f"开始区间 {clamped.start_left} 到 {clamped.start_right}，"
            f"结束区间 {clamped.end_left} 到 {clamped.end_right}"
        )
        return clamped

    def _prompt(self, query: str) -> PromptParts:
        return PromptTemplateLoader.load(
            "coarse_candidate",
            query=query,
            video_end_timecode=self.metadata.frame_to_timecode(self.metadata.frame_count - 1),
        )

    def _clamp_candidate_result(self, result: CoarseCandidateResult) -> CoarseCandidateResult:
        if not all([result.start_left, result.start_right, result.end_left, result.end_right]):
            raise PipelineError("NO_CANDIDATE_FOUND", "Model did not return a coarse boundary interval")

        return CoarseCandidateResult(
            start_left=self._clamp_timecode(result.start_left),
            start_right=self._clamp_timecode(result.start_right),
            end_left=self._clamp_timecode(result.end_left),
            end_right=self._clamp_timecode(result.end_right),
        )

    def _clamp_timecode(self, timecode: str) -> str:
        return self.metadata.frame_to_timecode(self.metadata.timecode_to_frame(timecode))


class BoundaryRefineTool:
    MIDDLE_CONTEXT_MAX_FRAMES = 10

    def __init__(self, metadata: VideoMetadata, sampler: FrameSampler, store: DashScopeTempFileStore, vision: DashScopeVisionClient):
        self.metadata = metadata
        self.sampler = sampler
        self.store = store
        self.vision = vision

    async def run_round(
        self,
        query: str,
        left_interval: tuple[int, int],
        right_interval: tuple[int, int],
    ) -> BoundaryRefineResult:
        logger.info(
            "进入阶段二：边界细化，"
            f"左区间 {self.metadata.frame_to_timecode(left_interval[0])} 到 {self.metadata.frame_to_timecode(left_interval[1])}，"
            f"右区间 {self.metadata.frame_to_timecode(right_interval[0])} 到 {self.metadata.frame_to_timecode(right_interval[1])}"
        )
        start_frames = self._sample_boundary_zoom(left_interval, prefix="start")
        middle_frames = self._sample_middle_context(left_interval, right_interval)
        end_frames = self._sample_boundary_zoom(right_interval, prefix="end")
        frames = self._merge_sampled_frames(start_frames, middle_frames, end_frames)
        frame_notes = self._frame_notes(frames, middle_frames)
        urls = await self.store.upload_many([frame.path for frame in frames], model=self.vision.model)
        prompt = self._prompt(query, left_interval, right_interval)
        response = await self.vision.analyze_video_frames(
            urls,
            [frame.timecode for frame in frames],
            prompt.system_prompt,
            prompt.user_context,
            frame_notes=frame_notes,
        )
        result = parse_model_json(response, BoundaryRefineResult)
        logger.info(
            "边界细化返回："
            f"开始区间 {result.start_left} 到 {result.start_right}，"
            f"结束区间 {result.end_left} 到 {result.end_right}"
        )
        return result

    def _prompt(
        self,
        query: str,
        left_interval: tuple[int, int],
        right_interval: tuple[int, int],
    ) -> PromptParts:
        return PromptTemplateLoader.load(
            "boundary_refine",
            query=query,
            video_end_timecode=self.metadata.frame_to_timecode(self.metadata.frame_count - 1),
            left_interval_start=self.metadata.frame_to_timecode(left_interval[0]),
            left_interval_end=self.metadata.frame_to_timecode(left_interval[1]),
            right_interval_start=self.metadata.frame_to_timecode(right_interval[0]),
            right_interval_end=self.metadata.frame_to_timecode(right_interval[1]),
        )

    def _sample_boundary_zoom(self, interval: tuple[int, int], prefix: str) -> list[Any]:
        indices = self.boundary_zoom_indices(interval)
        guard_step = self._guard_step(self._probe_indices(*interval, count=6))
        start, end = interval
        logger.debug(
            f"边界 zoom 抽帧：前缀={prefix}，"
            f"区间={self.metadata.frame_to_timecode(start)} 到 {self.metadata.frame_to_timecode(end)}，"
            f"探测步长={guard_step}，抽取 {len(indices)} 张"
        )
        return self.sampler.sample_frames(indices, prefix=prefix)

    def boundary_zoom_interval(self, interval: tuple[int, int]) -> tuple[int, int]:
        indices = self.boundary_zoom_indices(interval)
        return indices[0], indices[-1]

    def boundary_zoom_indices(self, interval: tuple[int, int]) -> list[int]:
        start, end = interval
        probe_indices = self._probe_indices(start, end, count=6)
        guard_step = self._guard_step(probe_indices)
        indices = [probe_indices[0] - guard_step, *probe_indices, probe_indices[-1] + guard_step]
        return self._clamp_unique(indices)

    def _merge_sampled_frames(self, *frame_groups: list[Any]) -> list[Any]:
        frames_by_index: dict[int, Any] = {}
        input_count = 0
        for frame_group in frame_groups:
            for frame in frame_group:
                input_count += 1
                frames_by_index.setdefault(frame.frame_index, frame)

        frames = [frames_by_index[index] for index in sorted(frames_by_index)]
        if len(frames) != input_count:
            logger.debug(f"边界细化抽帧去重：{input_count} -> {len(frames)} 张")
        return frames

    def _frame_notes(self, frames: list[Any], middle_frames: list[Any]) -> list[str | None]:
        middle_indices = {frame.frame_index for frame in middle_frames}
        return ["片段上下文帧" if frame.frame_index in middle_indices else None for frame in frames]

    def _sample_middle_context(self, left_interval: tuple[int, int], right_interval: tuple[int, int]) -> list[Any]:
        start = left_interval[1] + 1
        end = right_interval[0] - 1
        if start > end:
            logger.debug("边界区间之间没有可用的中间稀疏上下文帧")
            return []
        indices = self._middle_context_indices(start, end)
        logger.debug(
            "中间上下文抽帧：仅抽取整秒锚点，"
            f"窗口={self.metadata.frame_to_timecode(start)} 到 {self.metadata.frame_to_timecode(end)}，"
            f"上限={self.MIDDLE_CONTEXT_MAX_FRAMES}，抽取 {len(indices)} 张"
        )
        return self.sampler.sample_frames(indices, prefix="middle")

    def _middle_context_indices(self, start: int, end: int) -> list[int]:
        start, end = self._normalize_interval(start, end)
        first_second_frame = ((start + self.metadata.fps_base - 1) // self.metadata.fps_base) * self.metadata.fps_base
        second_indices = list(range(first_second_frame, end + 1, self.metadata.fps_base))
        if len(second_indices) > self.MIDDLE_CONTEXT_MAX_FRAMES:
            second_indices = self._sparse_indices(second_indices, self.MIDDLE_CONTEXT_MAX_FRAMES)
        return self._clamp_unique(second_indices)

    def _sparse_indices(self, indices: list[int], count: int) -> list[int]:
        if count <= 0 or not indices:
            return []
        if len(indices) <= count:
            return indices
        step = (len(indices) - 1) / max(1, count - 1)
        positions = [round(i * step) for i in range(count)]
        return [indices[position] for position in sorted(set(positions))]

    def _probe_indices(self, start: int, end: int, count: int) -> list[int]:
        start, end = self._normalize_interval(start, end)
        if end == start:
            return [start]
        step = (end - start) / max(1, count - 1)
        return sorted(set(round(start + i * step) for i in range(count)))

    def _guard_step(self, probe_indices: list[int]) -> int:
        if len(probe_indices) < 2:
            return 1
        return max(1, probe_indices[1] - probe_indices[0])

    def _clamp_unique(self, indices: list[int]) -> list[int]:
        clamped = [max(0, min(index, self.metadata.frame_count - 1)) for index in indices]
        return sorted(set(clamped))

    def _normalize_interval(self, start: int, end: int) -> tuple[int, int]:
        start = max(0, min(start, self.metadata.frame_count - 1))
        end = max(0, min(end, self.metadata.frame_count - 1))
        if start > end:
            start, end = end, start
        return start, end


def parse_model_json(raw: str, model_type: type[Any]) -> Any:
    logger.debug("开始解析 VLM 返回的 JSON")
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise PipelineError("MODEL_JSON_PARSE_FAILED", f"Model did not return JSON: {raw[:500]}") from exc
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as nested_exc:
            raise PipelineError("MODEL_JSON_PARSE_FAILED", f"Failed to parse model JSON: {raw[:500]}") from nested_exc

    try:
        parsed = model_type.model_validate(payload)
        logger.debug("VLM JSON 解析成功")
        return parsed
    except ValidationError as exc:
        raise PipelineError("MODEL_JSON_PARSE_FAILED", f"Model JSON schema mismatch: {exc}") from exc
