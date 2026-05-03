from app.agent import PipelineController
from app.config import Settings
from app.dashscope import DashScopeVisionClient
from app.tools import BoundaryRefineTool, CoarseCandidateTool


class DummyFrame:
    def __init__(self, frame_index: int):
        self.frame_index = frame_index
        self.timecode = str(frame_index)
        self.path = f"{frame_index}.jpg"


class DummyMetadata:
    def __init__(self, fps_base: int = 30, frame_count: int = 3000):
        self.fps_base = fps_base
        self.frame_count = frame_count

    def frame_to_timecode(self, frame_index: int) -> str:
        frame_index = max(0, min(frame_index, self.frame_count - 1))
        total_seconds = frame_index // self.fps_base
        ff = frame_index % self.fps_base
        hh = total_seconds // 3600
        mm = (total_seconds % 3600) // 60
        ss = total_seconds % 60
        return f"{hh:02d}:{mm:02d}:{ss:02d}+{ff:02d}"

    def timecode_to_frame(self, timecode: str) -> int:
        clock, frame = timecode.split("+")
        hh, mm, ss = [int(part) for part in clock.split(":")]
        return ((hh * 3600 + mm * 60 + ss) * self.fps_base) + int(frame)


class DummySampler:
    def sample_frames(self, frame_indices: list[int], prefix: str = "frame") -> list[int]:
        return frame_indices


class DummyFrameSampler:
    def __init__(self, metadata: DummyMetadata):
        self.metadata = metadata

    def sample_frames(self, frame_indices: list[int], prefix: str = "frame") -> list[DummyFrame]:
        return [DummyFrame(frame_index) for frame_index in frame_indices]


def make_tool() -> BoundaryRefineTool:
    return BoundaryRefineTool(DummyMetadata(), DummySampler(), store=None, vision=None)


def make_frame_tool() -> BoundaryRefineTool:
    metadata = DummyMetadata()
    return BoundaryRefineTool(metadata, DummyFrameSampler(metadata), store=None, vision=None)


def test_middle_context_short_interval_includes_whole_second_frame() -> None:
    tool = make_tool()

    indices = tool._sample_middle_context((156, 162), (210, 216))

    assert 180 in indices
    assert len(indices) <= BoundaryRefineTool.MIDDLE_CONTEXT_MAX_FRAMES
    assert all(163 <= index <= 209 for index in indices)


def test_middle_context_without_whole_second_returns_empty() -> None:
    tool = make_tool()

    indices = tool._sample_middle_context((120, 150), (180, 210))

    assert indices == []


def test_middle_context_long_interval_is_capped_at_ten_frames() -> None:
    tool = make_tool()

    indices = tool._sample_middle_context((0, 15), (1800, 1830))

    assert len(indices) == BoundaryRefineTool.MIDDLE_CONTEXT_MAX_FRAMES
    assert all(index % tool.metadata.fps_base == 0 for index in indices)
    assert all(16 <= index <= 1799 for index in indices)


def test_middle_context_returns_empty_when_no_internal_window() -> None:
    tool = make_tool()

    indices = tool._sample_middle_context((90, 100), (101, 120))

    assert indices == []


def test_merge_sampled_frames_deduplicates_and_sorts_globally() -> None:
    tool = make_tool()

    frames = tool._merge_sampled_frames(
        [DummyFrame(174), DummyFrame(175), DummyFrame(180), DummyFrame(181)],
        [DummyFrame(181), DummyFrame(184), DummyFrame(187), DummyFrame(209)],
        [DummyFrame(204), DummyFrame(210), DummyFrame(216)],
    )

    assert [frame.frame_index for frame in frames] == [174, 175, 180, 181, 184, 187, 204, 209, 210, 216]


def test_refine_round_sampling_skips_subsecond_middle_context() -> None:
    tool = make_frame_tool()

    start_frames = tool._sample_boundary_zoom((150, 180), prefix="start")
    middle_frames = tool._sample_middle_context((150, 180), (210, 240))
    end_frames = tool._sample_boundary_zoom((210, 240), prefix="end")
    frames = tool._merge_sampled_frames(start_frames, middle_frames, end_frames)

    assert [frame.frame_index for frame in frames] == [
        144,
        150,
        156,
        162,
        168,
        174,
        180,
        186,
        204,
        210,
        216,
        222,
        228,
        234,
        240,
        246,
    ]


def test_boundary_zoom_interval_includes_guard_frames() -> None:
    tool = make_frame_tool()

    assert tool.boundary_zoom_interval((150, 180)) == (144, 186)


def test_controller_accepts_boundary_refine_guard_frame_result() -> None:
    metadata = DummyMetadata()
    controller = PipelineController(settings=None)

    interval = controller._interval_from_timecodes(
        metadata,
        "00:00:01+24",
        "00:00:02+00",
        fallback=(60, 90),
        clamp_bounds=(54, 96),
    )

    assert interval == (54, 60)


def test_pipeline_result_aggregates_stage_usage_costs() -> None:
    settings = Settings(
        _env_file=None,
        DASHSCOPE_API_KEY="test-key",
        DASHSCOPE_COARSE_CANDIDATE_MODEL="coarse-model",
        DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K=0.5,
        DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K=0.25,
        DASHSCOPE_BOUNDARY_REFINE_MODEL="boundary-model",
        DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K=0.1,
        DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K=0.2,
    )
    coarse_vision = DashScopeVisionClient(settings, stage="coarse_candidate")
    boundary_vision = DashScopeVisionClient(settings, stage="boundary_refine")
    coarse_vision.input_tokens = 2000
    coarse_vision.output_tokens = 3000
    boundary_vision.input_tokens = 4000
    boundary_vision.output_tokens = 5000

    result = PipelineController(settings=settings)._pipeline_result(
        start_timecode="00:00:01+00",
        end_timecode="00:00:02+00",
        fps=30,
        confidence=0.0,
        boundary_verified=True,
        vlm_calls=2,
        visions=[coarse_vision, boundary_vision],
    )

    assert result.input_tokens == 6000
    assert result.output_tokens == 8000
    assert result.total_tokens == 14000
    assert result.input_cost_cny == 1.4
    assert result.output_cost_cny == 1.75
    assert result.total_cost_cny == 3.15


def test_frame_notes_marks_only_middle_context_frames() -> None:
    tool = make_frame_tool()

    frames = [DummyFrame(150), DummyFrame(180), DummyFrame(210)]
    middle_frames = [DummyFrame(180)]

    assert tool._frame_notes(frames, middle_frames) == [None, "片段上下文帧", None]


def test_refine_prompt_treats_matching_video_tail_as_closed_endpoint() -> None:
    tool = make_frame_tool()

    prompt = tool._prompt("露出后背", (210, 216), (270, 299))

    assert "结束边界按优先级决策" in prompt.system_prompt
    assert "如果结束边界密集采样帧一直稳定匹配到整段视频最后一帧" in prompt.system_prompt
    assert "end_left/end_right 都填最后一张稳定匹配帧" in prompt.system_prompt
    assert "不要在全匹配的结束边界密集采样区间里反复寻找不存在的“不匹配”帧" in prompt.system_prompt


def test_prompts_require_explicit_per_frame_analysis() -> None:
    metadata = DummyMetadata()
    coarse_tool = CoarseCandidateTool(metadata, sampler=None, store=None, vision=None)
    refine_tool = BoundaryRefineTool(metadata, sampler=None, store=None, vision=None)

    required_text = "不要用“同上”“类似上一帧”“无明显变化”等省略写法代替本帧分析"

    assert required_text in coarse_tool._prompt("目标").system_prompt
    assert required_text in refine_tool._prompt("目标", (0, 30), (60, 90)).system_prompt
