from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class FrameSample(BaseModel):
    frame_index: int
    timecode: str
    path: Path


class CoarseCandidateResult(BaseModel):
    start_left: str
    start_right: str
    end_left: str
    end_right: str


class BoundaryRefineResult(BaseModel):
    start_left: str
    start_right: str
    end_left: str
    end_right: str


class PipelineResult(BaseModel):
    start_timecode: str
    end_timecode: str
    start_left: str | None = None
    start_right: str | None = None
    end_left: str | None = None
    end_right: str | None = None
    fps: int
    confidence: float
    boundary_verified: bool
    vlm_calls: int
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_cost_cny: float = 0.0
    output_cost_cny: float = 0.0
    total_cost_cny: float = 0.0
