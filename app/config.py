from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    dashscope_api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    dashscope_coarse_candidate_model: str = Field(default="", alias="DASHSCOPE_COARSE_CANDIDATE_MODEL")
    dashscope_boundary_refine_model: str = Field(default="", alias="DASHSCOPE_BOUNDARY_REFINE_MODEL")
    dashscope_upload_concurrency: int = Field(default=4, alias="DASHSCOPE_UPLOAD_CONCURRENCY")
    dashscope_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="DASHSCOPE_BASE_URL",
    )
    dashscope_coarse_candidate_input_price_cny_per_1k: float = Field(
        default=-1.0,
        alias="DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K",
    )
    dashscope_coarse_candidate_output_price_cny_per_1k: float = Field(
        default=-1.0,
        alias="DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K",
    )
    dashscope_boundary_refine_input_price_cny_per_1k: float = Field(
        default=-1.0,
        alias="DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K",
    )
    dashscope_boundary_refine_output_price_cny_per_1k: float = Field(
        default=-1.0,
        alias="DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K",
    )
    frame_image_max_side: int = Field(default=640, alias="FRAME_IMAGE_MAX_SIDE")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_stage_dashscope_settings(self) -> "Settings":
        missing = []
        if not self.dashscope_coarse_candidate_model.strip():
            missing.append("DASHSCOPE_COARSE_CANDIDATE_MODEL")
        if not self.dashscope_boundary_refine_model.strip():
            missing.append("DASHSCOPE_BOUNDARY_REFINE_MODEL")

        price_fields = {
            "DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K": self.dashscope_coarse_candidate_input_price_cny_per_1k,
            "DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K": self.dashscope_coarse_candidate_output_price_cny_per_1k,
            "DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K": self.dashscope_boundary_refine_input_price_cny_per_1k,
            "DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K": self.dashscope_boundary_refine_output_price_cny_per_1k,
        }
        missing.extend(name for name, value in price_fields.items() if value < 0)
        if missing:
            raise ValueError(f"Missing or invalid DashScope stage settings: {', '.join(missing)}")
        return self

    def model_for_stage(self, stage: str) -> str:
        if stage == "coarse_candidate":
            return self.dashscope_coarse_candidate_model
        if stage == "boundary_refine":
            return self.dashscope_boundary_refine_model
        raise ValueError(f"Unknown DashScope stage: {stage}")

    def input_price_for_stage(self, stage: str) -> float:
        if stage == "coarse_candidate":
            return self.dashscope_coarse_candidate_input_price_cny_per_1k
        if stage == "boundary_refine":
            return self.dashscope_boundary_refine_input_price_cny_per_1k
        raise ValueError(f"Unknown DashScope stage: {stage}")

    def output_price_for_stage(self, stage: str) -> float:
        if stage == "coarse_candidate":
            return self.dashscope_coarse_candidate_output_price_cny_per_1k
        if stage == "boundary_refine":
            return self.dashscope_boundary_refine_output_price_cny_per_1k
        raise ValueError(f"Unknown DashScope stage: {stage}")
