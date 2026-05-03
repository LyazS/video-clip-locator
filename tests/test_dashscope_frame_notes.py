import pytest
from pydantic import ValidationError

from app.config import Settings
from app.dashscope import DashScopeVisionClient


def test_format_frame_timestamp_text_includes_optional_note() -> None:
    assert DashScopeVisionClient._format_frame_timestamp_text("00:00:05+00", None) == "时间戳：00:00:05+00"
    assert (
        DashScopeVisionClient._format_frame_timestamp_text("00:00:06+00", "片段上下文帧")
        == "时间戳：00:00:06+00；说明：片段上下文帧"
    )


def test_cost_uses_configured_token_prices() -> None:
    settings = Settings(
        _env_file=None,
        DASHSCOPE_API_KEY="test-key",
        DASHSCOPE_BOUNDARY_REFINE_MODEL="boundary-model",
        DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K=0.5,
        DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K=0.25,
        DASHSCOPE_COARSE_CANDIDATE_MODEL="coarse-model",
        DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K=1.0,
        DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K=1.0,
    )
    client = DashScopeVisionClient(settings, stage="boundary_refine")

    client.input_tokens = 2000
    client.output_tokens = 3000

    assert client.input_cost_cny == 1.0
    assert client.output_cost_cny == 0.75
    assert client.total_cost_cny == 1.75


def test_stage_client_uses_stage_model_and_prices() -> None:
    settings = Settings(
        _env_file=None,
        DASHSCOPE_API_KEY="test-key",
        DASHSCOPE_COARSE_CANDIDATE_MODEL="coarse-model",
        DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K=0.5,
        DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K=0.25,
        DASHSCOPE_BOUNDARY_REFINE_MODEL="boundary-model",
        DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K=1.0,
        DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K=2.0,
    )
    client = DashScopeVisionClient(settings, stage="coarse_candidate")

    client.input_tokens = 2000
    client.output_tokens = 3000

    assert client.model == "coarse-model"
    assert client.input_cost_cny == 1.0
    assert client.output_cost_cny == 0.75
    assert client.total_cost_cny == 1.75


def test_stage_settings_are_required() -> None:
    with pytest.raises(ValidationError, match="Missing or invalid DashScope stage settings"):
        Settings(_env_file=None, DASHSCOPE_API_KEY="test-key")


def test_boundary_stage_client_uses_boundary_model_and_prices() -> None:
    settings = Settings(
        _env_file=None,
        DASHSCOPE_API_KEY="test-key",
        DASHSCOPE_COARSE_CANDIDATE_MODEL="coarse-model",
        DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K=1.0,
        DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K=2.0,
        DASHSCOPE_BOUNDARY_REFINE_MODEL="boundary-model",
        DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K=0.5,
        DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K=0.25,
    )
    client = DashScopeVisionClient(settings, stage="boundary_refine")

    client.input_tokens = 2000
    client.output_tokens = 3000

    assert client.model == "boundary-model"
    assert client.input_cost_cny == 1.0
    assert client.output_cost_cny == 0.75
    assert client.total_cost_cny == 1.75
