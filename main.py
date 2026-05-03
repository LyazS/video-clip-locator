from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path

from loguru import logger


from app.agent import PipelineController
from app.config import Settings
from app.errors import PipelineError

# VIDEO_PATH = "test-video/test.mp4"
# QUERY = "死侍出现的画面，注意是完全出现才算"
# QUERY = "右边绿色西装角色走过的片段，要从漏出一点点的第一帧开始算起，直到完全离开画面为止"
VIDEO_PATH = "test-video/30530470891-1-192.mp4"
# QUERY = "找到最接近人物正面全身这样的片段 "
QUERY = "找到最接近人物正面近景这样的片段"
# QUERY = "找到最接近人物漏出后背这样的片段"
MAX_VLM_CALLS = 12


def configure_logging() -> None:
    log_dir = Path("log")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}.log"

    logger.remove()
    logger.add(sys.stderr, level="DEBUG")
    logger.add(
        log_file,
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {name}:{function}:{line} | {message}",
        encoding="utf-8",
        mode="w",
    )


async def main() -> int:
    configure_logging()
    start_time = time.perf_counter()
    try:
        logger.info("开始本地视频片段定位流程")
        logger.debug(f"视频路径：{VIDEO_PATH}")
        logger.debug(f"查询文本：{QUERY}")
        logger.debug(f"最大 VLM 调用次数：{MAX_VLM_CALLS}")
        settings = Settings()
        pipeline = PipelineController(settings=settings)
        result = await pipeline.run(
            video_path=VIDEO_PATH,
            query=QUERY,
            max_vlm_calls=MAX_VLM_CALLS,
        )
        logger.info(
            "定位流程完成：开始时间码={}，结束时间码={}，VLM 调用={} 次，"
            "输入 tokens={}，输出 tokens={}，总 tokens={}，"
            "输入费用=¥{:.6f}，输出费用=¥{:.6f}，总费用=¥{:.6f}",
            result.start_timecode,
            result.end_timecode,
            result.vlm_calls,
            result.input_tokens,
            result.output_tokens,
            result.total_tokens,
            result.input_cost_cny,
            result.output_cost_cny,
            result.total_cost_cny,
        )
        return 0
    except PipelineError as exc:
        logger.error(f"定位流程失败：{exc.code}，{exc.message}")
        return 1
    finally:
        elapsed_seconds = time.perf_counter() - start_time
        logger.info("整体耗时：{:.2f} 秒", elapsed_seconds)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
