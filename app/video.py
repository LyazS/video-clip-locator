from __future__ import annotations

from pathlib import Path

import cv2
from loguru import logger

from app.errors import PipelineError
from app.models import FrameSample


class VideoMetadata:
    def __init__(self, video_path: str | Path):
        self.path = Path(video_path)
        logger.debug(f"读取视频元数据：{self.path}")
        if not self.path.exists():
            raise PipelineError("VIDEO_NOT_FOUND", f"Video not found: {self.path}")

        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():
                raise PipelineError("VIDEO_METADATA_FAILED", f"Failed to open video: {self.path}")
            self.real_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if self.real_fps <= 0 or self.frame_count <= 0:
                raise PipelineError("VIDEO_METADATA_FAILED", "Missing FPS or frame count in video metadata")
            self.fps_base = max(1, round(self.real_fps))
            self.duration = self.frame_count / self.real_fps
            self.is_vfr = False
            logger.info(
                f"视频元数据读取完成：真实 FPS={self.real_fps:.3f}，时间码 FPS={self.fps_base}，"
                f"总帧数={self.frame_count}，时长={self.duration:.2f} 秒"
            )
        finally:
            cap.release()

    def frame_to_timecode(self, frame_index: int) -> str:
        frame_index = max(0, min(frame_index, self.frame_count - 1))
        total_seconds = frame_index // self.fps_base
        ff = frame_index % self.fps_base
        hh = total_seconds // 3600
        mm = (total_seconds % 3600) // 60
        ss = total_seconds % 60
        return f"{hh:02d}:{mm:02d}:{ss:02d}+{ff:02d}"

    def timecode_to_frame(self, timecode: str) -> int:
        try:
            hms, frame = timecode.split("+", 1)
            hh, mm, ss = [int(part) for part in hms.split(":")]
            frame_index = ((hh * 3600 + mm * 60 + ss) * self.fps_base) + int(frame)
        except ValueError as exc:
            raise PipelineError("MODEL_JSON_PARSE_FAILED", f"Invalid timecode: {timecode}") from exc
        return max(0, min(frame_index, self.frame_count - 1))


class FrameSampler:
    DEFAULT_FRAME_IMAGE_MAX_SIDE = 640

    def __init__(self, metadata: VideoMetadata, frame_image_max_side: int = DEFAULT_FRAME_IMAGE_MAX_SIDE):
        self.metadata = metadata
        self.frame_image_max_side = max(1, frame_image_max_side)
        self.output_dir = Path("frame-cache") / self._video_cache_dir_name()
        logger.debug(f"全量帧缓存目录：{self.output_dir}")
        self._ensure_all_frames_cached()

    def sample_coarse(self) -> list[FrameSample]:
        step = self.metadata.fps_base
        indices = list(range(0, self.metadata.frame_count, step))
        if indices[-1] != self.metadata.frame_count - 1:
            indices.append(self.metadata.frame_count - 1)
        logger.info(f"开始粗召回抽帧：每秒 1 帧，预计抽取 {len(indices)} 张")
        return self.sample_frames(indices, prefix="coarse")

    def sample_interval(self, start_frame: int, end_frame: int, count: int = 6, prefix: str = "probe") -> list[FrameSample]:
        start_frame, end_frame = self._normalize_interval(start_frame, end_frame)
        logger.debug(
            f"开始边界区间抽帧：前缀={prefix}，区间={self.metadata.frame_to_timecode(start_frame)}"
            f" 到 {self.metadata.frame_to_timecode(end_frame)}，目标数量={count}"
        )
        if end_frame == start_frame:
            indices = [start_frame]
        else:
            step = (end_frame - start_frame) / max(1, count - 1)
            indices = [round(start_frame + i * step) for i in range(count)]
        return self.sample_frames(sorted(set(indices)), prefix=prefix)

    def sample_frames(self, frame_indices: list[int], prefix: str = "frame") -> list[FrameSample]:
        samples: list[FrameSample] = []
        for frame_index in frame_indices:
            frame_index = max(0, min(frame_index, self.metadata.frame_count - 1))
            path = self._frame_path(frame_index)
            if not path.exists():
                logger.warning(f"帧缓存缺失，重新构建全量帧缓存：{path}")
                self._ensure_all_frames_cached(force=True)
            if not path.exists():
                raise PipelineError("FRAME_SAMPLING_FAILED", f"Cached frame not found: {path}")
            samples.append(
                FrameSample(
                    frame_index=frame_index,
                    timecode=self.metadata.frame_to_timecode(frame_index),
                    path=path,
                )
            )
        logger.debug(f"帧索引完成：前缀={prefix}，实际索引 {len(samples)} 张")
        return samples

    def close(self) -> None:
        logger.debug("保留全量帧缓存，跳过清理")

    def _normalize_interval(self, start_frame: int, end_frame: int) -> tuple[int, int]:
        start_frame = max(0, min(start_frame, self.metadata.frame_count - 1))
        end_frame = max(0, min(end_frame, self.metadata.frame_count - 1))
        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
        return start_frame, end_frame

    def _ensure_all_frames_cached(self, force: bool = False) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.output_dir / "manifest.txt"
        expected_manifest = self._manifest_text()
        if not force and manifest.exists() and manifest.read_text() == expected_manifest and self._has_all_frames():
            logger.info(f"全量帧缓存命中：{self.output_dir}")
            return

        self._clear_cached_frames()
        logger.info(f"开始全量拆帧缓存：目标 {self.metadata.frame_count} 帧，目录 {self.output_dir}")
        cap = cv2.VideoCapture(str(self.metadata.path))
        written = 0
        try:
            if not cap.isOpened():
                raise PipelineError("FRAME_SAMPLING_FAILED", f"Failed to open video: {self.metadata.path}")
            for frame_index in range(self.metadata.frame_count):
                ok, frame = cap.read()
                if not ok:
                    raise PipelineError("FRAME_SAMPLING_FAILED", f"Failed to read frame {frame_index}")
                path = self._frame_path(frame_index)
                frame = self._resize_frame_for_cache(frame)
                if not cv2.imwrite(str(path), frame):
                    raise PipelineError("FRAME_SAMPLING_FAILED", f"Failed to write frame {frame_index}")
                written += 1
        finally:
            cap.release()

        manifest.write_text(expected_manifest)
        logger.info(f"全量拆帧缓存完成：写入 {written} 帧")

    def _has_all_frames(self) -> bool:
        return self._frame_path(0).exists() and self._frame_path(self.metadata.frame_count - 1).exists()

    def _resize_frame_for_cache(self, frame: cv2.typing.MatLike) -> cv2.typing.MatLike:
        height, width = frame.shape[:2]
        longest_side = max(width, height)
        if longest_side <= 0:
            raise PipelineError("FRAME_SAMPLING_FAILED", "Invalid decoded frame size")
        if longest_side == self.frame_image_max_side:
            return frame

        scale = self.frame_image_max_side / longest_side
        target_width = max(1, round(width * scale))
        target_height = max(1, round(height * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        return cv2.resize(frame, (target_width, target_height), interpolation=interpolation)

    def _frame_path(self, frame_index: int) -> Path:
        return self.output_dir / f"{self.metadata.frame_to_timecode(frame_index)}.jpg"

    def _video_cache_dir_name(self) -> str:
        return self.metadata.path.stem

    def _manifest_text(self) -> str:
        stat = self.metadata.path.stat()
        return "\n".join(
            [
                f"path={self.metadata.path.resolve()}",
                f"size={stat.st_size}",
                f"mtime_ns={stat.st_mtime_ns}",
                f"frame_count={self.metadata.frame_count}",
                f"real_fps={self.metadata.real_fps:.6f}",
                f"fps_base={self.metadata.fps_base}",
                f"frame_image_max_side={self.frame_image_max_side}",
                "",
            ]
        )

    def _clear_cached_frames(self) -> None:
        for path in self.output_dir.glob("*.jpg"):
            path.unlink()
        manifest = self.output_dir / "manifest.txt"
        if manifest.exists():
            manifest.unlink()
