from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from loguru import logger
from openai import AsyncOpenAI
from openai.types.chat import (
    ChatCompletionContentPartParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from app.config import Settings
from app.errors import PipelineError


class DashScopeTempFileStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache: dict[tuple[str, str], str] = {}

    async def upload(self, path: Path, model: str) -> str:
        model_name = model
        digest = self._file_hash(path)
        key = (model_name, digest)
        if key in self._cache:
            return self._cache[key]

        async with aiohttp.ClientSession() as session:
            policy = await self._get_policy(session, model_name)
            oss_url = await self._upload_to_oss(session, policy, path)
        self._cache[key] = oss_url
        return oss_url

    async def upload_many(self, paths: list[Path], model: str) -> list[str]:
        model_name = model
        pending: list[tuple[int, Path, tuple[str, str]]] = []
        urls: list[str | None] = [None] * len(paths)
        for index, path in enumerate(paths):
            key = (model_name, self._file_hash(path))
            if key in self._cache:
                urls[index] = self._cache[key]
            else:
                pending.append((index, path, key))

        concurrency = max(1, self.settings.dashscope_upload_concurrency)
        logger.info(
            f"开始上传抽帧到 DashScope 临时 OSS：总数 {len(paths)} 张，"
            f"缓存命中 {len(paths) - len(pending)} 张，待上传 {len(pending)} 张，并发数 {concurrency}"
        )
        if pending:
            semaphore = asyncio.Semaphore(concurrency)

            async with aiohttp.ClientSession() as session:
                async def upload_one(item: tuple[int, Path, tuple[str, str]]) -> tuple[int, str]:
                    index, path, key = item
                    async with semaphore:
                        policy = await self._get_policy(session, model_name)
                        oss_url = await self._upload_to_oss(session, policy, path)
                        self._cache[key] = oss_url
                        return index, oss_url

                results = await asyncio.gather(*(upload_one(item) for item in pending))
                for index, oss_url in results:
                    urls[index] = oss_url

        logger.info(f"抽帧上传完成：共 {len(urls)} 张")
        return [url for url in urls if url is not None]

    async def _get_policy(self, session: aiohttp.ClientSession, model: str) -> dict[str, Any]:
        if not self.settings.dashscope_api_key:
            raise PipelineError("DASHSCOPE_UPLOAD_FAILED", "DASHSCOPE_API_KEY is not configured")

        headers = {
            "Authorization": f"Bearer {self.settings.dashscope_api_key}",
            "Content-Type": "application/json",
        }
        params = {"action": "getPolicy", "model": model}
        try:
            async with session.get("https://dashscope.aliyuncs.com/api/v1/uploads", headers=headers, params=params) as response:
                text = await response.text()
                if response.status != 200:
                    raise PipelineError("DASHSCOPE_UPLOAD_FAILED", f"Failed to get upload policy: {text}")
                payload = json.loads(text)
                return payload["data"]
        except aiohttp.ClientError as exc:
            raise PipelineError("DASHSCOPE_UPLOAD_FAILED", f"Failed to get upload policy: {exc}") from exc

    async def _upload_to_oss(self, session: aiohttp.ClientSession, policy: dict[str, Any], path: Path) -> str:
        file_name = path.name
        object_key = f"{policy['upload_dir']}/{file_name}"

        fields = [
            ("OSSAccessKeyId", policy["oss_access_key_id"]),
            ("Signature", policy["signature"]),
            ("policy", policy["policy"]),
            ("x-oss-object-acl", policy["x_oss_object_acl"]),
            ("x-oss-forbid-overwrite", policy["x_oss_forbid_overwrite"]),
            ("key", object_key),
            ("success_action_status", "200"),
        ]
        boundary, body = self._multipart_body(fields, "file", file_name, path.read_bytes(), "image/jpeg")
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        }
        try:
            async with session.post(policy["upload_host"], data=body, headers=headers) as response:
                text = await response.text()
                if response.status != 200:
                    raise PipelineError("DASHSCOPE_UPLOAD_FAILED", f"Failed to upload sampled frame: {text}")
        except aiohttp.ClientError as exc:
            raise PipelineError("DASHSCOPE_UPLOAD_FAILED", f"Failed to upload sampled frame: {exc}") from exc

        return f"oss://{object_key}"

    def _multipart_body(
        self,
        fields: list[tuple[str, str]],
        file_field: str,
        file_name: str,
        file_bytes: bytes,
        content_type: str,
    ) -> tuple[str, bytes]:
        boundary = f"----shotemb{uuid.uuid4().hex}"
        chunks: list[bytes] = []
        for name, value in fields:
            chunks.extend(
                [
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                    str(value).encode(),
                    b"\r\n",
                ]
            )
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{file_field}"; filename="{file_name}"\r\n'.encode(),
                f"Content-Type: {content_type}\r\n\r\n".encode(),
                file_bytes,
                b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
        )
        return boundary, b"".join(chunks)

    def _file_hash(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with path.open("rb") as file_obj:
            for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()


class DashScopeVisionClient:
    def __init__(self, settings: Settings, stage: str):
        if not settings.dashscope_api_key:
            raise PipelineError("DASHSCOPE_MODEL_FAILED", "DASHSCOPE_API_KEY is not configured")
        self.settings = settings
        self.stage = stage
        self.model = settings.model_for_stage(self.stage)
        self.input_price_cny_per_1k = settings.input_price_for_stage(self.stage)
        self.output_price_cny_per_1k = settings.output_price_for_stage(self.stage)
        self.input_tokens = 0
        self.output_tokens = 0
        self.client = AsyncOpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            default_headers={"X-DashScope-OssResourceResolve": "enable"},
        )

    async def analyze_video_frames(
        self,
        frame_urls: list[str],
        frame_timecodes: list[str],
        system_prompt: str,
        user_context: str,
        frame_notes: list[str | None] | None = None,
    ) -> str:
        if len(frame_urls) != len(frame_timecodes):
            raise PipelineError(
                "DASHSCOPE_MODEL_FAILED",
                f"Frame URL/timecode count mismatch: {len(frame_urls)} urls, {len(frame_timecodes)} timecodes",
            )
        if frame_notes is not None and len(frame_notes) != len(frame_timecodes):
            raise PipelineError(
                "DASHSCOPE_MODEL_FAILED",
                f"Frame note/timecode count mismatch: {len(frame_notes)} notes, {len(frame_timecodes)} timecodes",
            )

        system_message: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": system_prompt,
        }
        message_content: list[ChatCompletionContentPartParam] = []
        notes = frame_notes or [None] * len(frame_timecodes)
        frame_timestamp_texts: list[str] = []
        for url, timecode, note in zip(frame_urls, frame_timecodes, notes, strict=True):
            message_content.append({"type": "image_url", "image_url": {"url": url}})
            timestamp_text = self._format_frame_timestamp_text(timecode, note)
            frame_timestamp_texts.append(timestamp_text)
            message_content.append({"type": "text", "text": timestamp_text})
        message_content.append({"type": "text", "text": user_context})
        message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": message_content,
        }
        messages: list[ChatCompletionMessageParam] = [system_message, message]
        logger.info(f"开始调用 VLM：阶段={self.stage}，模型={self.model}，输入帧数={len(frame_urls)}")
        logger.info("VLM 输入图片时间戳列表：\n{}", "\n".join(frame_timestamp_texts))
        try:
            completion = await self.client.chat.completions.create(
                model=self.model,
                response_format={"type": "json_object"},
                messages=messages,
            )
        except Exception as exc:
            raise PipelineError("DASHSCOPE_MODEL_FAILED", f"DashScope model call failed: {exc}") from exc

        self._record_usage(completion)
        response_message = completion.choices[0].message
        response_content = response_message.content
        if not isinstance(response_content, str):
            raise PipelineError("DASHSCOPE_MODEL_FAILED", "DashScope model returned empty or non-text content")
        reasoning_content = self._extract_reasoning_content(response_message)
        if reasoning_content:
            logger.debug(f"VLM 推理内容：\n{reasoning_content}")
        else:
            logger.debug("VLM 推理内容：<未返回>")
        logger.debug(f"VLM 原始返回：{response_content}")
        logger.info("VLM 调用完成")
        return response_content

    @staticmethod
    def _format_frame_timestamp_text(timecode: str, note: str | None) -> str:
        timestamp_text = f"时间戳：{timecode}"
        if note:
            timestamp_text += f"；说明：{note}"
        return timestamp_text

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def input_cost_cny(self) -> float:
        return self.input_tokens / 1000 * self.input_price_cny_per_1k

    @property
    def output_cost_cny(self) -> float:
        return self.output_tokens / 1000 * self.output_price_cny_per_1k

    @property
    def total_cost_cny(self) -> float:
        return self.input_cost_cny + self.output_cost_cny

    def _record_usage(self, completion: Any) -> None:
        usage = getattr(completion, "usage", None)
        if usage is None:
            logger.warning("VLM 返回中未包含 token usage，无法累计本次费用")
            return

        usage_payload = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        input_tokens = int(usage_payload.get("prompt_tokens") or usage_payload.get("input_tokens") or 0)
        output_tokens = int(usage_payload.get("completion_tokens") or usage_payload.get("output_tokens") or 0)
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        logger.info(
            f"VLM token usage：阶段 {self.stage}，模型 {self.model}，本次输入 {input_tokens}，本次输出 {output_tokens}，"
            f"累计输入 {self.input_tokens}，累计输出 {self.output_tokens}，"
            f"累计费用 ¥{self.total_cost_cny:.6f}"
        )

    @staticmethod
    def _extract_reasoning_content(message: Any) -> str | None:
        for field_name in ("reasoning_content", "reasoning"):
            value = getattr(message, field_name, None)
            if isinstance(value, str) and value.strip():
                return value

        model_extra = getattr(message, "model_extra", None)
        if isinstance(model_extra, dict):
            for field_name in ("reasoning_content", "reasoning"):
                value = model_extra.get(field_name)
                if isinstance(value, str) and value.strip():
                    return value

        if hasattr(message, "model_dump"):
            dumped = message.model_dump()
            for field_name in ("reasoning_content", "reasoning"):
                value = dumped.get(field_name)
                if isinstance(value, str) and value.strip():
                    return value

        return None
