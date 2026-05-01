# ReAct Temporal Zoom Agent 开发指导

## 1. 目标

构建一个本地可运行的 ReAct Agent，用于在单个视频中根据自然语言 query 定位目标片段。

开发体验目标：

- 在 VS Code / Cursor 中按一次 F5 即可运行完整 Agent ReAct loop。
- 不需要启动 FastAPI 服务器。
- 默认运行测试视频 `test-video/30530470891-1-192.mp4`。
- 默认 query 为：`找到漏出后背的片段`。

输入：

```json
{
  "query": "用户想找的视频事件或画面描述",
  "video_id": "当前任务中的单个视频 ID"
}
```

输出：

```json
{
  "start_timecode": "00:02:03+12",
  "end_timecode": "00:02:17+05",
  "fps": 30,
  "confidence": 0.86,
  "boundary_verified": true,
  "tool_calls": 7
}
```

核心要求：

- `react Agent` 指 ReAct 推理循环，不是 React 前端。
- v1 只输出一个最佳片段。
- 对外不暴露 `start_frame` / `end_frame`，只输出时间码。
- 时间码格式固定为 `HH:MM:SS+FF`。
- `FF` 根据当前视频的真实 FPS 动态计算，不固定为 30。
- 边界精度目标为 1 帧。
- 模型调用使用真实阿里云百炼服务，不使用 mock。
- 默认视觉模型使用 `qwen3.6-flash`。
- 模型调用必须使用异步 OpenAI SDK。
- 主入口是本地脚本，不是 Web API 或后台服务。

## 2. 参考文档

实现时需要以以下阿里云官方文档为准：

- 图像与视频理解：<https://help.aliyun.com/zh/model-studio/vision/>
- OpenAI Vision 接口兼容：<https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai>
- 上传本地文件获取临时 URL：<https://help.aliyun.com/zh/model-studio/get-temporary-file-url>

关键约束：

- OpenAI 兼容接口 `base_url` 使用 `https://dashscope.aliyuncs.com/compatible-mode/v1`。
- API Key 从环境变量或环境文件读取，不写死在代码里。
- 使用 `oss://...` 临时 URL 调用模型时，请求头必须包含 `X-DashScope-OssResourceResolve: enable`。
- 临时 URL 上传时指定的模型名必须与后续模型调用完全一致。
- 临时 URL 上传和模型调用必须使用同一个阿里云主账号 API Key。
- 临时 URL 有效期为 48 小时，只用于开发与验证；生产环境后续可替换为正式 OSS 存储。

## 3. 环境配置

环境变量：

```bash
DASHSCOPE_API_KEY=...
DASHSCOPE_MODEL=qwen3.6-flash
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

仓库需要提供 `.env.example`。实际运行前复制为 `.env`，并填写真实 `DASHSCOPE_API_KEY`；`.env` 不提交到版本库。

默认值：

- `DASHSCOPE_MODEL`: `qwen3.6-flash`
- `DASHSCOPE_BASE_URL`: `https://dashscope.aliyuncs.com/compatible-mode/v1`

Python 依赖建议：

```txt
aiohttp
openai
pydantic
pydantic-settings
scenedetect[opencv]
```

启动和测试必须使用仓库内 `.venv` 虚拟环境的 Python：

```bash
.venv/bin/python app/main.py --video test-video/30530470891-1-192.mp4 --query "找到漏出后背的片段"
.venv/bin/python -m pytest -m real_dashscope
```

不要用系统 Python 启动脚本或运行测试，避免依赖版本与环境文件读取行为不一致。

F5 调试需要提交 `.vscode/launch.json`：

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Run ReAct Temporal Zoom Agent",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/app/main.py",
      "python": "${workspaceFolder}/.venv/bin/python",
      "envFile": "${workspaceFolder}/.env",
      "console": "integratedTerminal",
      "args": [
        "--video",
        "test-video/30530470891-1-192.mp4",
        "--query",
        "找到漏出后背的片段",
        "--max-tool-calls",
        "12"
      ]
    }
  ]
}
```

如果需要使用 `ffprobe` 获取更准确的视频元数据，运行环境还需要安装 FFmpeg。

## 4. 架构概览

建议拆分为以下模块：

```text
AgentController
  -> VideoMetadata
  -> FrameSampler
  -> DashScopeTempFileStore
  -> DashScopeVisionClient
  -> TemporalZoomTool
  -> BoundaryRefineTool
```

### AgentController

职责：

- 接收 `query + video_id`。
- 初始化视频元数据。
- 维护 ReAct 搜索状态。
- 决定下一步 action：`temporal_zoom`、`boundary_refine` 或 `final_answer`。
- 维护候选队列、已搜索窗口、最佳结果、上传缓存和工具调用预算。
- 在满足停止条件时输出最终时间码。

停止条件：

- 左右边界已逐帧验证，误差不超过 1 帧。
- 或达到 `max_tool_calls`，默认 12。
- 或连续 2 次无法缩小候选窗口。

### VideoMetadata

职责：

- 单个任务开始时解析一次视频元数据。
- 获取：
  - `real_fps`
  - `fps_base`
  - `duration`
  - `frame_count`
  - 是否 VFR
- 提供内部换算函数：
  - `frame_to_timecode(frame_index) -> str`
  - `timecode_to_frame(timecode) -> int`

时间码规则：

```text
fps_base = round(real_fps)
total_seconds = floor(frame_index / fps_base)
FF = frame_index % fps_base
HH = floor(total_seconds / 3600)
MM = floor((total_seconds % 3600) / 60)
SS = total_seconds % 60
timecode = HH:MM:SS+FF
```

示例：

```text
frame_index = 3702
fps_base = 30
total_seconds = 123
FF = 12
timecode = 00:02:03+12
```

注意：

- 内部允许使用帧索引做精确计算。
- 对外 API 不返回帧索引。
- 若视频为 VFR，v1 先按解码展示帧序列建立统一帧索引，再转换为时间码。

### FrameSampler

职责：

- 从视频指定时间窗抽取图像帧。
- 每张帧图像都需要记录对应的内部帧索引和对外时间码。
- 输出给后续上传模块的是本地临时 jpg/png 文件和帧元数据。

抽帧策略：

- `coarse`: 全视频稀疏抽帧，用于找到初始候选片段。
- `medium`: 对候选时间窗提高采样密度，用于收窄范围。
- `fine`: 对边界附近逐帧抽取，用于验证开始和结束边界。

### DashScopeTempFileStore

职责：

- 异步上传抽出的帧图像到阿里云百炼临时存储。
- 返回 `oss://...` 临时 URL。
- 对同一任务内已上传文件做缓存，避免重复上传。

上传流程：

1. 调用上传凭证接口：

   ```http
   GET https://dashscope.aliyuncs.com/api/v1/uploads?action=getPolicy&model=qwen3.6-flash
   Authorization: Bearer $DASHSCOPE_API_KEY
   Content-Type: application/json
   ```

2. 使用返回的 policy 数据向 `upload_host` 发起 multipart upload。

3. 返回：

   ```text
   oss://{upload_dir}/{file_name}
   ```

缓存键：

```text
(model, file_hash)
```

硬性规则：

- 上传时的 `model` 必须等于后续模型调用的 `model`。
- 上传失败时返回明确错误，不降级到本地路径或 base64。
- 不把 API Key 打印到日志。

### DashScopeVisionClient

职责：

- 封装异步 OpenAI SDK。
- 调用 `qwen3.6-flash`。
- 统一设置临时 URL 解析 header。
- 强制模型返回结构化 JSON。

初始化：

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=settings.dashscope_api_key,
    base_url=settings.dashscope_base_url,
    default_headers={"X-DashScope-OssResourceResolve": "enable"},
)
```

多图像/帧列表输入结构：

```python
completion = await client.chat.completions.create(
    model=settings.dashscope_model,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": [
                        "oss://dashscope-instant/xxx/frame_0001.jpg",
                        "oss://dashscope-instant/xxx/frame_0002.jpg",
                        "oss://dashscope-instant/xxx/frame_0003.jpg"
                    ],
                },
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        }
    ],
)
```

`prompt_text` 必须包含：

- 用户 query。
- 当前搜索窗口。
- 每张图片对应的时间码。
- 当前粒度：`coarse`、`medium` 或 `fine`。
- 明确要求输出 JSON。

模型输出 JSON 示例：

```json
{
  "candidate_windows": [
    {
      "start_timecode": "00:02:00+00",
      "end_timecode": "00:02:20+00",
      "confidence": 0.78,
      "evidence_timecodes": ["00:02:03+12", "00:02:10+08"],
      "reason": "frames show the queried action"
    }
  ],
  "needs_more_zoom": true
}
```

### TemporalZoomTool

职责：

- 根据 `query` 和候选时间窗执行一次 zoom 搜索。
- 内部完成抽帧、上传、调用视觉模型、解析结构化结果。

输入：

```json
{
  "query": "...",
  "window": {
    "start_timecode": "00:00:00+00",
    "end_timecode": "00:10:00+00"
  },
  "granularity": "coarse"
}
```

输出：

```json
{
  "candidate_windows": [
    {
      "start_timecode": "00:02:00+00",
      "end_timecode": "00:02:20+00",
      "confidence": 0.78,
      "evidence_timecodes": ["00:02:03+12"]
    }
  ],
  "needs_more_zoom": true
}
```

### BoundaryRefineTool

职责：

- 对最佳候选窗口的左右边界做逐帧验证。
- 精确定位事件开始第一帧和事件结束最后一帧。
- 对外只返回时间码，不返回帧号。

输出：

```json
{
  "start_timecode": "00:02:03+12",
  "end_timecode": "00:02:17+05",
  "confidence": 0.86,
  "boundary_verified": true,
  "evidence_timecodes": ["00:02:03+12", "00:02:17+05"]
}
```

## 5. ReAct 循环设计

Agent 每轮执行：

```text
Observe current state
Choose action
Run tool
Read observation
Update candidate queue
Decide whether to stop
```

允许的 action：

```text
temporal_zoom
boundary_refine
final_answer
```

不要允许模型自由发明工具名。

状态结构建议：

```json
{
  "query": "...",
  "video": {
    "fps": 30,
    "duration": 600.0
  },
  "searched_windows": [],
  "candidate_queue": [],
  "best_candidate": null,
  "tool_calls": 0,
  "no_improvement_rounds": 0
}
```

候选排序建议：

```text
score = confidence + relevance_bonus - window_width_penalty + boundary_hint_bonus
```

窗口去重：

- 对高度重叠且没有收益的窗口做合并或跳过。
- 同一窗口不应被重复 zoom。

## 6. 本地运行入口设计

### app/main.py

`app/main.py` 是默认 F5 入口，负责解析命令行参数、加载环境配置、创建 Agent 并运行完整 ReAct loop。

命令行参数：

```json
{
  "--video": "test-video/30530470891-1-192.mp4",
  "--query": "找到漏出后背的片段",
  "--target-precision": "frame",
  "--max-tool-calls": "12",
  "--output": "可选，写入 JSON 结果的路径"
}
```

入口逻辑：

```python
async def main() -> int:
    settings = Settings()
    args = parse_args()
    agent = AgentController(settings=settings)
    result = await agent.run(
        video_path=args.video,
        query=args.query,
        target_precision=args.target_precision,
        max_tool_calls=args.max_tool_calls,
    )
    print(result.model_dump_json(indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
```

标准输出：

```json
{
  "start_timecode": "00:02:03+12",
  "end_timecode": "00:02:17+05",
  "fps": 30,
  "confidence": 0.86,
  "boundary_verified": true,
  "tool_calls": 7
}
```

错误输出：

```json
{
  "error": {
    "code": "DASHSCOPE_UPLOAD_FAILED",
    "message": "Failed to upload sampled frame to DashScope temporary OSS"
  }
}
```

脚本遇到错误时应返回非 0 exit code，并在 stderr 输出可读错误信息；不要吞掉上传、模型调用或 JSON 解析错误。

建议错误码：

- `VIDEO_NOT_FOUND`
- `VIDEO_METADATA_FAILED`
- `FRAME_SAMPLING_FAILED`
- `DASHSCOPE_UPLOAD_FAILED`
- `DASHSCOPE_MODEL_FAILED`
- `MODEL_JSON_PARSE_FAILED`
- `NO_CANDIDATE_FOUND`

## 7. 真实测试计划

测试必须覆盖真实链路，不使用 mock 替代阿里云服务。

前提：

- 环境文件中配置真实 `DASHSCOPE_API_KEY`。
- 使用 `qwen3.6-flash`。
- 使用本地测试视频 `test-video/30530470891-1-192.mp4` 作为 fixture。
- 测试 query 固定为：`找到漏出后背的片段`。
- 测试前需要先人工标注该 query 对应片段的起止时间码，作为 1 帧误差验收基准。

真实集成测试流程：

1. 读取视频元数据。
2. 抽取 coarse 帧。
3. 真实上传帧到临时 OSS。
4. 使用异步 OpenAI SDK 真实调用 `qwen3.6-flash`。
5. 进入 medium / fine / boundary refine。
6. 输出最终 `start_timecode/end_timecode`。
7. 与人工标注时间码比较。
8. 额外验证 `app/main.py` 可以通过 `.venv/bin/python app/main.py --video ... --query ...` 完整运行并返回 JSON。

建议 pytest 标记：

```python
import pytest

@pytest.mark.real_dashscope
async def test_agent_localize_real_dashscope():
    video_path = "test-video/30530470891-1-192.mp4"
    query = "找到漏出后背的片段"
    ...
```

运行策略：

- 默认测试可以跳过 `real_dashscope`。
- 显式运行真实测试时，必须访问阿里云服务。
- 运行真实测试必须使用 `.venv/bin/python -m pytest -m real_dashscope`。
- 本地手动验收必须使用 `.venv/bin/python app/main.py --video test-video/30530470891-1-192.mp4 --query "找到漏出后背的片段"`。
- CI 若没有真实 API Key，不运行该标记。

验收标准：

- 起止时间码对应边界误差不超过 1 帧。
- 输出不包含 `start_frame` / `end_frame`。
- 所有模型调用都使用 `AsyncOpenAI`。
- 所有 `oss://` 模型请求都带 `X-DashScope-OssResourceResolve: enable`。
- 上传文件时的模型名与调用模型名一致，默认均为 `qwen3.6-flash`。

## 8. 实现顺序

建议按以下顺序开发：

1. `Settings`: 读取 `DASHSCOPE_API_KEY`、`DASHSCOPE_MODEL`、`DASHSCOPE_BASE_URL`。
2. `VideoMetadata`: 解析 FPS、duration、frame_count，并实现时间码换算。
3. `FrameSampler`: 支持按时间窗和粒度抽帧。
4. `DashScopeTempFileStore`: 实现异步临时 URL 上传。
5. `DashScopeVisionClient`: 实现异步 OpenAI SDK 调用。
6. `TemporalZoomTool`: 打通抽帧、上传、多图像输入、JSON 解析。
7. `BoundaryRefineTool`: 实现逐帧边界验证。
8. `AgentController`: 实现 ReAct 调度、候选队列、停止条件。
9. `app/main.py`: 实现本地 CLI/F5 入口，打印最终 JSON。
10. `.vscode/launch.json`: 配置 F5 使用 `.venv/bin/python` 运行 `app/main.py`。
11. 真实集成测试：用小视频跑通完整链路。

本地运行统一使用：

```bash
.venv/bin/python app/main.py --video test-video/30530470891-1-192.mp4 --query "找到漏出后背的片段"
```

## 9. 非目标

v1 不做以下内容：

- 不做 React 前端。
- 不做 FastAPI 服务器。
- 不输出多个候选片段。
- 不暴露内部帧号。
- 不支持跨多个视频搜索。
- 不使用 mock 作为验收依据。
- 不实现生产级长期 OSS 存储。
- 不实现广播级 drop-frame timecode；如后续需要可单独增强。
