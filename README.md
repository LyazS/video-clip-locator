# shotEmb

本项目用于在本地视频中按自然语言描述定位目标片段。流程会先对视频拆帧并做秒级粗召回，再在候选开始/结束边界附近多轮抽帧，让 DashScope 视觉语言模型细化到更接近帧级的时间码。

## 功能概览

- 读取本地视频元数据，按视频 FPS 生成 `HH:MM:SS+FF` 格式时间码。
- 将视频全量拆帧缓存到 `frame-cache/`，后续运行命中缓存可减少本地处理时间。
- 阶段一粗召回：每秒抽取 1 帧，定位目标片段开始/结束边界所在的秒级区间。
- 阶段二边界细化：围绕左右边界做密集抽帧，并补充片段中间上下文帧，多轮收窄边界。
- 通过 DashScope 临时 OSS 上传抽帧，并调用兼容 OpenAI Chat Completions 的视觉模型接口。
- 统计 VLM 调用次数、输入/输出 tokens 和按配置估算的人民币费用。
- 运行日志写入 `log/`，同时输出到终端。

## 项目结构

```text
.
├── main.py                         # 本地运行入口
├── app/
│   ├── agent.py                    # 两阶段定位流水线控制器
│   ├── config.py                   # .env 配置读取与校验
│   ├── dashscope.py                # DashScope 上传和 VLM 调用封装
│   ├── models.py                   # Pydantic 数据模型
│   ├── tools.py                    # 粗召回、边界细化工具和 prompt 加载
│   └── video.py                    # 视频元数据读取与拆帧缓存
├── prompts/                        # 两阶段模型提示词模板
├── tests/                          # 单元测试
├── requirements.txt
└── .env.example
```

## 环境要求

- Python 3.11 或更高版本
- 可访问 DashScope / 阿里云百炼 API 的网络环境
- 一个 DashScope API Key
- OpenCV 可读取的本地视频文件，例如 `.mp4`

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置

复制示例配置：

```bash
cp .env.example .env
```

然后编辑 `.env`：

```env
DASHSCOPE_API_KEY=你的 DashScope API Key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_UPLOAD_CONCURRENCY=4

DASHSCOPE_COARSE_CANDIDATE_MODEL=qwen3.5-plus
DASHSCOPE_COARSE_CANDIDATE_INPUT_PRICE_CNY_PER_1K=0.0008
DASHSCOPE_COARSE_CANDIDATE_OUTPUT_PRICE_CNY_PER_1K=0.0048

DASHSCOPE_BOUNDARY_REFINE_MODEL=qwen3.6-flash
DASHSCOPE_BOUNDARY_REFINE_INPUT_PRICE_CNY_PER_1K=0.0012
DASHSCOPE_BOUNDARY_REFINE_OUTPUT_PRICE_CNY_PER_1K=0.0072

FRAME_IMAGE_MAX_SIDE=640
```

关键配置说明：

- `DASHSCOPE_API_KEY`：调用模型和获取临时上传凭证必填。
- `DASHSCOPE_COARSE_CANDIDATE_MODEL`：阶段一粗召回使用的模型。
- `DASHSCOPE_BOUNDARY_REFINE_MODEL`：阶段二边界细化使用的模型。
- `*_PRICE_CNY_PER_1K`：每 1K tokens 的价格，用于日志中的费用估算；必须配置为非负数。
- `DASHSCOPE_UPLOAD_CONCURRENCY`：抽帧上传到 DashScope 临时 OSS 的并发数。
- `FRAME_IMAGE_MAX_SIDE`：缓存帧图片最长边尺寸，越大画面信息越完整，但上传和模型输入成本可能越高。

注意：`.env.example` 中的 `DEFAULT_VIDEO_PATH`、`DEFAULT_QUERY`、`DEFAULT_TARGET_PRECISION`、`DEFAULT_MAX_VLM_CALLS` 是预留示例字段；当前入口 `main.py` 还没有读取这些默认值。

## 运行

先在 `main.py` 中修改运行参数：

```python
VIDEO_PATH = "test-video/30530470891-1-192.mp4"
QUERY = "找到最接近人物正面近景这样的片段"
MAX_VLM_CALLS = 12
```

然后执行：

```bash
source .venv/bin/activate
python main.py
```

运行完成后，终端和 `log/` 下的日志文件会输出类似信息：

```text
定位流程完成：开始时间码=00:00:03+12，结束时间码=00:00:08+05，VLM 调用=6 次，
输入 tokens=...，输出 tokens=...，总 tokens=...，
输入费用=¥...，输出费用=¥...，总费用=¥...
```

## 时间码格式

项目内部统一使用：

```text
HH:MM:SS+FF
```

其中 `FF` 是当前秒内的帧号，基于视频真实 FPS 四舍五入后的 `fps_base`。例如 `00:00:05+12` 表示第 5 秒内第 12 帧。

## 缓存与日志

- `frame-cache/`：视频拆帧缓存。缓存目录名默认使用视频文件名 stem。视频路径、大小、修改时间、帧数、FPS 或 `FRAME_IMAGE_MAX_SIDE` 变化时会重建缓存。
- `log/`：每次运行生成一个时间戳日志文件，包含视频元数据、抽帧、上传、模型输入时间戳、模型返回、token 和费用统计。

这些目录通常不需要提交到 Git，当前 `.gitignore` 已忽略它们。

## 测试

```bash
source .venv/bin/activate
python -m pytest
```

测试主要覆盖：

- 边界细化抽帧和中间上下文帧选择逻辑
- 边界 guard frame 处理
- prompt 关键约束
- DashScope 阶段模型和费用统计
- VLM 输入帧时间戳说明格式

## 常见问题

### `DASHSCOPE_API_KEY is not configured`

确认 `.env` 存在，并且 `DASHSCOPE_API_KEY` 已填写。

### `Missing or invalid DashScope stage settings`

阶段模型名或 token 价格配置缺失。检查 `DASHSCOPE_COARSE_CANDIDATE_*` 和 `DASHSCOPE_BOUNDARY_REFINE_*` 相关字段。

### `Video not found`

检查 `main.py` 中的 `VIDEO_PATH` 是否指向真实存在的视频文件。`test-video/` 当前被 `.gitignore` 忽略，因此克隆新环境后需要自行放入测试视频。

### 第一次运行很慢

第一次会把视频全量拆成 JPEG 帧写入 `frame-cache/`。后续同一视频、同一缓存配置再次运行会复用缓存。

### 费用统计不准确

费用只基于模型返回的 token usage 和 `.env` 中配置的单价估算。请以 DashScope 实际账单为准。
