# Local TTS

本机文本转语音服务：FastAPI + 单页前端，使用 MLX-Audio 在本机加载 Qwen3-TTS CustomVoice 模型。

## 环境要求

- Apple Silicon macOS
- Python 3.12
- 当前 `mlx` 固定为 `0.32.5`，兼容 macOS 14；升级前请确认新版本是否只提供 macOS 15+ 的 wheel

## 启动

```bash
uv sync
uv run uvicorn app:app --host 127.0.0.1 --port 8321
```

打开 <http://127.0.0.1:8321>。首次调用 `/api/voices` 或 `/api/generate` 时才会加载模型，模型权重约 2.4 GB，缓存在 Hugging Face 默认目录。

## 常用接口

- `GET /api/health`：服务及模型加载状态，不触发模型加载
- `GET /api/stats`：队列、模型状态、累计成功/失败、最近一次耗时等
- `GET /api/voices`：从模型读取可用音色、语言和默认值
- `POST /api/generate`：生成 WAV，支持 `X-Request-ID` 请求头
- `GET /api/progress/{request_id}`：查询任务阶段与分段进度
- `POST /api/cancel/{request_id}`：取消排队任务；运行中任务在分段边界停止

请求示例：

```bash
curl -X POST http://127.0.0.1:8321/api/generate \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: demo-1' \
  -d '{"text":"你好，这是本地语音合成。","speaker":"vivian","language":"chinese"}' \
  -o speech.wav
```

支持的可选参数：`instruct`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`max_tokens`。

## 进度与日志

- 生成进度按“等待 → 加载模型 → 准备文本 → 分段合成 → 拼接 → 完成/失败/取消”更新。
- 长文本按标点自动分段，每段合成后拼接为单个 WAV；默认单段不超过 800 字，减少分段边界造成的音色波动。
- 未显式指定采样参数时默认 `temperature=0.7`、`top_p=0.9`，相比模型默认值更保守，有助于多段之间的音色稳定；可在高级参数中覆盖。
- 进度记录保留 30 分钟，仅保存在内存中，服务重启后丢失。
- 服务端标准输出会记录每个任务的结果、分段数、耗时和错误信息；不记录文本全文。

## 配置项

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TTS_MAX_TEXT_LENGTH` | `5000` | 最大输入字符数 |
| `TTS_MAX_SEGMENT_CHARS` | `800` | 单段最大字符数；显式传入 `max_tokens` 时会按 token 预算进一步缩小 |
| `TTS_DEFAULT_TEMPERATURE` | `0.7` | 未指定 temperature 时的默认值 |
| `TTS_DEFAULT_TOP_P` | `0.9` | 未指定 top_p 时的默认值 |
| `TTS_MAX_QUEUE_SIZE` | `4` | 最大排队任务数，超出返回 429 |
| `TTS_QUEUE_TIMEOUT_SECONDS` | `120` | 排队等待超时时间 |
| `TTS_PROGRESS_TTL_SECONDS` | `1800` | 已完成进度记录保留时间 |

## 当前限制

- 仅支持预置音色，不支持参考音频克隆。
- 非流式返回，整段音频生成完成后一次性返回 WAV。
- 单 worker 串行推理；运行中的模型推理无法立即中断，取消只能停止排队或在分段之间生效。
- 仅监听本机，不包含鉴权、持久化任务历史和多模型切换。

## 测试

```bash
uv run python -m unittest discover -s tests -v
```

测试使用假模型，不下载、不加载真实权重。
