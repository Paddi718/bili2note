# 🎙️ 音频笔记助手

> Bilibili 视频 / 本地音频 → 语音转文字 → AI 结构化笔记 → 一键导出

一个简洁的 Web 应用，将音频内容自动转写为文字，并通过大语言模型生成结构化的学习笔记，支持 Markdown / PDF 导出。

## ✨ 功能

- **多源输入** — 上传本地音频文件（mp3/wav/m4a/flac）或粘贴 Bilibili 视频链接
- **高精度转写** — 基于阿里 FunASR SenseVoiceSmall 模型，支持中文长音频
- **AI 智能总结** — 调用大模型（通义千问 / DeepSeek / OpenAI / Ollama）自动提炼要点
- **结构化笔记** — 按主题分节、提取关键词，生成可读性强的笔记
- **多格式导出** — 支持 Markdown 和 PDF 导出
- **历史管理** — 自动保存转写记录，随时回看

## 🚀 一键 Docker 部署

```bash
# 1. 克隆仓库
git clone git@github.com:Paddi718/bili2note.git
cd bili2note

# 2. 配置 API Key
cp config.example.yaml config.yaml
# 编辑 config.yaml，填入你的大模型 API Key

# 3. 启动
docker compose up -d

# 4. 访问 http://localhost:5000
```

首次启动会自动下载 ASR 模型（约 200MB），请耐心等待。

## 🛠️ 本地开发

```bash
# 1. 安装依赖
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. 下载模型
python -c "from modelscope import snapshot_download; snapshot_download('iic/SenseVoiceSmall', local_dir='models/SenseVoiceSmall')"

# 3. 配置 API
cp config.example.yaml config.yaml
# 编辑 config.yaml 填入 API Key

# 4. 运行
python -c "from src.app import app; app.run(host='0.0.0.0', port=5000, debug=True)"
```

## 📦 支持的 LLM 后端

| 服务商 | API Base URL | 模型示例 |
|--------|-------------|----------|
| 通义千问 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen3.6-flash` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` |
| Ollama (本地) | `http://localhost:11434/v1` | `qwen2.5:7b` |

## 📁 项目结构

```
.
├── src/
│   ├── app.py              # Flask API 后端
│   ├── asr_service.py      # FunASR 语音识别
│   ├── llm_summarizer.py   # LLM 总结服务
│   ├── downloader.py       # Bilibili 音频下载
│   ├── audio_processor.py  # 音频格式转换
│   └── config.py           # 配置管理
├── templates/
│   └── index.html          # 前端界面
├── docker-compose.yml      # Docker 编排
├── Dockerfile
├── docker-entrypoint.sh    # 容器启动脚本
├── config.example.yaml     # 配置文件模板
└── requirements.txt
```

## ⚠️ 系统依赖

- **ffmpeg** — Bilibili 下载和音频转换所需
- Python 3.10+

## 📄 License

MIT
