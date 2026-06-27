# 🎙️ 音频笔记助手

> Bilibili 视频 / 本地音频 → 语音转文字 → AI 结构化笔记 → 一键导出

一个简洁的 Web 应用，将音频内容自动转写为文字，并通过大语言模型生成结构化的学习笔记，支持 Markdown / PDF 导出。前端采用简约高级设计风格。

## ✨ 功能

- **多源输入** — 上传本地音频文件（mp3/wav/m4a/flac）或粘贴 Bilibili 视频链接
- **高精度转写** — 基于阿里 FunASR SenseVoiceSmall 模型，支持中文长音频自动分段
- **AI 智能总结** — 调用大模型（通义千问 / DeepSeek / OpenAI / Ollama）自动提炼要点，按主题分节
- **结构化笔记** — 自动提取关键词，按主题分类整理，生成可读性强的笔记
- **多格式导出** — 支持 Markdown 和 PDF 导出（PDF 含中文字体支持）
- **历史管理** — 自动保存转写记录，随时回看

## 🚀 Docker 一键部署

```bash
# 1. 克隆仓库
git clone git@github.com:Paddi718/bili2note.git
cd bili2note

# 2. 配置 LLM API Key（二选一）
# 方式 A：编辑 config.yaml
cp config.example.yaml config.yaml
vim config.yaml

# 方式 B：docker-compose.yml 中设置环境变量
#   LLM_API_BASE / LLM_API_KEY / LLM_MODEL

# 3. 启动
docker compose up -d

# 4. 访问 http://localhost:5000
```

首次启动会自动下载 SenseVoiceSmall 模型（约 500MB），下载后持久化在 `./models` 目录，后续重启无需重新下载。

### 数据持久化

| 挂载路径 | 用途 |
|---------|------|
| `./models` | ASR 模型文件 |
| `./config.yaml` | LLM API 配置 |
| `./data` | 历史记录 |

## 🛠️ 本地开发

```bash
# 1. 创建虚拟环境
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 安装 ffmpeg（音频转换必需）
# macOS:  brew install ffmpeg
# Ubuntu: apt install ffmpeg
# Windows: choco install ffmpeg

# 4. 下载 ASR 模型
python download_model.py

# 5. 配置 LLM API
cp config.example.yaml config.yaml
# 编辑 config.yaml 填入 API Key

# 6. 启动
python -c "from src.app import app; app.run(host='0.0.0.0', port=5000, debug=True)"
```

## 📦 支持的 LLM 后端

| 服务商 | API Base URL | 模型示例 |
|--------|-------------|----------|
| 通义千问 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen3.6-flash` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` |
| Ollama (本地) | `http://localhost:11434/v1` | `qwen2.5:7b` |

支持任何 OpenAI 兼容 API。

## 📁 项目结构

```
.
├── src/
│   ├── app.py              # Flask API 后端 + PDF 导出
│   ├── asr_service.py      # FunASR 语音识别 + VAD 分段
│   ├── llm_summarizer.py   # LLM 总结服务
│   ├── downloader.py       # Bilibili 音频下载（直接调用 B 站 API）
│   ├── audio_processor.py  # 音频格式转换（ffmpeg + pydub）
│   └── config.py           # 配置管理（YAML + 环境变量）
├── templates/
│   └── index.html          # 前端界面（简约高级风格）
├── models/                 # ASR 模型目录（挂载/下载）
├── data/                   # 历史记录持久化目录
├── download_model.py       # 模型下载脚本
├── docker-compose.yml      # Docker 编排
├── Dockerfile              # Docker 镜像构建
├── .dockerignore
├── config.yaml             # LLM 配置文件（不入库）
├── config.example.yaml     # 配置文件模板
└── requirements.txt
```

## ⚠️ 系统依赖

- **Python** 3.10+
- **ffmpeg** — Bilibili 下载和音频转换所需
- Docker 部署无需手动安装依赖

## 📄 License

MIT
