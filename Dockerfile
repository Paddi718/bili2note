# =============================================
# 音频笔记助手 - Docker 镜像
# =============================================

FROM python:3.13-slim

LABEL maintainer="hry0718"
LABEL description="音频笔记助手 - 音频转写与AI总结"

# ---- 系统依赖 ----
# ffmpeg: 音频格式转换
# wqy-microhei / fonts-droid-fallback: PDF 导出中文支持
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    fonts-wqy-microhei \
    fonts-droid-fallback \
    && rm -rf /var/lib/apt/lists/*

# ---- 工作目录 ----
WORKDIR /app

# ---- Python 依赖 ----
# 先复制 requirements.txt 利用 Docker 层缓存
COPY requirements.txt .

# 安装 PyTorch CPU 版本（比 CUDA 版小 ~1GB）
RUN pip install --no-cache-dir \
    torch torchaudio --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

# ---- 复制应用代码 ----
COPY src/ ./src/
COPY templates/ ./templates/

# ---- 创建必要目录 ----
RUN mkdir -p /app/models /app/temp /app/data

# ---- 复制模型下载脚本 ----
COPY download_model.py .

# ---- 环境变量 ----
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV FLASK_ENV=production
# 模型缓存统一存放到 /app/models
ENV MODELSCOPE_CACHE=/app/models
ENV HF_HOME=/app/models/huggingface

# ---- 暴露端口 ----
EXPOSE 5000

# ---- 启动命令 ----
# 使用 gunicorn 作为生产级 WSGI 服务器
CMD ["sh", "-c", "\
    python download_model.py && \
    gunicorn \
        --bind 0.0.0.0:5000 \
        --workers 2 \
        --threads 4 \
        --worker-class gthread \
        --timeout 600 \
        --access-logfile - \
        --error-logfile - \
        src.app:app"]
