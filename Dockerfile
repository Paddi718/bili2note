# =============================================
# 音频笔记助手 - Docker 镜像
# =============================================

FROM python:3.13-slim

LABEL maintainer="hry0718"
LABEL description="音频笔记助手 - 音频转写与AI总结"

# ---- 系统依赖 ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg curl gcc g++ python3-dev \
    fonts-wqy-microhei fonts-droid-fallback \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- Python 依赖 ----
COPY requirements.txt .
RUN pip install --no-cache-dir \
    torch torchaudio --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# ---- 应用代码 ----
COPY src/ ./src/
COPY templates/ ./templates/
COPY download_model.py .

RUN mkdir -p /app/models /app/temp /app/data

# ---- 环境变量 ----
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV FLASK_ENV=production
ENV MODELSCOPE_CACHE=/app/models
ENV HF_HOME=/app/models/huggingface

EXPOSE 5000

CMD ["sh", "-c", "\
    python download_model.py && \
    gunicorn \
        --bind 0.0.0.0:5000 \
        --workers 2 \
        --threads 4 \
        --worker-class gthread \
        --timeout 600 \
        --access-logfile - \
        src.app:app"]
