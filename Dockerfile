FROM python:3.11-slim

LABEL org.opencontainers.image.title="音频笔记助手"
LABEL org.opencontainers.image.description="Bilibili/音频 → 转写 → AI 总结 → 导出笔记"
LABEL org.opencontainers.image.source="https://github.com/Paddi718/bili2note"

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# 复制项目文件
COPY src/ src/
COPY templates/ templates/
COPY config.example.yaml .
COPY docker-entrypoint.sh .

# 创建模型和临时目录
RUN mkdir -p models temp

# 入口脚本权限
RUN chmod +x docker-entrypoint.sh

EXPOSE 5000

ENTRYPOINT ["./docker-entrypoint.sh"]
