#!/bin/bash
set -e

echo "=========================================="
echo "  音频笔记助手 - Docker 容器启动"
echo "=========================================="

# 1. 初始化配置文件
if [ ! -f /app/config.yaml ]; then
    echo "[INFO] 未检测到 config.yaml，从模板创建..."
    cp /app/config.example.yaml /app/config.yaml
    echo "[INFO] 请编辑 config.yaml 填写你的 API Key，然后重启容器"
fi

# 2. 下载 ASR 模型（如果不存在）
MODEL_DIR="/app/models/SenseVoiceSmall"
if [ ! -f "$MODEL_DIR/model.pt" ]; then
    echo "[INFO] 正在下载 SenseVoiceSmall 模型..."
    python -c "
from modelscope import snapshot_download
snapshot_download('iic/SenseVoiceSmall', local_dir='$MODEL_DIR')
print('模型下载完成')
" || echo "[WARN] 模型下载失败，请检查网络或手动下载到 models/SenseVoiceSmall"
fi

# 3. 创建必要目录
mkdir -p /app/temp

echo "[INFO] 启动 Flask 服务..."
exec gunicorn src.app:app \
    --bind 0.0.0.0:5000 \
    --workers 2 \
    --timeout 600 \
    --access-logfile - \
    --error-logfile -
