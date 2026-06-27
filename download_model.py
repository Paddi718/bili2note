"""
模型下载脚本 — 容器启动时自动检查并下载缺失的模型

- SenseVoice ONNX (int8): sherpa-onnx 推理（~230MB）
- FSMN-VAD: FunASR 语音活动检测
"""
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path("/app/models")

# sherpa-onnx SenseVoice 模型
ONNX_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
ONNX_DIR = MODELS_DIR / "sherpa-onnx-sense-voice"
ONNX_FILES = ["model.int8.onnx", "tokens.txt"]


def download_onnx_model():
    """下载 sherpa-onnx SenseVoice 模型（int8 量化，~230MB）"""
    if all((ONNX_DIR / f).exists() for f in ONNX_FILES):
        print(f"[模型] ONNX SenseVoice 已存在，跳过下载")
        return True

    print(f"[模型] 下载 ONNX SenseVoice 模型 (~230MB)...")
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    archive = MODELS_DIR / "sense_voice_onnx.tar.bz2"
    try:
        urllib.request.urlretrieve(ONNX_URL, archive)
        print("[模型] 解压中...")
        with tarfile.open(archive, "r:bz2") as tar:
            # 提取到临时位置，再移动文件
            members = tar.getmembers()
            prefix = members[0].name.split("/")[0] if members else ""
            for member in members:
                if member.name.endswith("model.int8.onnx") or member.name.endswith("tokens.txt"):
                    member.name = os.path.basename(member.name)
                    tar.extract(member, ONNX_DIR)
        archive.unlink()
        print("[模型] ONNX SenseVoice 下载完成")
        for f in os.listdir(ONNX_DIR):
            print(f"  {f}: {os.path.getsize(ONNX_DIR / f) / 1024 / 1024:.1f}MB")
        return True
    except Exception as e:
        print(f"[模型] ONNX 下载失败: {e}")
        if archive.exists():
            archive.unlink()
        return False


def download_vad():
    """预下载 VAD 模型（首次加载时自动缓存）"""
    vad_dir = MODELS_DIR / "fsmn-vad"
    if vad_dir.exists() and any(vad_dir.iterdir()):
        print("[模型] FSMN-VAD 已缓存，跳过下载")
        return True

    print("[模型] 预下载 FSMN-VAD 模型...")
    try:
        from funasr import AutoModel
        AutoModel(model="fsmn-vad", disable_update=True, hub="ms", device="cpu")
        print("[模型] FSMN-VAD 模型缓存完成")
        return True
    except Exception as e:
        print(f"[模型] FSMN-VAD 下载失败（非致命）: {e}")
        return False


def main():
    print("=" * 50)
    print("[模型] 检查并下载所需模型...")
    print("=" * 50)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    download_onnx_model()
    download_vad()

    print("[模型] 模型检查完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
