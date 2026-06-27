"""
模型下载脚本 — 容器启动时自动检查并下载缺失的模型

- SenseVoiceSmall: 语音识别模型 (from ModelScope)
- FSMN-VAD: 语音活动检测模型 (from ModelScope)
"""
import os
import sys
from pathlib import Path

MODELS_DIR = Path("/app/models")
SENSE_VOICE_DIR = MODELS_DIR / "SenseVoiceSmall"


def download_sensevoice():
    """下载 SenseVoiceSmall 模型"""
    model_files = [
        "model.pt",
        "configuration.json",
        "config.yaml",
        "chn_jpn_yue_eng_ko_spectok.bpe.model",
        "am.mvn",
    ]
    existing = [f for f in model_files if (SENSE_VOICE_DIR / f).exists()]
    if len(existing) >= 4:
        print(f"[模型] SenseVoiceSmall 已存在 ({len(existing)} 个文件)，跳过下载")
        return True

    print("[模型] SenseVoiceSmall 未下载，开始从 ModelScope 下载...")
    try:
        from modelscope import snapshot_download
        snapshot_download(
            "iic/SenseVoiceSmall",
            cache_dir=str(MODELS_DIR),
            local_dir=str(SENSE_VOICE_DIR),
        )
        print("[模型] SenseVoiceSmall 下载完成")
        return True
    except Exception as e:
        print(f"[模型] SenseVoiceSmall 下载失败: {e}")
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
        model = AutoModel(
            model="fsmn-vad",
            disable_update=True,
            hub="ms",
            device="cpu",
        )
        dummy_input = os.path.join(os.path.dirname(__file__), "temp")
        os.makedirs(dummy_input, exist_ok=True)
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
    SENSE_VOICE_DIR.mkdir(parents=True, exist_ok=True)

    success = download_sensevoice()
    if not success:
        print("[模型] 警告: SenseVoiceSmall 下载失败，ASR 功能可能不可用")
        # 不退出，让应用仍然启动（可能是首次运行，网络问题等）

    download_vad()

    print("[模型] 模型检查完成")
    print("=" * 50)


if __name__ == "__main__":
    main()
