"""配置管理模块"""
import os
import yaml
from functools import lru_cache
from pathlib import Path
from typing import Optional


# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# 配置文件路径
CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def load_config() -> dict:
    """从配置文件加载配置"""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}
    return {}


def save_config(config: dict) -> bool:
    """保存配置到文件"""
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)
        return True
    except Exception as e:
        print(f"[Config] 保存配置失败: {e}")
        return False


def get_llm_config() -> dict:
    """获取 LLM 配置（环境变量优先）"""
    config = load_config()
    return {
        "api_base": os.environ.get("LLM_API_BASE", config.get("llm_api_base", "")),
        "api_key": os.environ.get("LLM_API_KEY", config.get("llm_api_key", "")),
        "model": os.environ.get("LLM_MODEL", config.get("llm_model", "")),
    }


def set_llm_config(api_base: str, api_key: str, model: str) -> bool:
    """保存 LLM 配置"""
    config = load_config()
    config["llm_api_base"] = api_base
    config["llm_api_key"] = api_key
    config["llm_model"] = model
    return save_config(config)


class Settings:
    """应用设置（环境变量优先）"""

    def __init__(self):
        config = load_config()

        # FunASR 模型配置
        self.asr_model_dir = os.environ.get(
            "ASR_MODEL_DIR", config.get("asr_model_dir", "models/SenseVoiceSmall")
        )
        self.asr_max_concurrent = int(os.environ.get(
            "ASR_MAX_CONCURRENT", config.get("asr_max_concurrent", 2)
        ))

        # 临时文件目录
        self.temp_dir = os.environ.get(
            "TEMP_DIR", config.get("temp_dir", "temp")
        )

        # OpenAI 兼容 API 配置
        self.llm_api_base = os.environ.get(
            "LLM_API_BASE", config.get("llm_api_base", "")
        )
        self.llm_api_key = os.environ.get(
            "LLM_API_KEY", config.get("llm_api_key", "")
        )
        self.llm_model = os.environ.get(
            "LLM_MODEL", config.get("llm_model", "")
        )


@lru_cache()
def get_settings() -> Settings:
    return Settings()