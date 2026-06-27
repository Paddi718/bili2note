"""音频预处理模块"""
import os
import subprocess
from pathlib import Path
from typing import Tuple, Optional
from pydub import AudioSegment
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_settings, PROJECT_ROOT


def load_audio(file_path: str) -> Tuple[np.ndarray, int]:
    """
    加载音频文件并转换为 numpy 数组

    Args:
        file_path: 音频文件路径

    Returns:
        (audio_data, sample_rate): 音频数据和采样率
    """
    audio = AudioSegment.from_file(file_path)

    # 转换为 16kHz, mono
    audio = audio.set_frame_rate(16000)
    audio = audio.set_channels(1)

    # 转换为 numpy 数组
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
    samples = samples / 32768.0  # 归一化到 [-1, 1]

    return samples, 16000


def convert_to_wav(input_path: str, output_path: Optional[str] = None) -> str:
    """
    将音频文件转换为 wav 格式（16kHz, mono, 16-bit）

    Args:
        input_path: 输入音频文件路径
        output_path: 输出文件路径，默认为同名 .wav 文件

    Returns:
        转换后的 wav 文件路径
    """
    if output_path is None:
        output_path = str(Path(input_path).with_suffix(".wav"))

    # 使用 ffmpeg 转换（更可靠）
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", "16000",  # 采样率 16kHz
        "-ac", "1",       # 单声道
        "-acodec", "pcm_s16le",  # 16-bit PCM
        output_path
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return output_path
    except subprocess.CalledProcessError as e:
        # 如果 ffmpeg 失败，尝试使用 pydub
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000)
        audio = audio.set_channels(1)
        audio.export(output_path, format="wav")
        return output_path


def get_audio_duration(file_path: str) -> float:
    """
    获取音频时长（秒）

    Args:
        file_path: 音频文件路径

    Returns:
        音频时长（秒）
    """
    audio = AudioSegment.from_file(file_path)
    return len(audio) / 1000.0


def split_audio_by_duration(
    file_path: str,
    chunk_duration: float = 300.0,
    output_dir: Optional[str] = None
) -> list:
    """
    将长音频按时长分割

    Args:
        file_path: 音频文件路径
        chunk_duration: 每段时长（秒），默认 5 分钟
        output_dir: 输出目录

    Returns:
        分割后的文件路径列表
    """
    settings = get_settings()
    if output_dir is None:
        output_dir = PROJECT_ROOT / settings.temp_dir / "chunks"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio = AudioSegment.from_file(file_path)
    audio = audio.set_frame_rate(16000)
    audio = audio.set_channels(1)

    chunk_ms = int(chunk_duration * 1000)
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start:start + chunk_ms]
        chunk_path = output_dir / f"chunk_{i:04d}.wav"
        chunk.export(str(chunk_path), format="wav")
        chunks.append(str(chunk_path))

    return chunks


def extract_audio_slice(
    audio_path: str,
    start_sec: float,
    end_sec: float,
    output_path: str
) -> str:
    """
    从音频文件中提取指定时间段，导出为 WAV

    Args:
        audio_path: 源音频路径
        start_sec: 起始时间（秒）
        end_sec: 结束时间（秒）
        output_path: 输出 wav 文件路径

    Returns:
        输出文件路径
    """
    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_frame_rate(16000).set_channels(1)

    start_ms = max(0, int(start_sec * 1000))
    end_ms = min(len(audio), int(end_sec * 1000))

    if end_ms - start_ms < 500:  # 跳过 < 0.5 秒的片段
        return None

    chunk = audio[start_ms:end_ms]
    chunk.export(output_path, format="wav")
    return output_path


def clean_temp_files(pattern: str = "*"):
    """清理临时文件"""
    settings = get_settings()
    temp_dir = PROJECT_ROOT / settings.temp_dir

    for file in temp_dir.glob(pattern):
        if file.is_file():
            try:
                os.remove(file)
            except Exception:
                pass