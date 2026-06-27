"""FunASR 语音识别服务"""
import asyncio
import re
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_settings, PROJECT_ROOT


class ASRService:
    """FunASR 语音识别服务"""

    def __init__(self):
        self.model = None
        self.vad_model = None
        self.settings = get_settings()
        self._model_lock = asyncio.Lock()
        self._vad_lock = asyncio.Lock()

    def _get_model(self):
        """懒加载 FunASR 模型"""
        if self.model is not None:
            return self.model

        from funasr import AutoModel

        model_dir = PROJECT_ROOT / self.settings.asr_model_dir
        model_dir = str(model_dir)

        print(f"[ASR] 加载 FunASR 模型: {model_dir}")

        self.model = AutoModel(
            model=model_dir,
            vad_kwargs={"max_single_segment_time": 30000},
            disable_update=True,
            hub="hf",
        )

        print("[ASR] 模型加载完成")
        return self.model

    def _get_vad_model(self):
        """懒加载 VAD 模型（用于获取时间戳）"""
        if self.vad_model is not None:
            return self.vad_model

        from funasr import AutoModel

        print("[ASR] 加载 VAD 模型")
        self.vad_model = AutoModel(
            model="fsmn-vad",
            disable_update=True,
            hub="ms",
        )
        print("[ASR] VAD 模型加载完成")
        return self.vad_model

    async def _get_vad_segments(self, audio_path: str) -> List[Dict]:
        """使用 VAD 获取语音段时间戳"""
        async with self._vad_lock:
            vad_model = self._get_vad_model()

        result = await asyncio.to_thread(
            vad_model.generate,
            input=audio_path,
            cache={},
            max_single_segment_time=30000,
        )

        if not result or len(result) == 0:
            return []

        segments = []
        value = result[0].get("value", [])
        for seg in value:
            if isinstance(seg, list) and len(seg) >= 2:
                start_sec = seg[0] / 1000.0
                end_sec = seg[1] / 1000.0
                segments.append({"start": start_sec, "end": end_sec})

        return segments

    async def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
        show_progress: bool = True
    ) -> List[Dict]:
        """
        转写音频文件

        Args:
            audio_path: 音频文件路径
            language: 语言，auto 为自动检测
            show_progress: 是否显示进度

        Returns:
            转写结果列表，每个元素包含:
            - start: 开始时间（秒）
            - end: 结束时间（秒）
            - text: 转写文本
        """
        async with self._model_lock:
            model = self._get_model()

        result = await asyncio.to_thread(
            model.generate,
            input=audio_path,
            cache={},
            language=language,
            use_itn=True,
            batch_size_s=60,
        )

        if not result or len(result) == 0:
            return []

        text = self._clean_text(result[0].get("text", ""))
        if not text.strip():
            return []

        try:
            vad_segments = await self._get_vad_segments(audio_path)
        except Exception as e:
            print(f"[ASR] VAD 获取时间戳失败: {e}")
            vad_segments = []

        if vad_segments:
            segments = []
            text_chunks = re.split(r"([。！？；\n]+)", text)
            text_chunks = [c for c in text_chunks if c.strip()]

            if len(text_chunks) <= len(vad_segments):
                for i, chunk in enumerate(text_chunks):
                    if i < len(vad_segments):
                        segments.append({
                            "start": vad_segments[i]["start"],
                            "end": vad_segments[i]["end"],
                            "text": chunk.strip()
                        })
            else:
                avg_chars_per_segment = len(text) / max(len(vad_segments), 1)
                char_idx = 0
                for seg in vad_segments:
                    end_idx = min(char_idx + int(avg_chars_per_segment), len(text))
                    segment_text = text[char_idx:end_idx].strip()
                    if segment_text:
                        segments.append({
                            "start": seg["start"],
                            "end": seg["end"],
                            "text": segment_text
                        })
                    char_idx = end_idx
            return segments

        return [{
            "start": 0,
            "end": 0,
            "text": text
        }]

    def _clean_text(self, raw: str) -> str:
        """移除 SenseVoice 输出的标签（<|zh|><|SAD|>等）"""
        tag_pattern = re.compile(r"<\|[^|]*\|>")
        return tag_pattern.sub("", raw).strip()

    async def transcribe_long_audio(
        self,
        audio_path: str,
        language: str = "auto",
        chunk_duration: float = 600.0,
        show_progress: bool = True
    ) -> List[Dict]:
        """
        转写长音频（自动分段处理）

        Args:
            audio_path: 音频文件路径
            language: 语言
            chunk_duration: 分段时长（秒），默认 10 分钟
            show_progress: 是否显示进度

        Returns:
            转写结果列表
        """
        from audio_processor import get_audio_duration, split_audio_by_duration

        duration = get_audio_duration(audio_path)

        if duration <= chunk_duration:
            return await self.transcribe(audio_path, language, show_progress)

        print(f"[ASR] 音频时长 {duration:.1f}秒，开始分段处理...")
        chunks = split_audio_by_duration(audio_path, chunk_duration)

        all_segments = []
        offset = 0.0

        iterator = tqdm(chunks, desc="转写进度") if show_progress else chunks

        for chunk_path in iterator:
            segments = await self.transcribe(chunk_path, language, False)

            for seg in segments:
                seg["start"] += offset
                seg["end"] += offset
                all_segments.append(seg)

            offset += chunk_duration

        return all_segments


def format_timestamp(seconds: float) -> str:
    """将秒数格式化为 [HH:MM:SS] 格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    else:
        return f"[{minutes:02d}:{secs:02d}]"


def format_transcript(segments: List[Dict], include_timestamp: bool = True) -> str:
    """
    格式化转写结果为文本

    Args:
        segments: 转写结果段落列表
        include_timestamp: 是否包含时间戳

    Returns:
        格式化后的文本
    """
    lines = []
    for seg in segments:
        if include_timestamp and seg.get("start", 0) > 0:
            timestamp = format_timestamp(seg["start"])
            lines.append(f"{timestamp} {seg['text']}")
        else:
            lines.append(seg["text"])

    return "\n".join(lines)