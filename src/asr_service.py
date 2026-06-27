"""FunASR 语音识别服务 — VAD 前置 + 并行分片优化"""
import asyncio
import os
import re
import uuid
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_settings, PROJECT_ROOT


class ASRService:
    """FunASR 语音识别服务

    优化策略:
    1. VAD 前置 — 先检测语音段，只对有声部分做 ASR，跳过静音
    2. 并行分片 — 多个语音段 / 长音频分块并发处理
    """

    # 合并相邻语音段的间隔阈值（秒）
    MERGE_GAP = 1.5
    # 单个 ASR chunk 的最大时长（秒），超过则再切
    MAX_CHUNK_DURATION = 60.0
    # 最小语音段时长（秒），太短跳过
    MIN_SPEECH_DURATION = 0.5

    def __init__(self):
        self.model = None
        self.vad_model = None
        self.settings = get_settings()
        self._model_sem = asyncio.Semaphore(self.settings.asr_max_concurrent)
        self._vad_lock = asyncio.Lock()

    # ============================================================
    #  模型懒加载
    # ============================================================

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
        """懒加载 VAD 模型"""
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

    # ============================================================
    #  VAD 语音检测
    # ============================================================

    async def _get_vad_segments(self, audio_path: str) -> List[Dict]:
        """VAD 检测语音段，返回 [{start, end}, ...]"""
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
                if end_sec - start_sec >= self.MIN_SPEECH_DURATION:
                    segments.append({"start": start_sec, "end": end_sec})

        return segments

    # ============================================================
    #  VAD 段 → 均衡 ASR chunk
    # ============================================================

    def _merge_vad_segments(self, segments: List[Dict]) -> List[Dict]:
        """合并相邻语音段，避免碎片过多"""
        if not segments:
            return []

        merged = []
        current = dict(segments[0])

        for seg in segments[1:]:
            if seg["start"] - current["end"] <= self.MERGE_GAP:
                current["end"] = seg["end"]
            else:
                merged.append(current)
                current = dict(seg)
        merged.append(current)
        return merged

    def _split_long_segments(self, segments: List[Dict]) -> List[Dict]:
        """将过长的语音段切分为 MAX_CHUNK_DURATION 大小的 chunk"""
        result = []
        for seg in segments:
            duration = seg["end"] - seg["start"]
            if duration <= self.MAX_CHUNK_DURATION:
                result.append(seg)
            else:
                pos = seg["start"]
                while pos < seg["end"]:
                    end = min(pos + self.MAX_CHUNK_DURATION, seg["end"])
                    result.append({"start": pos, "end": end})
                    pos = end
        return result

    def _prepare_speech_chunks(
        self, audio_path: str, vad_segments: List[Dict]
    ) -> List[Dict]:
        """
        从 VAD 结果生成 ASR 用的音频 chunk
        返回 [{"path": wav_path, "start": sec, "end": sec}, ...]
        """
        from audio_processor import extract_audio_slice

        # 1. 合并相邻段
        merged = self._merge_vad_segments(vad_segments)

        # 2. 切分过长段
        chunks = self._split_long_segments(merged)

        # 3. 导出音频切片
        temp_dir = PROJECT_ROOT / self.settings.temp_dir / "speech_chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)

        result = []
        for chunk in chunks:
            chunk_id = uuid.uuid4().hex[:8]
            out_path = str(temp_dir / f"sp_{chunk_id}.wav")

            saved = extract_audio_slice(
                audio_path, chunk["start"], chunk["end"], out_path
            )
            if saved:
                result.append({
                    "path": saved,
                    "start": chunk["start"],
                    "end": chunk["end"],
                })

        return result

    # ============================================================
    #  ASR 推理
    # ============================================================

    async def _run_asr(self, audio_path: str, language: str) -> str:
        """对一段音频执行 ASR，返回清洗后的文本"""
        async with self._model_sem:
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
            return ""

        return self._clean_text(result[0].get("text", ""))

    async def _transcribe_full(self, audio_path: str, language: str) -> List[Dict]:
        """全量 ASR（VAD 失败时的回退方案）"""
        text = await self._run_asr(audio_path, language)

        if not text.strip():
            return []

        # 尝试 VAD 获取时间戳
        try:
            vad_segments = await self._get_vad_segments(audio_path)
        except Exception:
            vad_segments = []

        if vad_segments:
            return self._align_text_to_vad(text, vad_segments)

        return [{"start": 0, "end": 0, "text": text}]

    async def transcribe(
        self,
        audio_path: str,
        language: str = "auto",
        show_progress: bool = True
    ) -> List[Dict]:
        """
        转写音频（VAD 前置 + 并行分片）

        Args:
            audio_path: 音频文件路径
            language: 语言，auto 为自动检测
            show_progress: 是否显示进度

        Returns:
            [{"start": sec, "end": sec, "text": str}, ...]
        """

        # Step 1: VAD 检测语音段
        try:
            vad_segments = await self._get_vad_segments(audio_path)
        except Exception as e:
            print(f"[ASR] VAD 失败: {e}，回退到全量转写")
            return await self._transcribe_full(audio_path, language)

        if not vad_segments:
            print("[ASR] 未检测到语音，尝试全量转写")
            return await self._transcribe_full(audio_path, language)

        # Step 2: 准备语音 chunk（合并 + 切分 + 导出）
        chunks = self._prepare_speech_chunks(audio_path, vad_segments)

        if not chunks:
            return []

        print(
            f"[ASR] VAD 检测到 {len(vad_segments)} 个语音段，"
            f"合并为 {len(chunks)} 个 chunk，并行处理中..."
        )

        # Step 3: 并行 ASR
        async def process_chunk(chunk: Dict) -> Dict:
            text = await self._run_asr(chunk["path"], language)
            return {
                "start": chunk["start"],
                "end": chunk["end"],
                "text": text,
            }

        tasks = [process_chunk(c) for c in chunks]
        results = await asyncio.gather(*tasks)

        # 过滤空结果，按时间排序
        segments = [r for r in results if r["text"].strip()]
        segments.sort(key=lambda s: s["start"])

        return segments

    # ============================================================
    #  长音频分段并行
    # ============================================================

    async def transcribe_long_audio(
        self,
        audio_path: str,
        language: str = "auto",
        chunk_duration: float = 600.0,
        show_progress: bool = True
    ) -> List[Dict]:
        """
        转写长音频（自动分段 + 并行处理）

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

        print(f"[ASR] 长音频 {duration:.1f}s，分段并行处理...")
        chunks = split_audio_by_duration(audio_path, chunk_duration)
        print(f"[ASR] 分为 {len(chunks)} 段，{self.settings.asr_max_concurrent} 路并行")

        # 并行处理所有 chunk
        async def process_chunk(i: int, chunk_path: str) -> List[Dict]:
            segments = await self.transcribe(chunk_path, language, False)
            offset = i * chunk_duration
            for seg in segments:
                seg["start"] += offset
                seg["end"] += offset
            return segments

        tasks = [process_chunk(i, p) for i, p in enumerate(chunks)]
        results = await asyncio.gather(*tasks)

        # 合并排序
        all_segments = []
        for segs in results:
            all_segments.extend(segs)
        all_segments.sort(key=lambda s: s["start"])

        return all_segments

    def _clean_text(self, raw: str) -> str:
        """移除 SenseVoice 输出的标签"""
        return re.sub(r"<\|[^|]*\|>", "", raw).strip()

    def _align_text_to_vad(
        self, text: str, vad_segments: List[Dict]
    ) -> List[Dict]:
        """将整段文本按标点拆分后对齐到 VAD 时间戳"""
        text_chunks = re.split(r"([。！？；\n]+)", text)
        text_chunks = [c for c in text_chunks if c.strip()]

        segments = []
        if len(text_chunks) <= len(vad_segments):
            for i, chunk in enumerate(text_chunks):
                if i < len(vad_segments):
                    segments.append({
                        "start": vad_segments[i]["start"],
                        "end": vad_segments[i]["end"],
                        "text": chunk.strip()
                    })
        else:
            avg_chars = len(text) / max(len(vad_segments), 1)
            char_idx = 0
            for seg in vad_segments:
                end_idx = min(char_idx + int(avg_chars), len(text))
                segment_text = text[char_idx:end_idx].strip()
                if segment_text:
                    segments.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": segment_text
                    })
                char_idx = end_idx
        return segments


def format_timestamp(seconds: float) -> str:
    """将秒数格式化为 [HH:MM:SS]"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"[{hours:02d}:{minutes:02d}:{secs:02d}]" if hours > 0 else f"[{minutes:02d}:{secs:02d}]"


def format_transcript(segments: List[Dict], include_timestamp: bool = True) -> str:
    """格式化转写结果为文本"""
    lines = []
    for seg in segments:
        if include_timestamp and seg.get("start", 0) > 0:
            lines.append(f"{format_timestamp(seg['start'])} {seg['text']}")
        else:
            lines.append(seg["text"])
    return "\n".join(lines)
