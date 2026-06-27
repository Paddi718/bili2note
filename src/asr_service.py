"""FunASR 语音识别服务 — VAD 前置 + 并行分片"""
import asyncio
import os
import re
import uuid
from pathlib import Path
from typing import List, Dict

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_settings, PROJECT_ROOT


class ASRService:
    """FunASR 语音识别服务（优化版）

    1. VAD 前置 — 先检测语音段，只对有声部分做 ASR，跳过静音
    2. 并行分片 — 多语音段 / 长音频分块并发处理
    3. Semaphore 控制并发，避免内存溢出
    """

    MERGE_GAP = 1.5
    MAX_CHUNK_DURATION = 60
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

        import torch
        from funasr import AutoModel

        # 限制每个 chunk 的线程数，避免多路并行时抢核
        # 6路并行 × 2核 = 12线程，不会超抢 8-16 核 CPU
        chunk_threads = max(1, (torch.get_num_threads() or 4) // max(1, self.settings.asr_max_concurrent // 2))
        torch.set_num_threads(chunk_threads)
        torch.set_num_interop_threads(chunk_threads)
        print(f"[ASR] PyTorch 线程数: {chunk_threads} (并发 {self.settings.asr_max_concurrent})")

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
            vad = self._get_vad_model()

        result = await asyncio.to_thread(
            vad.generate,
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
        result = []
        for seg in segments:
            dur = seg["end"] - seg["start"]
            if dur <= self.MAX_CHUNK_DURATION:
                result.append(seg)
            else:
                pos = seg["start"]
                while pos < seg["end"]:
                    end = min(pos + self.MAX_CHUNK_DURATION, seg["end"])
                    result.append({"start": pos, "end": end})
                    pos = end
        return result

    def _prepare_speech_chunks(self, audio_path: str, vad_segments: List[Dict]) -> List[Dict]:
        from audio_processor import extract_audio_slice

        merged = self._merge_vad_segments(vad_segments)
        chunks = self._split_long_segments(merged)

        temp_dir = PROJECT_ROOT / self.settings.temp_dir / "speech_chunks"
        temp_dir.mkdir(parents=True, exist_ok=True)

        result = []
        for chunk in chunks:
            chunk_id = uuid.uuid4().hex[:8]
            out_path = str(temp_dir / f"sp_{chunk_id}.wav")
            saved = extract_audio_slice(audio_path, chunk["start"], chunk["end"], out_path)
            if saved:
                result.append({"path": saved, "start": chunk["start"], "end": chunk["end"]})
        return result

    # ============================================================
    #  ASR 推理
    # ============================================================

    async def _run_asr(self, audio_path: str, language: str) -> str:
        """对一段音频执行 ASR，返回文本"""
        async with self._model_sem:
            model = self._get_model()

        def _infer():
            import torch
            with torch.inference_mode():
                return model.generate(
                    input=audio_path,
                    cache={},
                    language=language,
                    use_itn=True,
                    batch_size_s=60,
                )

        result = await asyncio.to_thread(_infer)

        if not result or len(result) == 0:
            return ""
        return self._clean_text(result[0].get("text", ""))

    async def _transcribe_full(self, audio_path: str, language: str) -> List[Dict]:
        """全量 ASR（VAD 失败时回退）"""
        text = await self._run_asr(audio_path, language)
        if not text.strip():
            return []

        try:
            vad_segments = await self._get_vad_segments(audio_path)
        except Exception:
            vad_segments = []

        if vad_segments:
            return self._align_text_to_vad(text, vad_segments)
        return [{"start": 0, "end": 0, "text": text}]

    async def transcribe(
        self, audio_path: str, language: str = "auto", show_progress: bool = True
    ) -> List[Dict]:
        """转写音频（VAD 前置 + 并行分片）"""

        try:
            vad_segments = await self._get_vad_segments(audio_path)
        except Exception as e:
            print(f"[ASR] VAD 失败: {e}，回退全量转写")
            return await self._transcribe_full(audio_path, language)

        if not vad_segments:
            print("[ASR] 未检测到语音，尝试全量转写")
            return await self._transcribe_full(audio_path, language)

        chunks = self._prepare_speech_chunks(audio_path, vad_segments)
        if not chunks:
            return []

        print(
            f"[ASR] VAD {len(vad_segments)}段 -> {len(chunks)}chunk "
            f"({self.settings.asr_max_concurrent}路并行)"
        )

        async def process_chunk(chunk: Dict) -> Dict:
            text = await self._run_asr(chunk["path"], language)
            return {"start": chunk["start"], "end": chunk["end"], "text": text}

        results = await asyncio.gather(*[process_chunk(c) for c in chunks])
        segments = [r for r in results if r["text"].strip()]
        segments.sort(key=lambda s: s["start"])
        return segments

    # ============================================================
    #  长音频分段并行
    # ============================================================

    async def transcribe_long_audio(
        self, audio_path: str, language: str = "auto",
        chunk_duration: float = 600.0, show_progress: bool = True
    ) -> List[Dict]:
        from audio_processor import get_audio_duration, split_audio_by_duration

        duration = get_audio_duration(audio_path)
        if duration <= chunk_duration:
            return await self.transcribe(audio_path, language, show_progress)

        print(f"[ASR] 长音频 {duration:.0f}s，{self.settings.asr_max_concurrent}路并行分段")
        chunks = split_audio_by_duration(audio_path, chunk_duration)

        async def process_chunk(i: int, path: str) -> List[Dict]:
            segs = await self.transcribe(path, language, False)
            offset = i * chunk_duration
            for s in segs:
                s["start"] += offset
                s["end"] += offset
            return segs

        results = await asyncio.gather(*[process_chunk(i, p) for i, p in enumerate(chunks)])
        all_segments = []
        for segs in results:
            all_segments.extend(segs)
        all_segments.sort(key=lambda s: s["start"])
        return all_segments

    def _clean_text(self, raw: str) -> str:
        return re.sub(r"<\|[^|]*\|>", "", raw).strip()

    def _align_text_to_vad(self, text: str, vad_segments: List[Dict]) -> List[Dict]:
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
            avg = len(text) / max(len(vad_segments), 1)
            idx = 0
            for seg in vad_segments:
                end = min(idx + int(avg), len(text))
                t = text[idx:end].strip()
                if t:
                    segments.append({"start": seg["start"], "end": seg["end"], "text": t})
                idx = end
        return segments


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]" if h > 0 else f"[{m:02d}:{s:02d}]"


def format_transcript(segments: List[Dict], include_timestamp: bool = True) -> str:
    lines = []
    for seg in segments:
        if include_timestamp and seg.get("start", 0) > 0:
            lines.append(f"{format_timestamp(seg['start'])} {seg['text']}")
        else:
            lines.append(seg["text"])
    return "\n".join(lines)
