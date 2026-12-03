"""Kriteria 1e: Analisis pembahasan dalam video (transkripsi Whisper, kata kunci, topik, nada)."""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from app.schemas import (
    DiscussionAnalysisReport,
    DiscussionTopicChapter,
    TranscriptSegment,
)

STOPWORDS = {
    # Indonesia
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "ada", "jadi", "juga", "atau", "ya", "nih", "tuh", "sih", "lah",
    "deh", "dong", "kok", "kan", "kalau", "kalo", "karena", "aku", "saya", "gue",
    "gua", "kamu", "elu", "lu", "kita", "kami", "mereka", "dia", "nya", "tidak",
    "nggak", "gak", "ga", "enggak", "bisa", "akan", "sudah", "udah", "lagi",
    "masih", "mau", "harus", "bukan", "saja", "aja", "banget", "sekali", "lebih",
    "sama", "seperti", "gitu", "gini", "kayak", "buat", "apa", "siapa", "mana",
    "kapan", "kenapa", "gimana", "bagaimana", "nah", "oke", "ok", "halo", "hai",
    "guys", "teman", "yaudah", "terus", "trus", "terus", "abis", "lalu", "waktu",
    "saat", "baru", "sedang", "dalam", "oleh", "tentang", "pun", "biar", "supaya",
    # English
    "the", "and", "is", "are", "was", "were", "to", "of", "in", "that", "it",
    "for", "on", "with", "as", "this", "be", "at", "by", "from", "or", "an",
    "you", "we", "they", "he", "she", "i", "my", "your", "our", "so", "just",
    "like", "uh", "um", "yeah", "yes", "no", "not", "can", "will", "have",
    "has", "do", "does", "did", "but", "if", "then", "there", "here", "what",
}


def transcribe_audio_file(
    audio_path: Path,
    backend: str = "auto",
    model_name: str = "auto",
    allow_download: bool = True,
) -> tuple[str, str, str, list[TranscriptSegment]]:
    """Mentranskrip audio ke teks bertimestamp menggunakan Whisper lokal/cepat."""
    if backend == "off" or not audio_path.exists():
        return "unknown", "none", "", []

    # Cek apakah large-v3-turbo.pt sudah ada di cache lokal ~/.cache/whisper
    cached_turbo = Path.home() / ".cache" / "whisper" / "large-v3-turbo.pt"
    cached_whisper_pts = list((Path.home() / ".cache" / "whisper").glob("*.pt"))

    # Pilih backend terbaik
    chosen_backend = backend
    if backend == "auto":
        if not allow_download and cached_whisper_pts:
            chosen_backend = "openai-whisper"
        else:
            chosen_backend = "faster-whisper"

    if chosen_backend == "faster-whisper":
        try:
            from faster_whisper import WhisperModel

            target_model = "small" if model_name == "auto" else model_name
            model = WhisperModel(
                target_model,
                device="cpu",
                compute_type="int8",
                local_files_only=not allow_download,
            )
            seg_iter, info = model.transcribe(
                str(audio_path),
                beam_size=3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
            )
            segs: list[TranscriptSegment] = []
            texts: list[str] = []
            for seg in seg_iter:
                txt = seg.text.strip()
                if txt:
                    segs.append(
                        TranscriptSegment(
                            start=round(float(seg.start), 2),
                            end=round(float(seg.end), 2),
                            text=txt,
                        )
                    )
                    texts.append(txt)
            lang = str(getattr(info, "language", "unknown") or "unknown")
            return lang, f"faster-whisper ({target_model})", " ".join(texts), segs
        except Exception:
            if not allow_download and not cached_whisper_pts:
                return "unknown", "unavailable-offline", "", []
            chosen_backend = "openai-whisper"

    if chosen_backend == "openai-whisper":
        try:
            import whisper

            if model_name == "auto":
                if cached_turbo.exists():
                    target_model = "large-v3-turbo"
                elif cached_whisper_pts:
                    target_model = cached_whisper_pts[0].stem
                else:
                    target_model = "base"
            else:
                target_model = model_name

            if not allow_download and not (
                (Path.home() / ".cache" / "whisper" / f"{target_model}.pt").exists()
            ):
                return "unknown", "unavailable-offline", "", []

            model = whisper.load_model(target_model, device="cpu")
            res: dict[str, Any] = model.transcribe(str(audio_path), fp16=False)
            segs = [
                TranscriptSegment(
                    start=round(float(s["start"]), 2),
                    end=round(float(s["end"]), 2),
                    text=str(s["text"]).strip(),
                )
                for s in res.get("segments", [])
                if str(s.get("text", "")).strip()
            ]
            full_txt = str(res.get("text", "")).strip()
            lang = str(res.get("language", "unknown") or "unknown")
            return lang, f"openai-whisper ({target_model})", full_txt, segs
        except Exception:
            return "unknown", "unavailable", "", []

    return "unknown", "none", "", []


def _extract_keywords(text: str, top_k: int = 8) -> list[str]:
    tokens = re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS and not t.isdigit()]
    if not filtered:
        return []

    unigram_counts = Counter(filtered)
    bigram_counts = Counter(
        f"{filtered[i]} {filtered[i + 1]}"
        for i in range(len(filtered) - 1)
        if filtered[i] != filtered[i + 1]
    )

    scored: dict[str, float] = {}
    for word, cnt in unigram_counts.items():
        scored[word] = float(cnt)
    for bg, cnt in bigram_counts.items():
        if cnt >= 2:
            scored[bg] = float(cnt) * 2.2

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    return [item[0] for item in ranked[:top_k]]


def _detect_emotion_or_tone(text: str) -> str:
    if not text.strip():
        return "Netral / Non-Verbal (Minim Ucapan)"

    # Coba model emosi Indonesia jika sudah ada di cache lokal HuggingFace
    try:
        from transformers import pipeline

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        clf = pipeline(
            "text-classification",
            model="StevenLimcorn/indonesian-roberta-base-emotion-classifier",
            local_files_only=True,
            device=-1,
        )
        out = clf(text[:1200], truncation=True)
        if out and isinstance(out, list):
            label = str(out[0].get("label", "")).lower()
            score = float(out[0].get("score", 0.0))
            label_map = {
                "happy": "Antusias / Positif",
                "joy": "Antusias / Positif",
                "anger": "Tegas / Emosional",
                "fear": "Tegang / Waspada",
                "sadness": "Serius / Melankolis",
                "love": "Ramah / Hangat",
            }
            mapped = label_map.get(label, label.title())
            return f"{mapped} ({score * 100:.0f}%)"
    except Exception:
        pass

    lower = text.lower()
    exclam = text.count("!")
    quest = text.count("?")
    if exclam >= 2 or any(w in lower for w in ("mantap", "keren", "gila", "wow", "seru", "menang", "nice")):
        return "Antusias / Ekspresif"
    if quest >= 2 or any(w in lower for w in ("bagaimana", "kenapa", "mengapa", "apakah")):
        return "Informatif / Eksploratif"
    return "Informatif / Netral"


def _build_chapters(segments: list[TranscriptSegment]) -> list[DiscussionTopicChapter]:
    if not segments:
        return []

    groups: list[list[TranscriptSegment]] = [[segments[0]]]
    for seg in segments[1:]:
        prev = groups[-1][-1]
        group_dur = seg.end - groups[-1][0].start
        if (seg.start - prev.end >= 4.0) or (group_dur >= 28.0):
            groups.append([seg])
        else:
            groups[-1].append(seg)

    chapters: list[DiscussionTopicChapter] = []
    for idx, grp in enumerate(groups, start=1):
        combined = " ".join(s.text for s in grp)
        kws = _extract_keywords(combined, top_k=3)
        label = ", ".join(k.title() for k in kws) if kws else f"Bagian Pembahasan {idx}"
        snippet = combined[:220].strip()
        if len(combined) > 220:
            snippet += "..."
        chapters.append(
            DiscussionTopicChapter(
                start=grp[0].start,
                end=grp[-1].end,
                topic_label=label,
                summary=snippet,
            )
        )
    return chapters


def analyze_video_discussion(
    clean_speech_audio: Path,
    whisper_backend: str = "auto",
    whisper_model: str = "auto",
    allow_download: bool = True,
    screen_context_hint: str | None = None,
) -> DiscussionAnalysisReport:
    """Menganalisis topik pembahasan video dari transkripsi ucapan bersih."""
    lang, used_backend, full_text, segments = transcribe_audio_file(
        clean_speech_audio,
        backend=whisper_backend,
        model_name=whisper_model,
        allow_download=allow_download,
    )

    if not full_text and segments:
        full_text = " ".join(s.text for s in segments)

    keywords = _extract_keywords(full_text, top_k=8)
    chapters = _build_chapters(segments)
    tone = _detect_emotion_or_tone(full_text)

    if full_text.strip():
        kw_text = ", ".join(keywords[:5]) if keywords else "percakapan umum"
        preview = full_text[:280].strip()
        if len(full_text) > 280:
            preview += "..."
        summary = (
            f"Video membahas topik terkait {kw_text} (bahasa terdeteksi: {lang}, "
            f"nada bicara: {tone}). Ringkasan ucapan: \"{preview}\""
        )
    else:
        ctx = screen_context_hint or "aktivitas visual/audio non-verbal"
        summary = (
            f"Tidak ada dialog ucapan yang terdeteksi jelas dalam video; "
            f"pembahasan berfokus pada {ctx.lower()}."
        )

    return DiscussionAnalysisReport(
        detected_language=lang,
        transcription_backend=used_backend,
        full_transcript=full_text,
        segments=segments,
        keywords=keywords,
        chapters=chapters,
        tone_or_emotion=tone,
        discussion_summary=summary,
    )
