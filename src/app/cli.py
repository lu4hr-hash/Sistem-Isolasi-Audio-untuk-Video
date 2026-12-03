"""Antarmuka baris perintah (CLI) untuk menjalankan analisis video & isolasi suara atau web server."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config import Settings
from app.pipeline import run_full_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svi",
        description="Sistem Analisis Video Multimodal, Pemisahan 4 Kategori Suara, dan Isolasi Noise.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analisis video & isolasi suara secara langsung")
    p_analyze.add_argument("--video", required=True, help="Path file video input")
    p_analyze.add_argument("--user-audio", default=None, help="Path file rekaman audio pengguna")
    p_analyze.add_argument("--out", default=None, help="Direktori output hasil pemrosesan")
    p_analyze.add_argument(
        "--separation",
        choices=["auto", "demucs", "dsp"],
        default="auto",
        help="Backend pemisahan 4 kategori suara",
    )
    p_analyze.add_argument(
        "--whisper",
        choices=["auto", "faster-whisper", "openai-whisper", "off"],
        default="auto",
        help="Backend transkripsi pembahasan",
    )
    p_analyze.add_argument(
        "--noise-strength",
        type=float,
        default=0.85,
        help="Kekuatan isolasi noise (0.1 - 0.98)",
    )
    p_analyze.add_argument(
        "--offline",
        action="store_true",
        help="Jalankan tanpa mengunduh bobot model dari internet",
    )

    p_serve = sub.add_parser("serve", help="Jalankan antarmuka web FastAPI Dashboard")
    p_serve.add_argument("--host", default="127.0.0.1", help="Host bind server")
    p_serve.add_argument("--port", type=int, default=8000, help="Port server")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("app.web.server:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "analyze":
        video_path = Path(args.video)
        if not video_path.is_file():
            print(f"Error: File video tidak ditemukan: {video_path}", file=sys.stderr)
            return 1

        user_audio_path = Path(args.user_audio) if args.user_audio else None
        if user_audio_path is not None and not user_audio_path.is_file():
            print(
                f"Error: File rekaman audio pengguna tidak ditemukan: {user_audio_path}",
                file=sys.stderr,
            )
            return 1

        cfg = Settings(
            separation_backend=args.separation,
            whisper_backend=args.whisper,
            noise_reduction_strength=max(0.1, min(0.98, args.noise_strength)),
            allow_model_download=not args.offline,
        )
        out_dir = Path(args.out) if args.out else None

        report = run_full_pipeline(
            video_path=video_path,
            user_audio_path=user_audio_path,
            output_dir=out_dir,
            settings=cfg,
            on_progress=lambda pct, st: print(f"[{pct:5.1f}%] {st}"),
        )

        print("\n=== RINGKASAN HASIL ANALISIS & ISOLASI SUARA ===")
        print(f"Bahasa Sistem        : {report.programming_language}")
        print(f"Video                : {report.video_technical.file_name} ({report.video_technical.width}x{report.video_technical.height}, {report.video_technical.duration_formatted})")
        print(f"Kualitas Video       : {report.video_quality.overall_score}/100 ({report.video_quality.quality_grade})")
        print(f"Warna Video          : {report.video_color.summary}")
        print(f"Aktivitas Pengguna   : {report.user_behavior.primary_user_activity} ({report.user_behavior.camera_layout_mode})")
        print(f"Pembahasan           : {report.discussion.discussion_summary}")
        print(f"Pemisahan Kategori   : {report.category_separation.categories_energy_percent}")
        print(f"Tumpang-Tindih/Ganda : {report.overlap_isolation.summary}")
        print(f"Isolasi Noise        : {report.noise_isolation.summary}")
        print(f"Direktori Output     : {report.output_directory}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
