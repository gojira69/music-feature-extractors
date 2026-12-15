"""Unified command-line interface (``music-extract``) for all extraction pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path

from music_extractors import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="music-extract",
        description="Unified metadata, Essentia audio, and lyrics/NLI extraction CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. download
    p_dl = sub.add_parser("download", help="Resumable YouTube audio + metadata downloader.")
    p_dl.add_argument("--input-csv", type=Path, required=True, help="CSV with url, title, artist.")
    p_dl.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    p_dl.add_argument("--limit", type=int, default=None, help="Max tracks to process.")
    p_dl.add_argument("--force", action="store_true", help="Re-download existing tracks.")

    # 2. metadata
    p_meta = sub.add_parser("metadata", help="Build clean informed per-track metadata JSONs + CSV.")
    p_meta.add_argument("--status-json", type=Path, required=True, help="Path to downloader status.json.")
    p_meta.add_argument("--out-dir", type=Path, required=True, help="Output dir for informed JSONs.")
    p_meta.add_argument("--summary-csv", type=Path, required=True, help="Output summary CSV path.")

    # 3. essentia
    p_ess = sub.add_parser(
        "essentia",
        help="Low-RAM 3-stage Essentia VA, genre, and mood/theme extraction (auto-downloads missing models).",
    )
    ess_src = p_ess.add_mutually_exclusive_group(required=True)
    ess_src.add_argument("--download-summary", type=Path, help="download_summary.csv path.")
    ess_src.add_argument("--audio-dir", type=Path, help="Directory of audio files.")
    p_ess.add_argument("--pattern", type=str, default="*.wav", help="Glob pattern with --audio-dir.")
    p_ess.add_argument("--models-dir", type=Path, required=True, help="Essentia models directory.")
    p_ess.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    p_ess.add_argument(
        "--stages",
        nargs="+",
        choices=("effnet", "musicnn", "vggish"),
        default=["effnet", "musicnn", "vggish"],
        help="Essentia stages to run (default: all three).",
    )
    p_ess.add_argument("--batch-size", type=int, default=25, help="Tracks per worker subprocess.")
    p_ess.add_argument("--cooldown", type=float, default=0.25, help="Cooldown seconds between tracks.")
    p_ess.add_argument("--retry-errors", action="store_true", help="Retry previously failed tracks.")
    p_ess.add_argument(
        "--no-auto-download",
        action="store_true",
        help="Fail instead of downloading missing Essentia model files.",
    )

    # 4. essentia-models
    p_em = sub.add_parser("essentia-models", help="Download or verify Essentia TensorFlow model files.")
    p_em.add_argument("--models-dir", type=Path, required=True, help="Target models directory.")
    p_em.add_argument("--overwrite", action="store_true", help="Re-download existing files.")

    # 5. lyrics
    p_lyr = sub.add_parser("lyrics", help="Batch lyrics extraction via syncedlyrics.")
    p_lyr.add_argument("--input-csv", type=Path, required=True, help="CSV with title, artist, url/id.")
    p_lyr.add_argument("--out-dir", type=Path, required=True, help="Output directory for .lrc & manifest.")
    p_lyr.add_argument("--limit", type=int, default=None, help="Max tracks to process.")

    # 6. nli
    p_nli = sub.add_parser(
        "nli",
        help="Zero-shot NLI scoring for lyrical themes or emotions (auto-downloads HF models).",
    )
    p_nli.add_argument("--lrc-dir", type=Path, required=True, help="Directory of .lrc plain-text files.")
    p_nli.add_argument("--bank", choices=("themes", "emotions"), required=True, help="Default label bank.")
    p_nli.add_argument(
        "--labels-file",
        type=Path,
        default=None,
        help="Optional .txt/.json/.csv file overriding the default label bank.",
    )
    p_nli.add_argument(
        "--template",
        type=str,
        default=None,
        help="Optional hypothesis template containing '{}' (e.g. 'These lyrics express {}.').",
    )
    p_nli.add_argument(
        "--model",
        type=str,
        default=None,
        help="Hugging Face NLI model ID or local path (auto-downloaded if missing).",
    )
    p_nli.add_argument("--out-csv", type=Path, required=True, help="Output scores CSV.")
    p_nli.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        from music_extractors.metadata import DownloadConfig, YouTubeDownloader

        dl = YouTubeDownloader(DownloadConfig(output_dir=args.out_dir))
        dl.run(args.input_csv, limit=args.limit, force=args.force)
        return 0

    if args.command == "metadata":
        from music_extractors.metadata import build_informed_metadata

        build_informed_metadata(args.status_json, args.out_dir, args.summary_csv)
        return 0

    if args.command == "essentia":
        from music_extractors.audio import EssentiaConfig, EssentiaExtractorPipeline

        cfg = EssentiaConfig(
            models_dir=args.models_dir,
            out_dir=args.out_dir,
            batch_size=args.batch_size,
            cooldown_sec=args.cooldown,
            stages=tuple(args.stages),
            auto_download=not args.no_auto_download,
        )
        audio_files = sorted(args.audio_dir.glob(args.pattern)) if args.audio_dir else None
        EssentiaExtractorPipeline(cfg).run(
            args.download_summary,
            audio_files=audio_files,
            retry_errors=args.retry_errors,
        )
        return 0

    if args.command == "essentia-models":
        from music_extractors.audio import download_essentia_models

        download_essentia_models(args.models_dir, overwrite=args.overwrite)
        return 0

    if args.command == "lyrics":
        from music_extractors.lyrics import SyncedLyricsExtractor

        SyncedLyricsExtractor(args.out_dir).run(args.input_csv, limit=args.limit)
        return 0

    if args.command == "nli":
        from music_extractors.lyrics import (
            DEFAULT_EMOTION_TEMPLATE,
            DEFAULT_NLI_MODEL,
            DEFAULT_THEME_TEMPLATE,
            EMOTION_BANK,
            THEME_BANK,
            ZeroShotLyricsScorer,
        )

        labels = args.labels_file if args.labels_file is not None else (
            THEME_BANK if args.bank == "themes" else EMOTION_BANK
        )
        template = args.template or (
            DEFAULT_THEME_TEMPLATE if args.bank == "themes" else DEFAULT_EMOTION_TEMPLATE
        )
        scorer = ZeroShotLyricsScorer(
            model_name=args.model or DEFAULT_NLI_MODEL,
            batch_size=args.batch_size,
        )
        scorer.score_directory(
            args.lrc_dir,
            labels=labels,
            hypothesis_template=template,
            out_csv=args.out_csv,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
