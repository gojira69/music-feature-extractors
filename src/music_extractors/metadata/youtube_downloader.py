"""Resumable YouTube audio and metadata downloader using ``yt-dlp`` and ``ffmpeg``."""

from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
from tqdm import tqdm

from music_extractors.utils.audio import (
    check_ffmpeg_available,
    convert_to_wav,
    inspect_audio,
)
from music_extractors.utils.io import atomic_write_json, load_json, setup_logger
from music_extractors.utils.text import extract_youtube_video_id

YOUTUBE_DOMAINS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)

SUMMARY_COLUMNS = [
    "row_number",
    "song_title",
    "song_artist",
    "song_url",
    "video_id",
    "extracted_title",
    "duration_seconds",
    "duration_minutes",
    "sample_rate",
    "channels",
    "codec",
    "file_size_bytes",
    "audio_path",
    "metadata_path",
    "status",
    "attempts",
    "error",
]


@dataclass
class DownloadConfig:
    """Configuration for :class:`YouTubeDownloader`."""

    output_dir: Path
    sample_rate: int = 44100
    channels: int = 2
    codec: str = "pcm_s16le"
    max_duration_seconds: float = 30 * 60.0
    max_track_attempts: int = 3
    metadata_retries: int = 3
    socket_timeout: int = 30
    delete_source_after_success: bool = True
    url_col: str = "url"
    title_col: str = "title"
    artist_col: str = "artist"
    yt_domains: frozenset[str] = field(default=YOUTUBE_DOMAINS)


def validate_youtube_url(
    url: str | None,
    *,
    allowed_domains: frozenset[str] = YOUTUBE_DOMAINS,
) -> tuple[bool, str]:
    """Validate URL syntax and check that it belongs to an accepted YouTube domain."""
    if not url or not str(url).strip():
        return False, "Empty URL"

    try:
        parsed = urlparse(str(url).strip())
        if parsed.scheme not in ("http", "https"):
            return False, "Invalid URL scheme"

        hostname = (parsed.hostname or "").lower()
        if hostname not in allowed_domains:
            return False, f"Not an accepted YouTube domain: {hostname}"

        if hostname.endswith("youtu.be") and not parsed.path.strip("/"):
            return False, "Missing video ID"
        if hostname.endswith(("youtube.com", "youtube-nocookie.com")) and (
            parsed.path != "/watch"
            and not re.match(r"^/(shorts|embed|live)/[^/]+", parsed.path)
        ):
            return False, "Unsupported YouTube URL format"

        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _safe_video_id(video_id: str | None) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(video_id or "unknown"))


def _make_filename(row_number: int, video_id: str | None) -> str:
    return f"{row_number:06d}_{_safe_video_id(video_id)}"


class YouTubeDownloader:
    """Resumable YouTube audio + metadata downloader with FFmpeg WAV standardization."""

    def __init__(self, config: DownloadConfig) -> None:
        self.config = config
        self.audio_dir = config.output_dir / "audio"
        self.metadata_dir = config.output_dir / "metadata"
        self.temp_dir = config.output_dir / "temp"
        self.log_dir = config.output_dir / "logs"

        for d in (self.audio_dir, self.metadata_dir, self.temp_dir, self.log_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.status_file = config.output_dir / "status.json"
        self.summary_file = config.output_dir / "download_summary.csv"
        self.logger = setup_logger("music_extractors.youtube_downloader", self.log_dir / "download.log")

    @staticmethod
    def _require_yt_dlp():
        try:
            import yt_dlp

            return yt_dlp
        except ImportError as exc:
            raise ImportError(
                "yt-dlp is required for YouTube downloading. "
                "Install with: pip install 'music-feature-extractors[youtube]'"
            ) from exc

    def _load_status(self) -> dict[str, Any]:
        data = load_json(self.status_file, default={"records": {}})
        if not isinstance(data, dict) or "records" not in data:
            return {"records": {}}
        return data

    def _save_status(self, status: dict[str, Any]) -> None:
        atomic_write_json(self.status_file, status)
        self._update_summary(status)

    def _update_summary(self, status: dict[str, Any]) -> None:
        records = status.get("records", {})
        tmp_csv = self.summary_file.with_suffix(".csv.tmp")
        with tmp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            for key in sorted(records.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
                rec = records[key]
                writer.writerow({col: rec.get(col, "") for col in SUMMARY_COLUMNS})
        tmp_csv.replace(self.summary_file)

    def extract_metadata(self, url: str) -> dict[str, Any]:
        """Extract full ``yt-dlp`` metadata for ``url`` without downloading media."""
        yt_dlp = self._require_yt_dlp()
        options = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": self.config.socket_timeout,
            "retries": 3,
            "extractor_retries": 3,
        }
        last_err: Exception | None = None
        for attempt in range(1, self.config.metadata_retries + 1):
            try:
                with yt_dlp.YoutubeDL(options) as ydl:
                    info = ydl.extract_info(url, download=False)
                    if not info:
                        raise RuntimeError("No metadata returned")
                    return ydl.sanitize_info(info)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                self.logger.warning(
                    "Metadata attempt %d/%d failed for %s: %s",
                    attempt,
                    self.config.metadata_retries,
                    url,
                    exc,
                )
                time.sleep(2 * attempt)
        raise RuntimeError(f"Metadata extraction failed: {last_err}")

    def _download_source_audio(self, url: str, filename_stem: str) -> Path:
        yt_dlp = self._require_yt_dlp()
        outtmpl = str(self.temp_dir / f"{filename_stem}.%(ext)s")
        options = {
            "format": "bestaudio/best",
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": self.config.socket_timeout,
            "retries": 3,
            "fragment_retries": 3,
        }
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
            ext = (info or {}).get("ext") or "webm"
            candidate = self.temp_dir / f"{filename_stem}.{ext}"
            if candidate.exists():
                return candidate
        matches = list(self.temp_dir.glob(f"{filename_stem}.*"))
        if not matches:
            raise FileNotFoundError(f"Downloaded source audio not found for {filename_stem}")
        return matches[0]

    def process_track(
        self,
        *,
        row_number: int,
        song_title: str,
        song_artist: str,
        song_url: str,
        status: dict[str, Any],
        force: bool = False,
    ) -> dict[str, Any]:
        """Download, convert to WAV, validate, and persist metadata for a single track."""
        key = str(row_number)
        existing = status.get("records", {}).get(key)
        if not force and existing and existing.get("status") == "downloaded":
            audio_p = Path(existing.get("audio_path", ""))
            if audio_p.exists() and audio_p.stat().st_size > 0:
                return existing

        valid, reason = validate_youtube_url(song_url, allowed_domains=self.config.yt_domains)
        vid = extract_youtube_video_id(song_url)
        stem = _make_filename(row_number, vid)
        wav_path = self.audio_dir / f"{stem}.wav"
        meta_path = self.metadata_dir / f"{stem}.json"

        record: dict[str, Any] = {
            "row_number": row_number,
            "song_title": song_title,
            "song_artist": song_artist,
            "song_url": song_url,
            "video_id": vid,
            "extracted_title": "",
            "duration_seconds": "",
            "duration_minutes": "",
            "sample_rate": "",
            "channels": "",
            "codec": "",
            "file_size_bytes": "",
            "audio_path": str(wav_path),
            "metadata_path": str(meta_path),
            "status": "failed",
            "attempts": 0,
            "error": "",
        }

        if not valid:
            record["error"] = f"Invalid URL: {reason}"
            status["records"][key] = record
            self._save_status(status)
            return record

        for attempt in range(1, self.config.max_track_attempts + 1):
            record["attempts"] = attempt
            source_path: Path | None = None
            try:
                ym = self.extract_metadata(song_url)
                vid = ym.get("id") or vid
                stem = _make_filename(row_number, vid)
                wav_path = self.audio_dir / f"{stem}.wav"
                meta_path = self.metadata_dir / f"{stem}.json"
                record["video_id"] = vid
                record["extracted_title"] = ym.get("title") or ""
                record["audio_path"] = str(wav_path)
                record["metadata_path"] = str(meta_path)

                dur = ym.get("duration")
                if dur is not None and float(dur) > self.config.max_duration_seconds:
                    record["duration_seconds"] = round(float(dur), 2)
                    record["duration_minutes"] = round(float(dur) / 60.0, 2)
                    record["status"] = "skipped_too_long"
                    record["error"] = f"Duration {dur}s exceeds limit {self.config.max_duration_seconds}s"
                    atomic_write_json(
                        meta_path,
                        {
                            "nomination": {
                                "row_number": row_number,
                                "song_title": song_title,
                                "song_artist": song_artist,
                                "song_url": song_url,
                            },
                            "youtube_metadata": ym,
                            "extraction": {"timestamp_utc": datetime.now(timezone.utc).isoformat()},
                        },
                    )
                    status["records"][key] = record
                    self._save_status(status)
                    return record

                source_path = self._download_source_audio(song_url, stem)
                convert_to_wav(
                    source_path,
                    wav_path,
                    sample_rate=self.config.sample_rate,
                    channels=self.config.channels,
                    codec=self.config.codec,
                )
                info = inspect_audio(wav_path)

                if self.config.delete_source_after_success and source_path.exists():
                    source_path.unlink()

                atomic_write_json(
                    meta_path,
                    {
                        "nomination": {
                            "row_number": row_number,
                            "song_title": song_title,
                            "song_artist": song_artist,
                            "song_url": song_url,
                        },
                        "youtube_metadata": ym,
                        "extraction": {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "sample_rate": info.sample_rate,
                            "channels": info.channels,
                            "codec": info.codec,
                            "duration_seconds": info.duration_seconds,
                        },
                    },
                )

                record.update(
                    {
                        "duration_seconds": round(info.duration_seconds, 2) if info.duration_seconds else "",
                        "duration_minutes": round(info.duration_seconds / 60.0, 2) if info.duration_seconds else "",
                        "sample_rate": info.sample_rate or "",
                        "channels": info.channels or "",
                        "codec": info.codec or "",
                        "file_size_bytes": info.file_size_bytes,
                        "status": "downloaded",
                        "error": "",
                    }
                )
                status["records"][key] = record
                self._save_status(status)
                return record
            except Exception as exc:  # noqa: BLE001
                record["error"] = str(exc)
                if source_path and source_path.exists():
                    source_path.unlink(missing_ok=True)
                self.logger.warning(
                    "Track %d (%s) attempt %d/%d failed: %s",
                    row_number,
                    vid,
                    attempt,
                    self.config.max_track_attempts,
                    exc,
                )
                time.sleep(2 * attempt)

        status["records"][key] = record
        self._save_status(status)
        return record

    def run(
        self,
        input_csv: Path,
        *,
        limit: int | None = None,
        force: bool = False,
    ) -> pd.DataFrame:
        """Download all tracks listed in ``input_csv`` with resumable progress tracking."""
        check_ffmpeg_available()
        df = pd.read_csv(input_csv)
        if limit is not None:
            df = df.head(limit)

        status = self._load_status()
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Downloading tracks", unit="track"):
            row_num = int(row.get("row_number", idx + 1))
            self.process_track(
                row_number=row_num,
                song_title=str(row.get(self.config.title_col, "") or ""),
                song_artist=str(row.get(self.config.artist_col, "") or ""),
                song_url=str(row.get(self.config.url_col, "") or ""),
                status=status,
                force=force,
            )

        return pd.read_csv(self.summary_file)
