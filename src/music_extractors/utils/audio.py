"""Audio decoding, inspection, and FFmpeg/FFprobe standardization utilities."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AudioStreamInfo:
    """Metadata returned by ``ffprobe`` for an audio file."""

    duration_seconds: float | None
    sample_rate: int | None
    channels: int | None
    codec: str | None
    file_size_bytes: int


def check_ffmpeg_available() -> None:
    """Ensure ``ffmpeg`` and ``ffprobe`` are available on ``PATH``."""
    missing = [cmd for cmd in ("ffmpeg", "ffprobe") if shutil.which(cmd) is None]
    if missing:
        raise RuntimeError(
            f"Missing required system dependencies on PATH: {', '.join(missing)}"
        )


def inspect_audio(audio_path: str | Path) -> AudioStreamInfo:
    """Probe an audio file's duration, sample rate, channels, codec, and size."""
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=sample_rate,channels,codec_name",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout or "{}")

    fmt = info.get("format") or {}
    streams = info.get("streams") or []
    stream = streams[0] if streams else {}

    dur_raw = fmt.get("duration")
    sr_raw = stream.get("sample_rate")
    ch_raw = stream.get("channels")

    return AudioStreamInfo(
        duration_seconds=float(dur_raw) if dur_raw is not None else None,
        sample_rate=int(sr_raw) if sr_raw is not None else None,
        channels=int(ch_raw) if ch_raw is not None else None,
        codec=stream.get("codec_name"),
        file_size_bytes=path.stat().st_size,
    )


def convert_to_wav(
    source_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
    codec: str = "pcm_s16le",
) -> Path:
    """Convert an audio file to standardized WAV using ``ffmpeg``."""
    src = Path(source_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(".tmp.wav")

    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src),
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-c:a",
        codec,
        str(tmp_dst),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    tmp_dst.replace(dst)
    return dst


def load_middle_excerpt_mono(
    audio_path: str | Path,
    *,
    excerpt_seconds: float = 30.0,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, float, float, float, float]:
    """Decode only the middlemost ``excerpt_seconds`` mono excerpt via ``ffprobe`` + ``ffmpeg``.

    Returns:
        Tuple of ``(samples_float32, full_duration_sec, start_sec, end_sec, excerpt_duration_sec)``.
    """
    path_str = str(audio_path)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    full_duration_sec = float(probe.stdout.strip())
    if full_duration_sec <= 0:
        raise ValueError(f"Invalid audio duration ({full_duration_sec}s) for {path_str}")

    if full_duration_sec > excerpt_seconds:
        start_sec = (full_duration_sec / 2.0) - (excerpt_seconds / 2.0)
        target_sec = excerpt_seconds
    else:
        start_sec = 0.0
        target_sec = full_duration_sec

    ff = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.6f}",
            "-t",
            f"{target_sec:.6f}",
            "-i",
            path_str,
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    excerpt = np.frombuffer(ff.stdout, dtype=np.float32).copy()
    if len(excerpt) == 0:
        raise ValueError(f"Empty audio stream decoded from {path_str}")

    excerpt_duration_sec = len(excerpt) / float(sample_rate)
    end_sec = start_sec + excerpt_duration_sec
    return excerpt, full_duration_sec, start_sec, end_sec, excerpt_duration_sec


def load_audio_mono(
    audio_file: str | Path | np.ndarray,
    *,
    sr: int | None = None,
) -> tuple[np.ndarray, int, str]:
    """Load an audio file or ndarray and convert it to mono ``float64``.

    Uses ``soundfile`` first and falls back to ``librosa`` if needed.
    """
    if isinstance(audio_file, (np.ndarray, list)):
        x = np.asarray(audio_file, dtype=np.float64)
        if sr is None:
            raise ValueError("sr (sample rate) must be specified when audio is an array.")
        fs = int(sr)
        label = "<ndarray>"
    else:
        path = Path(audio_file)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        try:
            import soundfile as sf

            x, fs = sf.read(str(path), dtype="float64")
            if sr is not None and fs != sr:
                import librosa

                x, fs = librosa.load(str(path), sr=sr, mono=False)
        except Exception:
            import librosa

            x, fs = librosa.load(str(path), sr=sr, mono=False)
        label = str(path)

    if x.ndim == 2:
        ch_axis = 0 if x.shape[0] < x.shape[1] else 1
        x = np.mean(x, axis=ch_axis)

    return np.asarray(x, dtype=np.float64), int(fs), label
