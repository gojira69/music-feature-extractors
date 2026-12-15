"""Shared utility helpers for I/O, audio decoding, and text normalization."""

from music_extractors.utils.audio import (
    convert_to_wav,
    inspect_audio,
    load_middle_excerpt_mono,
)
from music_extractors.utils.io import (
    TqdmLoggingHandler,
    atomic_write_json,
    load_json,
    setup_logger,
)
from music_extractors.utils.text import (
    clean_channel_name,
    clean_display_title,
    cluster_tracks,
    extract_youtube_video_id,
    normalize_text,
    parse_artist_and_title,
)

__all__ = [
    "TqdmLoggingHandler",
    "atomic_write_json",
    "clean_channel_name",
    "clean_display_title",
    "cluster_tracks",
    "convert_to_wav",
    "extract_youtube_video_id",
    "inspect_audio",
    "load_json",
    "load_middle_excerpt_mono",
    "normalize_text",
    "parse_artist_and_title",
    "setup_logger",
]
