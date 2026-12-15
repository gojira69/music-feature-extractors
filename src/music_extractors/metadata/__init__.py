"""Metadata extraction, cleaning, and YouTube downloading pipelines."""

from music_extractors.metadata.informed_metadata import (
    build_informed_metadata,
    extract_lyrics_from_description,
    separate_artist_and_title,
)
from music_extractors.metadata.youtube_downloader import (
    DownloadConfig,
    YouTubeDownloader,
    validate_youtube_url,
)

__all__ = [
    "DownloadConfig",
    "YouTubeDownloader",
    "build_informed_metadata",
    "extract_lyrics_from_description",
    "separate_artist_and_title",
    "validate_youtube_url",
]
