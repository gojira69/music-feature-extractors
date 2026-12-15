"""Lyrics retrieval and zero-shot NLI theme/emotion scoring pipelines."""

from music_extractors.lyrics.syncedlyrics_extractor import (
    DEFAULT_PROVIDERS,
    SyncedLyricsExtractor,
    build_candidate_queries,
    clean_query_text,
    strip_lrc_timestamps,
)
from music_extractors.lyrics.zeroshot_nli import (
    DEFAULT_EMOTION_TEMPLATE,
    DEFAULT_NLI_MODEL,
    DEFAULT_THEME_TEMPLATE,
    EMOTION_BANK,
    THEME_BANK,
    NLIConfig,
    ZeroShotLyricsScorer,
    chunk_lyrics_words,
    load_label_bank,
)

__all__ = [
    "DEFAULT_EMOTION_TEMPLATE",
    "DEFAULT_NLI_MODEL",
    "DEFAULT_PROVIDERS",
    "DEFAULT_THEME_TEMPLATE",
    "EMOTION_BANK",
    "THEME_BANK",
    "NLIConfig",
    "SyncedLyricsExtractor",
    "ZeroShotLyricsScorer",
    "build_candidate_queries",
    "chunk_lyrics_words",
    "clean_query_text",
    "load_label_bank",
    "strip_lrc_timestamps",
]
