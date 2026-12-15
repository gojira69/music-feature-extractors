"""Batch lyrics extraction using ``syncedlyrics`` with candidate query fallbacks and LRC cleaning."""

from __future__ import annotations

import html
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from music_extractors.utils.io import setup_logger
from music_extractors.utils.text import extract_youtube_video_id

DEFAULT_PROVIDERS: tuple[str, ...] = ("Lrclib", "Musixmatch", "Genius")

NOISE_PATTERNS: tuple[str, ...] = (
    r"\(\s*official\s*(music\s*)?(lyric\s*)?video\s*\)",
    r"\[\s*official\s*(music\s*)?(lyric\s*)?video\s*\]",
    r"\(\s*official\s*audio\s*\)",
    r"\[\s*official\s*audio\s*\]",
    r"\(\s*lyrics?\s*\)",
    r"\[\s*lyrics?\s*\]",
    r"\(\s*(hd|4k|hq|audio|explicit|visualizer)\s*\)",
    r"\[\s*(hd|4k|hq|audio|explicit|visualizer)\s*\]",
    r"\bofficial\s*(music\s*)?(lyric\s*)?video\b",
    r"\bofficial\s*audio\b",
    r"\b(with\s+)?lyrics?!?\b",
    r"\b\d*k\s*remastered(\s*\d{4})?\b",
    r"\bremastered(\s*\d{4})?\b",
    r"\b(1080p|720p|4k|hd|hq|audio|visualizer|full|original\s+video)\b",
    r"\s*-\s*topic$",
    r"vevo$",
)

LRC_TIMESTAMP_RE = re.compile(r"[\[<]\s*\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?\s*[\]>]")
LRC_META_RE = re.compile(
    r"^\s*\[(?:ar|ti|al|au|by|length|offset|re|ve):[^\]]*\]\s*$", re.IGNORECASE
)


def clean_query_text(text: Any, *, strip_parens: bool = False) -> str:
    """Clean YouTube title/artist noise for lyrics search queries."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    if strip_parens:
        cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
        cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    for pat in NOISE_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*\|.*$", "", cleaned)
    cleaned = re.sub(r"[^\w\s'&.,!?-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—|")
    return cleaned.strip()


def build_candidate_queries(title: str, artist: str) -> list[str]:
    """Generate ordered deduplicated search queries for a ``(title, artist)`` pair."""
    raw_title = html.unescape((title or "").strip())
    raw_artist = html.unescape((artist or "").strip())
    c_title = clean_query_text(raw_title, strip_parens=False)
    orig_title = clean_query_text(raw_title, strip_parens=True)
    c_artist = clean_query_text(raw_artist, strip_parens=True)

    is_noisy_artist = (
        not c_artist
        or c_artist.startswith("@")
        or any(
            k in c_artist.lower()
            for k in (
                "7clouds",
                "lyrics",
                "views",
                "fan-made",
                "topic",
                "records",
                "soundtrack",
                "piano",
            )
        )
    )

    candidates: list[str] = []
    if c_title and not is_noisy_artist:
        candidates.append(f"{c_title} {c_artist}")
    if orig_title and not is_noisy_artist:
        candidates.append(f"{orig_title} {c_artist}")
    if orig_title:
        parts = [p.strip() for p in re.split(r"\s+[-–—]{1,2}\s+", orig_title) if p.strip()]
        if len(parts) >= 2:
            candidates.append(f"{parts[0]} {parts[1]}")
            candidates.append(f"{parts[1]} {parts[0]}")
        candidates.append(orig_title.replace("-", " "))
        candidates.append(orig_title)
    if c_title:
        candidates.append(c_title)

    seen: set[str] = set()
    unique_queries: list[str] = []
    for q in candidates:
        q_norm = re.sub(r"\s+", " ", q).strip()
        if q_norm and q_norm.lower() not in seen:
            seen.add(q_norm.lower())
            unique_queries.append(q_norm)
    return unique_queries


def strip_lrc_timestamps(text: str | None) -> str:
    """Strip LRC timestamps and metadata tags, returning clean plain-text lyrics."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if LRC_META_RE.match(line):
            continue
        cleaned_lines.append(LRC_TIMESTAMP_RE.sub("", line).strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


class SyncedLyricsExtractor:
    """Resumable batch lyrics extractor backed by ``syncedlyrics``."""

    def __init__(
        self,
        out_dir: Path,
        *,
        providers: Sequence[str] = DEFAULT_PROVIDERS,
        sleep_sec: float = 0.4,
    ) -> None:
        self.out_dir = out_dir
        self.lrc_dir = out_dir / "lrc"
        self.lrc_dir.mkdir(parents=True, exist_ok=True)
        self.providers = list(providers)
        self.sleep_sec = sleep_sec
        self.manifest_path = out_dir / "lyrics_manifest.csv"
        self.failed_path = out_dir / "lyrics_failed.csv"
        self.logger = setup_logger(
            "music_extractors.syncedlyrics", out_dir / "extract_lyrics.log", console=False
        )

    @staticmethod
    def _require_syncedlyrics():
        try:
            import syncedlyrics

            return syncedlyrics
        except ImportError as exc:
            raise ImportError(
                "syncedlyrics is required for lyrics extraction. "
                "Install with: pip install 'music-feature-extractors[lyrics]'"
            ) from exc

    def fetch_one(self, title: str, artist: str) -> tuple[str, str | None, str, str]:
        """Fetch plain-text lyrics for a single track using fallback queries."""
        syncedlyrics = self._require_syncedlyrics()
        queries = build_candidate_queries(title, artist)
        if not queries:
            return "error", None, "", "Empty song_title and song_artist"

        last_error = ""
        last_query = queries[0]
        for q in queries:
            last_query = q
            try:
                lrc = syncedlyrics.search(q, plain_only=True, providers=self.providers)
                plain = strip_lrc_timestamps(lrc)
                if plain:
                    return "ok", plain, q, ""
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
            if self.sleep_sec > 0:
                time.sleep(self.sleep_sec)

        if last_error:
            return "error", None, last_query, last_error
        return "not_found", None, last_query, "No lyrics returned across candidate queries"

    def run(
        self,
        input_csv: Path,
        *,
        title_col: str = "title",
        artist_col: str = "artist",
        url_col: str = "url",
        id_col: str | None = None,
        limit: int | None = None,
        resume: bool = True,
    ) -> pd.DataFrame:
        """Extract lyrics for all unique tracks in ``input_csv`` and write manifests."""
        df = pd.read_csv(input_csv, dtype=str).fillna("")
        if id_col and id_col in df.columns:
            df["song_id"] = df[id_col].astype(str)
        elif url_col in df.columns:
            df["song_id"] = df[url_col].apply(extract_youtube_video_id)
        else:
            raise ValueError(f"Expected either {id_col!r} or {url_col!r} column in {input_csv}")

        df["song_title"] = df[title_col].apply(html.unescape)
        df["song_artist"] = df[artist_col].apply(html.unescape)
        tracks = (
            df[["song_id", "song_title", "song_artist"]]
            .loc[lambda d: d["song_id"] != ""]
            .drop_duplicates(subset=["song_id"], keep="first")
            .reset_index(drop=True)
        )
        if limit is not None:
            tracks = tracks.head(limit)

        existing: dict[str, dict[str, Any]] = {}
        if resume and self.manifest_path.exists():
            prev = pd.read_csv(self.manifest_path, dtype=str).fillna("")
            for _, r in prev.iterrows():
                if r.get("status") == "ok":
                    existing[r["song_id"]] = r.to_dict()

        rows: list[dict[str, Any]] = list(existing.values())
        todo = tracks[~tracks["song_id"].isin(existing.keys())]

        for _, row in tqdm(todo.iterrows(), total=len(todo), desc="Extracting lyrics", unit="track"):
            sid = row["song_id"]
            lrc_path = self.lrc_dir / f"{sid}.lrc"
            status, plain, query_used, err = self.fetch_one(row["song_title"], row["song_artist"])
            if status == "ok" and plain:
                lrc_path.write_text(plain, encoding="utf-8")
                self.logger.info("OK %s | query=%r", sid, query_used)
            else:
                self.logger.warning("%s %s | query=%r | %s", status.upper(), sid, query_used, err)

            rows.append(
                {
                    "song_id": sid,
                    "song_title": row["song_title"],
                    "song_artist": row["song_artist"],
                    "status": status,
                    "query_used": query_used,
                    "lrc_path": str(lrc_path) if status == "ok" else "",
                    "error": err,
                }
            )

        manifest_df = pd.DataFrame(rows)
        manifest_df.to_csv(self.manifest_path, index=False)
        failed_df = manifest_df[manifest_df["status"] != "ok"]
        failed_df.to_csv(self.failed_path, index=False)
        return manifest_df
