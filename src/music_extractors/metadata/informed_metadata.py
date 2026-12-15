"""Clean per-track metadata builder and YouTube description lyrics extractor."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from music_extractors.utils.io import atomic_write_json
from music_extractors.utils.text import parse_artist_and_title

LYRICS_START_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"\(?lyrics\)?[\s:\-–—]*$|"
    r"\[(?:intro|verse(?:\s*\d+)?|chorus|pre-chorus|hook|bridge|outro)(?:[^\]]*)\]"
    r")",
    flags=re.IGNORECASE | re.MULTILINE,
)

LYRICS_END_LINE_RE = re.compile(
    r"^\s*(?:"
    r"#[A-Za-z0-9_]+|"
    r"/{4,}|"
    r"_{4,}|"
    r"-{4,}|"
    r"tags\s*:|"
    r"credits\s*:|"
    r"(?:written|produced|mixed|mastered|directed|edited|filmed|performed)\s+by\b|"
    r"(?:director|producer|cinematographer|editor|ep|pm|dp|vfx|colorist|stylist)\s*[-:]|"
    r"(?:visit|follow|subscribe|listen|watch\s+more|stream|download|contact|connect)\b|"
    r"provided\s+to\s+youtube\s+by|"
    r"music\s+video\s+by|"
    r"auto-generated\s+by\s+youtube|"
    r"©|℗|ccli\s*:|"
    r"https?://|www\."
    r")",
    flags=re.IGNORECASE,
)


def extract_lyrics_from_description(description: str | None) -> str | None:
    """Extract a song lyrics block from a YouTube video description when clearly present."""
    if not description:
        return None

    text = description.replace("\r\n", "\n").replace("\r", "\n")
    match = LYRICS_START_RE.search(text)
    if not match:
        return None

    matched_str = match.group(0)
    if re.search(r"lyrics", matched_str, flags=re.IGNORECASE):
        candidate = text[match.end() :]
    else:
        candidate = text[match.start() :]

    lines = candidate.split("\n")
    kept: list[str] = []
    non_empty_count = 0

    for line in lines:
        stripped = line.strip()
        if LYRICS_END_LINE_RE.match(stripped):
            if non_empty_count >= 4:
                break
            if re.match(
                r"^\s*(?:https?://|www\.|tags\s*:|credits\s*:|#[A-Za-z0-9_]+)",
                stripped,
                re.IGNORECASE,
            ):
                break
            continue

        kept.append(line.rstrip())
        if stripped:
            non_empty_count += 1

    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()

    if non_empty_count < 4:
        return None

    non_empty_lines = [ln.strip() for ln in kept if ln.strip()]
    avg_len = sum(len(ln) for ln in non_empty_lines) / len(non_empty_lines)
    if avg_len > 95 and len(non_empty_lines) < 12:
        return None

    return "\n".join(kept)


def separate_artist_and_title(
    ym: dict[str, Any],
    nomination_meta: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Separate clean artist and song title using YouTube Music tags first, then parser."""
    nom = nomination_meta or {}
    yt_track = ym.get("track")
    yt_artists = ym.get("artists")
    yt_artist = ym.get("artist")

    if yt_track and (yt_artists or yt_artist):
        if isinstance(yt_artists, list) and yt_artists:
            artist_str = ", ".join(str(a).strip() for a in yt_artists if str(a).strip())
        else:
            artist_str = str(yt_artist).strip()
        if artist_str:
            return artist_str, str(yt_track).strip(), "youtube_music_tags"

    raw_title = ym.get("title") or ym.get("fulltitle") or nom.get("song_title") or ""
    raw_channel = ym.get("channel") or ym.get("uploader") or nom.get("song_artist") or ""
    artist, title = parse_artist_and_title(raw_title, raw_channel)
    return artist, title, "title_channel_parser"


def build_informed_metadata(
    status_json_path: Path,
    out_dir: Path,
    summary_csv_path: Path,
) -> pd.DataFrame:
    """Build clean per-track JSON metadata files and a summary CSV from ``status.json``."""
    status = json.loads(status_json_path.read_text(encoding="utf-8"))
    records: dict[str, Any] = status.get("records", {})

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for key in sorted(records.keys(), key=lambda k: int(k) if str(k).isdigit() else 0):
        rec = records[key]
        meta_path_str = rec.get("metadata_path")
        if not meta_path_str:
            continue
        meta_path = Path(meta_path_str)
        if not meta_path.exists():
            continue

        raw_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        nom_meta = raw_doc.get("nomination", {})
        ym = raw_doc.get("youtube_metadata", {})

        vid = ym.get("id") or rec.get("video_id") or ""
        artist, song_title, sep_source = separate_artist_and_title(ym, nom_meta)

        description = ym.get("description") or ""
        lyrics = extract_lyrics_from_description(description)

        raw_subs = ym.get("subtitles") or {}
        subtitle_langs = sorted(k for k in raw_subs.keys() if not k.startswith("live_chat"))
        tags = [str(t).strip() for t in (ym.get("tags") or []) if str(t).strip()]
        categories = [str(c).strip() for c in (ym.get("categories") or []) if str(c).strip()]

        release_year = ym.get("release_year")
        upload_date = ym.get("upload_date")
        if (
            not release_year
            and upload_date
            and len(str(upload_date)) >= 4
            and str(upload_date)[:4].isdigit()
        ):
            upload_year = int(str(upload_date)[:4])
        else:
            upload_year = release_year

        informed = {
            "row_number": int(rec.get("row_number") or key),
            "video_id": vid,
            "webpage_url": ym.get("webpage_url") or rec.get("song_url"),
            "download_status": rec.get("status"),
            "artist": artist,
            "song_title": song_title,
            "artist_title_source": sep_source,
            "youtube_music_metadata": {
                "track": ym.get("track"),
                "artist": ym.get("artist"),
                "artists": ym.get("artists"),
                "album": ym.get("album"),
                "creators": ym.get("creators"),
            },
            "youtube_info": {
                "raw_title": html.unescape(str(ym.get("title") or "")),
                "fulltitle": html.unescape(str(ym.get("fulltitle") or "")),
                "channel": ym.get("channel"),
                "channel_id": ym.get("channel_id"),
                "channel_url": ym.get("channel_url"),
                "channel_follower_count": ym.get("channel_follower_count"),
                "uploader": ym.get("uploader"),
                "uploader_id": ym.get("uploader_id"),
                "uploader_url": ym.get("uploader_url"),
                "duration_seconds": ym.get("duration"),
                "duration_string": ym.get("duration_string"),
                "release_year": ym.get("release_year"),
                "release_date": ym.get("release_date"),
                "upload_date": upload_date,
                "language": ym.get("language"),
                "availability": ym.get("availability"),
                "is_live": ym.get("is_live"),
                "age_limit": ym.get("age_limit"),
            },
            "engagement": {
                "view_count": ym.get("view_count"),
                "like_count": ym.get("like_count"),
                "comment_count": ym.get("comment_count"),
                "average_rating": ym.get("average_rating"),
            },
            "categories": categories,
            "tags": tags,
            "chapters": ym.get("chapters") or [],
            "description": description,
            "lyrics": lyrics,
            "lyrics_source": "youtube_description" if lyrics else None,
            "has_youtube_subtitles": bool(subtitle_langs),
            "subtitle_languages": subtitle_langs,
            "extraction": raw_doc.get("extraction", {}),
        }

        out_path = out_dir / meta_path.name
        atomic_write_json(out_path, informed)

        summary_rows.append(
            {
                "row_number": informed["row_number"],
                "video_id": vid,
                "download_status": informed["download_status"],
                "artist": artist,
                "song_title": song_title,
                "artist_title_source": sep_source,
                "album": ym.get("album") or "",
                "duration_seconds": ym.get("duration"),
                "release_year": ym.get("release_year"),
                "upload_year": upload_year,
                "view_count": ym.get("view_count"),
                "like_count": ym.get("like_count"),
                "comment_count": ym.get("comment_count"),
                "channel": ym.get("channel") or "",
                "channel_follower_count": ym.get("channel_follower_count"),
                "primary_category": categories[0] if categories else "",
                "tag_count": len(tags),
                "has_lyrics": bool(lyrics),
                "has_youtube_subtitles": bool(subtitle_langs),
                "informed_json_path": str(out_path),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(summary_csv_path, index=False, encoding="utf-8")
    return df_summary
