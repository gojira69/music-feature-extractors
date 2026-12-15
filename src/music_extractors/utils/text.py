"""Text normalization, YouTube title/artist parsing, and track clustering utilities."""

from __future__ import annotations

import ast
import html
import json
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

TITLE_FIRST_PATTERNS: list[tuple[str, str, str]] = [
    (r"^Creep\s*-\s*Radiohead$", "Radiohead", "Creep"),
    (r"^For Good\s*-\s*Cynthia Erivo,\s*Ariana Grande$", "Cynthia Erivo, Ariana Grande", "For Good"),
    (r"^Gangsta's Paradise\s*-\s*Coolio feat\. L\.V\.$", "Coolio feat. L.V.", "Gangsta's Paradise"),
    (r"^Give It Up\s*•\s*TopPop\s*-\s*KC & The Sunshine Band$", "KC & The Sunshine Band", "Give It Up"),
    (r'^OFFICIAL Somewhere over the Rainbow\s*-\s*Israel "IZ" Kamakawiwoʻole$', 'Israel "IZ" Kamakawiwoʻole', "Somewhere over the Rainbow"),
    (r"^Oops Upside Your Head\s*-\s*The Gap Band \(1979\)$", "The Gap Band", "Oops Upside Your Head"),
    (r"^Outro\s*-\s*M83 \(Extended Version\)$", "M83", "Outro (Extended Version)"),
    (r"^You will be found \(Lyrics\s*-\s*Dear Evan Hansen\)$", "Dear Evan Hansen", "You will be found"),
    (r"^505\s*-\s*Arctic Monkeys$", "Arctic Monkeys", "505"),
    (r"^Comptine d'un Autre Été\s*-\s*Yann Tiersen\s*-\s*TheChiefEmperor$", "Yann Tiersen", "Comptine d'un Autre Été"),
    (r"^She's The One\s*-\s*Robbie Williams", "Robbie Williams", "She's The One"),
]

SPECIAL_TITLE_OVERRIDES: list[tuple[str, str, str]] = [
    (r"^Rocky III\s*•\s*Eye of the Tiger\s*•\s*Survivor$", "Survivor", "Eye of the Tiger"),
    (r"^'Losing My Mind' performed by Imelda Staunton\s*\|\s*National Theatre Live\s*\|\s*Follies$", "Imelda Staunton", "Losing My Mind (Follies)"),
    (r"^Follies\s*\|\s*'Losing My Mind' performed by Imelda Staunton\s*\|\s*National Theatre Live$", "Imelda Staunton", "Losing My Mind (Follies)"),
    (r"^DAN DA DAN Opening\s*\|\s*Otonoke by Creepy Nuts$", "Creepy Nuts", "Otonoke (DAN DA DAN Opening)"),
    (r"^Night of the Proms 2006:\s*OMD\s*-\s*Sailing on the seven seas$", "OMD", "Sailing on the seven seas"),
    (r"^'AAJA NACHLE'\s+Bally Sagoo\s*\|", "Bally Sagoo", "Aaja Nachle"),
    (r"^Beyonce And Jay Z 'Forever Young'$", "Beyoncé & Jay-Z", "Forever Young"),
    (r'^Orgy "Blue Monday"$', "Orgy", "Blue Monday"),
    (r'^R2bees "Slow Down" ft Wizkid$', "R2bees", "Slow Down ft. Wizkid"),
    (r"^4K\s*-\s*Enjoy the Silence\s*-\s*Depeche Mode", "Depeche Mode", "Enjoy the Silence"),
    (r"^Jesse Gallagher\s*~\s*Lord Of The Dawn$", "Jesse Gallagher", "Lord Of The Dawn"),
    (r"^Sand Drawing I Judah Earl", "Judah Earl", "Sand Drawing"),
    (r"^Deadpool & Wolverine Theme\s*\|\s*Like a Prayer", "Madonna / Deadpool & Wolverine Theme", "Like a Prayer (Complete Version)"),
    (r"^Colours of the Wind\s*-\s*Pocahontas\s*\|\s*EPIC CINEMATIC VERSION$", "L'Orchestra Cinématique", "Colours of the Wind (Pocahontas - Epic Cinematic Version)"),
    (r"^Sing 2 \(2021\)\s*-\s*I Still Haven't Found What I'm Looking For", "Sing 2 Cast (Movieclips)", "I Still Haven't Found What I'm Looking For"),
    (r"^Ramayana:\s*Shree Hanuman Chalisa", "AR Rahman / Namit M & Nitesh T", "Shree Hanuman Chalisa (Ramayana)"),
    (r'^We Can Fly .* The Cowsills "Live"', "The Cowsills", "We Can Fly (Live 1968)"),
    (r"^The Crown Main Title\s*\|\s*The Crown:", "Hans Zimmer", "The Crown Main Title (The Crown: Season One)"),
    (r'^WWE:\s*"I Walk Alone"\s*►\s*Batista 4th Theme Song$', "WWE", "I Walk Alone (Batista 4th Theme Song)"),
]

TITLE_SUFFIX_RE = re.compile(
    r"\s*[\(\[](?:"
    r"official\s*(?:music\s*)?(?:video|audio|hd|4k|lyric(?:s)?|visualizer|remix)|"
    r"lyrics?|audio|hd|4k|4k\s*upgrade|clean|explicit\s*version|"
    r"remaster(?:ed)?(?:\s*\d*)?|full\s*hd|upscale\s*4k|hq"
    r")(?:[^\)\]]*)?[\)\]]"
    r"|\s*\|\s*official\s*(?:music\s*)?(?:video|audio|lyric(?:s)?).*$",
    flags=re.IGNORECASE,
)


def extract_youtube_video_id(url: str | None) -> str:
    """Extract the 11-character YouTube video ID from standard, short, or embed URLs."""
    if not isinstance(url, str) or not url.strip():
        return ""
    raw = url.strip()
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or raw
    v_param = parse_qs(parsed.query).get("v")
    if v_param and v_param[0]:
        return v_param[0]
    for prefix in ("/embed/", "/shorts/", "/v/"):
        if parsed.path.startswith(prefix):
            parts = parsed.path[len(prefix) :].split("/")
            if parts and parts[0]:
                return parts[0]
    return raw


def normalize_text(text: Any) -> str:
    """Lowercase, unescape HTML, strip parentheticals/boilerplate tags, and collapse whitespace."""
    s = html.unescape(str(text or "")).lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", " ", s)
    s = re.sub(
        r"\b(ft\.?|feat\.?|remaster(?:ed)?|official|video|audio|lyrics?|live|original|version|hd|4k)\b",
        " ",
        s,
    )
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def clean_channel_name(channel: str) -> str:
    """Strip common YouTube ``- Topic``, ``VEVO``, and ``Official`` suffixes."""
    c = re.sub(r"\s*-\s*Topic$", "", channel, flags=re.IGNORECASE).strip()
    c = re.sub(r"(VEVO|Official)$", "", c, flags=re.IGNORECASE).strip()
    return c if c else channel.strip()


def clean_display_title(title: str) -> str:
    """Remove boilerplate YouTube video/audio/lyric tags while preserving subtitles."""
    cleaned = TITLE_SUFFIX_RE.sub("", title).strip()
    cleaned = re.sub(r"\s*[\(\[]\s*[\)\]]", "", cleaned).strip()
    cleaned = re.sub(r"\s+-\s+Official\s+Music\s+Video$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned if cleaned else title.strip()


def parse_artist_and_title(raw_title: Any, raw_channel: Any) -> tuple[str, str]:
    """Extract performing artist and clean track title from a YouTube title and channel."""
    t = html.unescape(str(raw_title)).strip() if pd.notna(raw_title) else ""
    ch = html.unescape(str(raw_channel)).strip() if pd.notna(raw_channel) else ""

    if "custom youtube link" in t.lower():
        return "Custom YouTube Link", "Custom YouTube Link"

    if re.search(r"\s-\sTopic$", ch, flags=re.IGNORECASE):
        artist = re.sub(r"\s*-\s*Topic$", "", ch, flags=re.IGNORECASE).strip()
        return artist, clean_display_title(t)

    for pattern, artist, title in SPECIAL_TITLE_OVERRIDES:
        if re.search(pattern, t, flags=re.IGNORECASE):
            return artist, title

    for pattern, artist, title in TITLE_FIRST_PATTERNS:
        if re.search(pattern, t, flags=re.IGNORECASE):
            return artist, title

    if ":" in t and "|" in t:
        left, rest = t.split(":", 1)
        if not any(w in left.lower() for w in ("ramayana", "night of the proms")):
            return left.strip(), rest.strip()

    sep_match = re.search(
        r"\s+[-–—]\s+|\s*\|\s*|:\s+|-\s+(?=[A-Z0-9'\"])|\s+-(?=[A-Z0-9'\"])",
        t,
    )
    if sep_match:
        left = t[: sep_match.start()].strip()
        right = t[sep_match.end() :].strip()

        ch_clean = re.sub(r"[^\w\s]", "", clean_channel_name(ch)).lower()
        right_clean = re.sub(r"[^\w\s]", "", right).lower()

        if ch_clean and len(ch_clean) >= 3 and (
            fuzz.token_sort_ratio(right_clean, ch_clean) >= 85 or right_clean == ch_clean
        ):
            artist, title = right, left
        else:
            artist, title = left, right
    else:
        artist = clean_channel_name(ch)
        title = t

    artist = re.sub(r"^\d+\.\s+", "", artist).strip()
    return artist, clean_display_title(title)


def _normalize_for_clustering(artist: str, title: str, song_id: str) -> tuple[str, str, str]:
    if artist == "Custom YouTube Link":
        return "custom_youtube", "custom_youtube", f"custom_yt_{song_id}"

    t_norm = title.lower()
    t_norm = re.sub(r"\((?:19|20)\d\d.*?\)|\[(?:19|20)\d\d.*?\]", "", t_norm)
    t_norm = re.sub(r"\b(?:ft\.?|feat\.?)\s+.*$", "", t_norm, flags=re.IGNORECASE)
    t_norm = re.sub(r"\s+(?:19|20)\d\d$", "", t_norm.strip())
    t_norm = re.sub(r"[^\w\s]", "", t_norm).strip()
    t_norm = " ".join(t_norm.split())

    a_norm = artist.lower()
    a_norm = re.sub(r"[^\w\s]", "", a_norm).strip()
    a_norm = " ".join(a_norm.split())

    return a_norm, t_norm, f"{a_norm} ___ {t_norm}"


def cluster_tracks(
    df: pd.DataFrame,
    *,
    title_col: str = "song_title",
    artist_col: str = "song_artist",
    id_col: str = "song_id",
) -> pd.DataFrame:
    """Cluster fuzzy-matching uploads of the same song into a single ``cluster_id``."""
    out = df.copy()
    parsed = [parse_artist_and_title(t, a) for t, a in zip(out[title_col], out[artist_col])]
    out["parsed_artist"] = [p[0] for p in parsed]
    out["parsed_title"] = [p[1] for p in parsed]

    normed = [
        _normalize_for_clustering(a, t, str(sid))
        for a, t, sid in zip(out["parsed_artist"], out["parsed_title"], out[id_col])
    ]
    out["a_norm"] = [n[0] for n in normed]
    out["t_norm"] = [n[1] for n in normed]
    out["canonical_track_id"] = [n[2] for n in normed]

    mask_custom = out["a_norm"] == "custom_youtube"
    named_tracks = (
        out[~mask_custom][["a_norm", "t_norm", "canonical_track_id"]]
        .drop_duplicates(subset=["canonical_track_id"])
        .to_dict("records")
    )

    parent = {t["canonical_track_id"]: t["canonical_track_id"] for t in named_tracks}

    def find(i: str) -> str:
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i: str, j: str) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(len(named_tracks)):
        t1 = named_tracks[i]
        for j in range(i + 1, len(named_tracks)):
            t2 = named_tracks[j]
            art_sim = fuzz.token_sort_ratio(t1["a_norm"], t2["a_norm"])
            tit_sim = fuzz.token_sort_ratio(t1["t_norm"], t2["t_norm"])
            if (
                (art_sim >= 85 and tit_sim >= 88)
                or (tit_sim >= 95 and art_sim >= 70)
                or (fuzz.ratio(t1["t_norm"], t2["t_norm"]) >= 92 and art_sim >= 75)
            ):
                union(t1["canonical_track_id"], t2["canonical_track_id"])

    canonical_map = {t["canonical_track_id"]: find(t["canonical_track_id"]) for t in named_tracks}
    out["cluster_id"] = out["canonical_track_id"].map(lambda x: canonical_map.get(x, x))

    reps: dict[str, tuple[str, str]] = {}
    for cid, grp in out.groupby("cluster_id"):
        best_artist = grp["parsed_artist"].value_counts().index[0]
        best_title = grp["parsed_title"].value_counts().index[0]
        reps[str(cid)] = (best_artist, best_title)

    out["canonical_artist"] = out["cluster_id"].map(lambda x: reps[str(x)][0])
    out["canonical_title"] = out["cluster_id"].map(lambda x: reps[str(x)][1])
    return out


def parse_spotify_genres(val: Any) -> list[str]:
    """Parse Spotify genre lists from JSON strings, Python literals, or delimited strings."""
    if val is None:
        return []
    if isinstance(val, (list, tuple, set)):
        return [str(g).strip().lower() for g in val if str(g).strip()]
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return []
    if isinstance(val, str):
        val_clean = val.strip()
        if not val_clean or val_clean == "[]":
            return []
        try:
            parsed = json.loads(val_clean)
            if isinstance(parsed, list):
                return [str(g).strip().lower() for g in parsed if str(g).strip()]
        except (json.JSONDecodeError, ValueError):
            pass
        try:
            parsed = ast.literal_eval(val_clean)
            if isinstance(parsed, list):
                return [str(g).strip().lower() for g in parsed if str(g).strip()]
        except (ValueError, SyntaxError):
            pass
        items = [g.strip().lower() for g in val_clean.replace(";", ",").split(",")]
        return [g for g in items if g]
    return []
