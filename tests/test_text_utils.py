"""Unit tests for text normalization, YouTube parsing, LRC stripping, and lyrics extraction."""

import json
from pathlib import Path

import pandas as pd

from music_extractors.lyrics.syncedlyrics_extractor import (
    build_candidate_queries,
    strip_lrc_timestamps,
)
from music_extractors.lyrics.zeroshot_nli import (
    NLIConfig,
    chunk_lyrics_words,
    load_label_bank,
)
from music_extractors.metadata.informed_metadata import extract_lyrics_from_description
from music_extractors.utils.text import (
    cluster_tracks,
    extract_youtube_video_id,
    normalize_text,
    parse_artist_and_title,
    parse_spotify_genres,
)


def test_extract_youtube_video_id():
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ?t=10") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/abc123XYZ") == "abc123XYZ"
    assert extract_youtube_video_id("") == ""


def test_parse_artist_and_title():
    assert parse_artist_and_title("Bohemian Rhapsody (Remastered 2011)", "Queen - Topic") == (
        "Queen",
        "Bohemian Rhapsody",
    )
    assert parse_artist_and_title("Linkin Park - Numb [Official Music Video]", "Linkin Park") == (
        "Linkin Park",
        "Numb",
    )
    assert parse_artist_and_title("Creep - Radiohead", "Radiohead") == ("Radiohead", "Creep")


def test_normalize_text_and_spotify_genres():
    assert normalize_text("Song (Official Video) ft. Artist") == "song artist"
    assert parse_spotify_genres('["Indie Rock", "Pop"]') == ["indie rock", "pop"]
    assert parse_spotify_genres("rock; alternative") == ["rock", "alternative"]


def test_cluster_tracks():
    df = pd.DataFrame(
        {
            "song_id": ["id1", "id2", "id3"],
            "song_title": [
                "Queen - Bohemian Rhapsody (Official Video)",
                "Queen - Bohemian Rhapsody [HD]",
                "Radiohead - Creep",
            ],
            "song_artist": ["Queen Official", "QueenVEVO", "Radiohead"],
        }
    )
    clustered = cluster_tracks(df)
    assert clustered.loc[0, "cluster_id"] == clustered.loc[1, "cluster_id"]
    assert clustered.loc[0, "cluster_id"] != clustered.loc[2, "cluster_id"]


def test_strip_lrc_timestamps_and_chunking():
    raw_lrc = "[ti:Test]\n[00:12.34] Hello world\n[00:15.00] Second line\n"
    plain = strip_lrc_timestamps(raw_lrc)
    assert plain == "Hello world\nSecond line"

    chunks, wc = chunk_lyrics_words("[Verse 1]\n" + " ".join(["word"] * 300), chunk_words=200)
    assert wc == 300
    assert len(chunks) == 2


def test_extract_lyrics_from_description():
    desc = (
        "Official audio.\n\nLyrics:\n"
        "Line one of the song\nLine two of the song\n"
        "Line three of the song\nLine four of the song\n"
        "https://example.com/promo"
    )
    extracted = extract_lyrics_from_description(desc)
    assert extracted is not None
    assert "Line one of the song" in extracted
    assert "https://example.com" not in extracted


def test_build_candidate_queries():
    queries = build_candidate_queries("Numb (Official Video)", "Linkin Park - Topic")
    assert any("Numb" in q for q in queries)


def test_load_label_bank_and_nli_config(tmp_path: Path):
    txt_file = tmp_path / "themes.txt"
    txt_file.write_text("# comment\nlove\nhope\nlove\n", encoding="utf-8")
    assert load_label_bank(txt_file) == ["love", "hope"]

    json_file = tmp_path / "emotions.json"
    json_file.write_text(json.dumps(["joy", "sad", "joy"]), encoding="utf-8")
    assert load_label_bank(json_file) == ["joy", "sad"]

    csv_file = tmp_path / "labels.csv"
    pd.DataFrame({"label": ["calm", "intense", "calm"]}).to_csv(csv_file, index=False)
    assert load_label_bank(csv_file) == ["calm", "intense"]

    cfg = NLIConfig(model_name="custom/nli-model", theme_bank=["a", "b"], emotion_bank=["x", "y"])
    assert cfg.model_name == "custom/nli-model"
    assert cfg.theme_bank == ["a", "b"]
    assert cfg.emotion_bank == ["x", "y"]
