# `music-feature-extractors`

Unified, resumable, and modular Python package for extracting **metadata**, **Essentia audio features** (Valence/Arousal, genre, and mood & theme), and **lyrics / zero-shot NLI** features for music research.

Consolidated and refactored from the extraction pipelines in `Music-Functions-Emotions`.

## Features

- **Metadata & Acquisition (`music_extractors.metadata`)**
  - **YouTube Downloader**: Resumable `yt-dlp` + `ffmpeg` pipeline producing standardized 44.1 kHz stereo 16-bit PCM WAVs, `ffprobe` validation, atomic `status.json` checkpointing, and `download_summary.csv`.
  - **Informed Metadata Builder**: Separates clean artist & track title (YouTube Music tags first, then heuristic title/channel parser), extracts lyrics from video descriptions, drops bulky technical fields, and writes clean per-track JSONs + summary CSV.
- **Audio Feature Extraction (`music_extractors.audio`)**
  - **Essentia 3-Stage Extractor**: Ultra-low-memory sequential extraction (`discogs-effnet`, `msd-musicnn`, `audioset-vggish`) for **genre** (`discogs400`, `jamendo_genre`), **mood & theme** (`jamendo_moodtheme`), and **Valence/Arousal** (`deam`, `emomusic`, `muse`) over middlemost 30s mono 16 kHz excerpts with subprocess isolation, per-track `fsync()` checkpointing, and pairwise VA correlation tables.
  - **Configurable & Auto-Downloading Models**: Swap any backbone or head via `StageSpec` / `BackboneSpec` / `HeadSpec`; missing `.pb` and `.json` files are automatically downloaded from `https://essentia.upf.edu/models` (or a custom URL).
- **Lyrics & NLP (`music_extractors.lyrics`)**
  - **SyncedLyrics Extractor**: Multi-provider (`Lrclib`, `Musixmatch`, `Genius`) lyrics fetcher with noise-cleaned candidate query fallbacks, LRC timestamp stripping, and resumable manifests.
  - **Zero-Shot NLI Scorer**: Configurable Hugging Face NLI model (default `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, auto-downloaded if not cached) with customizable theme and emotion label banks (`.txt`, `.json`, `.csv`, or Python lists) and hypothesis templates.

## Installation

Install directly from GitHub or in editable mode from a local clone:

```bash
# Install from GitHub with all extras (youtube, essentia, lyrics, nli)
pip install "music-feature-extractors[all] @ git+https://github.com/gojira69/music-feature-extractors.git"

# Or from a local clone with specific extras:
pip install -e ".[youtube,lyrics,nli,dev]"
pip install -e ".[essentia]"
```

System requirements for audio conversion/probing and YouTube downloading:
- `ffmpeg` and `ffprobe` on `PATH`.

## Quickstart

### Python API

```python
from pathlib import Path
from music_extractors.audio import EssentiaConfig, EssentiaExtractorPipeline
from music_extractors.lyrics import NLIConfig, ZeroShotLyricsScorer

# 1. Essentia VA, genre, and mood/theme (auto-downloads missing models)
cfg = EssentiaConfig(models_dir=Path("essentia-models"), out_dir=Path("data/essentia"))
EssentiaExtractorPipeline(cfg).run(audio_files=sorted(Path("data/audio").glob("*.wav")))

# 2. Custom NLI model & custom theme/emotion banks
nli_cfg = NLIConfig(
    model_name="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    theme_bank=["nostalgia", "resilience", "solitude", "celebration"],
    emotion_bank=["melancholic", "euphoric", "serene", "anxious"],
)
scorer = ZeroShotLyricsScorer(config=nli_cfg)
themes_df = scorer.score_themes(Path("data/lyrics/lrc"), out_csv=Path("data/themes.csv"))
emotions_df = scorer.score_emotions(Path("data/lyrics/lrc"), out_csv=Path("data/emotions.csv"))
```

### Unified CLI (`music-extract`)

```bash
music-extract --help

# Download & standardize YouTube audio + metadata
music-extract download --input-csv tracks.csv --out-dir data/downloaded_songs

# Build clean informed metadata JSONs & summary CSV
music-extract metadata --status-json data/downloaded_songs/status.json \
    --out-dir data/downloaded_songs/informed_metadata \
    --summary-csv data/track_informed_metadata_summary.csv

# Extract Essentia VA, genre, and mood/theme features (auto-downloads missing models)
music-extract essentia --audio-dir data/downloaded_songs/audio \
    --models-dir essentia-models --out-dir data/essentia_features

# Fetch plain-text lyrics
music-extract lyrics --input-csv tracks.csv --out-dir data/lyrics

# Score lyrics with custom label bank & custom Hugging Face NLI model
music-extract nli --lrc-dir data/lyrics/lrc --bank themes \
    --labels-file my_themes.txt \
    --model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
    --out-csv data/track_themes.csv
```

## Project Layout

```
music-feature-extractors/
├── pyproject.toml
├── README.md
├── docs/
│   └── pipelines.md
├── src/music_extractors/
│   ├── cli.py
│   ├── utils/        # audio.py, io.py, text.py
│   ├── metadata/     # youtube_downloader.py, informed_metadata.py
│   ├── audio/        # essentia_extractor.py
│   └── lyrics/       # syncedlyrics_extractor.py, zeroshot_nli.py
└── tests/
```

## Running Tests

```bash
pytest
```
