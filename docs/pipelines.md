# Extraction Pipelines Guide

This document details the inputs, outputs, parameters, and checkpointing behavior of every pipeline in `music-feature-extractors`.

---

## 1. YouTube Audio & Metadata Downloader (`metadata.youtube_downloader`)

- **Inputs**: A CSV file containing `url`, `title`, and `artist` columns (configurable via `DownloadConfig`).
- **Processing**:
  1. Validates YouTube URLs against accepted domains (`youtube.com`, `youtu.be`, `music.youtube.com`, `youtube-nocookie.com`).
  2. Extracts full `yt-dlp` metadata with exponential backoff retries.
  3. Filters tracks exceeding `max_duration_seconds` (default 30 minutes).
  4. Downloads best audio and converts via `ffmpeg` to **44.1 kHz, stereo, 16-bit PCM WAV** (`pcm_s16le`).
  5. Validates output via `ffprobe`.
- **Outputs**:
  - `audio/<row>_<video_id>.wav`
  - `metadata/<row>_<video_id>.json`
  - `status.json` (atomic writes for seamless resume)
  - `download_summary.csv`

---

## 2. Informed Metadata Builder (`metadata.informed_metadata`)

- **Inputs**: `status.json` produced by `YouTubeDownloader`.
- **Processing**:
  - Separates clean `artist` and `song_title` using YouTube Music tags first, falling back to `parse_artist_and_title` (handles `- Topic` channels, `Title - Artist` overrides, classical `Composer: Work | Performer`, and fuzzy channel matching).
  - Extracts lyrics blocks from YouTube video descriptions when clearly present (`extract_lyrics_from_description`), rejecting prose bios.
  - Drops bulky technical `yt-dlp` fields (formats, thumbnails, heatmaps, raw caption dicts).
- **Outputs**: Per-track clean JSONs in `out_dir` + summary CSV.

---

## 3. Essentia 3-Stage Extractor (`audio.essentia_extractor`)

- **Low-RAM Design**:
  - Runs independent single-backbone stages (`effnet`, `musicnn`, `vggish`) in isolated worker subprocesses (`batch_size=25`) so C++ / TensorFlow memory is reclaimed after every batch.
  - Decodes only the middlemost 30s mono 16 kHz excerpt via `ffprobe` + `ffmpeg` input-seeking.
  - Checkpoints every track immediately with `os.fsync()`.
  - Computes pairwise Pearson and Spearman correlation matrices across all VA models (`deam`, `emomusic`, `muse` × `vggish`, `musicnn`).
- **Configurable Models & Auto-Download**:
  - Override any backbone or head via `StageSpec`, `BackboneSpec`, and `HeadSpec` in `EssentiaConfig.stage_specs`.
  - When `auto_download=True` (default), missing `.pb` and `.json` files are downloaded automatically from `https://essentia.upf.edu/models` (or a custom URL in `ModelArtifact.url_path`).

---

## 4. Lyrics & Zero-Shot NLI (`lyrics.syncedlyrics_extractor`, `lyrics.zeroshot_nli`)

- **SyncedLyricsExtractor**: Queries `Lrclib`, `Musixmatch`, and `Genius` with noise-cleaned candidate queries, strips LRC timestamps/metadata, and writes `<song_id>.lrc` + `lyrics_manifest.csv` + `lyrics_failed.csv`.
- **ZeroShotLyricsScorer**:
  - Chunks `.lrc` text into 280-word segments (ignoring `[Verse]`/`[Chorus]` headers).
  - Supports any Hugging Face zero-shot NLI model (`NLIConfig.model_name`, auto-downloaded if not cached locally).
  - Supports custom theme and emotion label banks via `NLIConfig.theme_bank`, `NLIConfig.emotion_bank`, `load_label_bank(...)` (`.txt`, `.json`, `.csv`), or CLI `--labels-file` and `--template`.
