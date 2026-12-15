"""Zero-shot NLI scoring for lyrical themes and emotions with configurable models and label banks."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from tqdm import tqdm

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_THEME_TEMPLATE = "These song lyrics are about {}."
DEFAULT_EMOTION_TEMPLATE = "The emotional tone of these song lyrics is {}."

THEME_BANK: list[str] = [
    "love", "heartbreak", "loss", "death", "faith", "freedom",
    "friendship", "family", "loneliness", "self-discovery", "rebellion",
    "war", "peace", "hope", "betrayal", "addiction", "wealth",
    "poverty", "justice", "nostalgia", "identity", "empowerment",
    "desire", "jealousy", "forgiveness", "gratitude", "ambition",
    "survival", "nature", "spirituality", "celebration", "regret",
    "innocence", "growing-up", "home", "adventure", "fantasy",
    "resilience", "patriotism", "protest", "unity", "sacrifice",
    "sexuality", "obsession", "revenge", "fame", "isolation",
    "trust", "journey", "change",
]

EMOTION_BANK: list[str] = [
    "happy", "sad", "angry", "fearful", "hopeful", "melancholic",
    "euphoric", "anxious", "peaceful", "nostalgic", "passionate",
    "bittersweet", "defiant", "tender", "lonely", "empowered",
    "sombre", "playful", "dramatic", "uplifting", "dark",
    "romantic", "energetic", "reflective", "desperate", "serene",
    "aggressive", "vulnerable", "triumphant", "mournful",
    "joyful", "wistful", "intense", "calm", "rebellious",
    "dreamy", "haunting", "cheerful", "gloomy", "confident",
    "sentimental", "brooding", "ecstatic", "restless", "resigned",
    "whimsical", "ominous", "fiery", "soothing", "raw",
]

SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")


@dataclass
class NLIConfig:
    """Configuration for :class:`ZeroShotLyricsScorer`."""

    model_name: str = DEFAULT_NLI_MODEL
    theme_bank: list[str] = field(default_factory=lambda: list(THEME_BANK))
    emotion_bank: list[str] = field(default_factory=lambda: list(EMOTION_BANK))
    theme_template: str = DEFAULT_THEME_TEMPLATE
    emotion_template: str = DEFAULT_EMOTION_TEMPLATE
    batch_size: int = 64
    chunk_words: int = 280
    min_words: int = 15
    local_files_only: bool = False


def load_label_bank(source: Path | Sequence[str]) -> list[str]:
    """Load a deduplicated label bank from a sequence of strings or a ``.txt``/``.json``/``.csv`` file."""
    if not isinstance(source, (str, Path)):
        labels = [str(s).strip() for s in source if str(s).strip()]
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Label bank file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError(f"Expected JSON list of strings in {path}")
            labels = [str(s).strip() for s in raw if str(s).strip()]
        elif suffix == ".csv":
            df = pd.read_csv(path)
            col = "label" if "label" in df.columns else df.columns[0]
            labels = [str(s).strip() for s in df[col].dropna() if str(s).strip()]
        else:
            labels = [
                ln.strip()
                for ln in path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]

    seen: set[str] = set()
    unique: list[str] = []
    for lbl in labels:
        if lbl not in seen:
            seen.add(lbl)
            unique.append(lbl)
    if not unique:
        raise ValueError("Label bank cannot be empty.")
    return unique


def chunk_lyrics_words(raw_text: str | None, *, chunk_words: int = 280) -> tuple[list[str], int]:
    """Strip ``[Section]`` headers and split lyrics into fixed-size word chunks."""
    if not raw_text:
        return [], 0
    lines = [
        ln.strip()
        for ln in raw_text.splitlines()
        if ln.strip() and not SECTION_HEADER_RE.match(ln.strip())
    ]
    words = " ".join(lines).split()
    wc = len(words)
    if wc == 0:
        return [], 0
    chunks = [" ".join(words[i : i + chunk_words]) for i in range(0, wc, chunk_words)]
    return [c for c in chunks if c.strip()], wc


class ZeroShotLyricsScorer:
    """Zero-shot multi-label NLI scorer for song lyrics.

    Automatically downloads ``model_name`` from Hugging Face Hub when not cached locally.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        config: NLIConfig | None = None,
        batch_size: int = 64,
        chunk_words: int = 280,
        min_words: int = 15,
        local_files_only: bool = False,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = NLIConfig(
                model_name=model_name,
                batch_size=batch_size,
                chunk_words=chunk_words,
                min_words=min_words,
                local_files_only=local_files_only,
            )
        self._clf = None
        self._torch = None

    def _load_pipeline(self):
        if self._clf is not None:
            return self._clf
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for zero-shot NLI scoring. "
                "Install with: pip install 'music-feature-extractors[nli]'"
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        self._torch = torch
        self._clf = pipeline(
            "zero-shot-classification",
            model=self.config.model_name,
            device=device,
            dtype=torch.float16 if device == 0 else torch.float32,
            model_kwargs={"local_files_only": self.config.local_files_only},
        )
        return self._clf

    def score_directory(
        self,
        lrc_dir: Path,
        *,
        labels: Path | Sequence[str],
        hypothesis_template: str,
        song_ids: Sequence[str] | None = None,
        out_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Score all ``.lrc`` files in ``lrc_dir`` against ``labels`` via mean chunk aggregation."""
        label_list = load_label_bank(labels)
        clf = self._load_pipeline()
        assert self._torch is not None

        if song_ids is None:
            candidate_ids = sorted(p.stem for p in lrc_dir.glob("*.lrc"))
        else:
            candidate_ids = list(dict.fromkeys(str(s) for s in song_ids))

        valid_records: list[dict[str, int | str]] = []
        all_chunks: list[str] = []
        chunk_song_idx: list[int] = []

        for sid in candidate_ids:
            lrc_path = lrc_dir / f"{sid}.lrc"
            if not lrc_path.exists():
                continue
            chunks, wc = chunk_lyrics_words(
                lrc_path.read_text(encoding="utf-8", errors="ignore"),
                chunk_words=self.config.chunk_words,
            )
            if wc >= self.config.min_words and chunks:
                idx = len(valid_records)
                valid_records.append({"song_id": sid, "word_count": wc, "n_chunks": len(chunks)})
                for ch in chunks:
                    all_chunks.append(ch)
                    chunk_song_idx.append(idx)

        if not valid_records:
            return pd.DataFrame(columns=["song_id", "word_count", "n_chunks", *label_list])

        df_tracks = pd.DataFrame(valid_records)
        chunk_scores: list[dict[str, float]] = []

        with self._torch.inference_mode():
            for i in tqdm(
                range(0, len(all_chunks), self.config.batch_size),
                desc="Zero-shot NLI scoring",
                unit="batch",
            ):
                batch = all_chunks[i : i + self.config.batch_size]
                preds = clf(
                    batch,
                    candidate_labels=label_list,
                    multi_label=True,
                    hypothesis_template=hypothesis_template,
                )
                if isinstance(preds, dict):
                    preds = [preds]
                for res in preds:
                    chunk_scores.append(
                        {lbl: float(scr) for lbl, scr in zip(res["labels"], res["scores"])}
                    )

        chunk_df = pd.DataFrame(chunk_scores)
        chunk_df["song_idx"] = chunk_song_idx
        mean_df = chunk_df.groupby("song_idx", as_index=False).mean().drop(columns=["song_idx"])
        mean_df = mean_df[label_list]

        scored = pd.concat([df_tracks[["song_id", "word_count", "n_chunks"]], mean_df], axis=1)
        if out_csv is not None:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(out_csv, index=False)
        return scored

    def score_themes(
        self,
        lrc_dir: Path,
        *,
        labels: Path | Sequence[str] | None = None,
        hypothesis_template: str | None = None,
        song_ids: Sequence[str] | None = None,
        out_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Score lyrics against the configured (or custom) theme bank."""
        return self.score_directory(
            lrc_dir,
            labels=labels if labels is not None else self.config.theme_bank,
            hypothesis_template=hypothesis_template or self.config.theme_template,
            song_ids=song_ids,
            out_csv=out_csv,
        )

    def score_emotions(
        self,
        lrc_dir: Path,
        *,
        labels: Path | Sequence[str] | None = None,
        hypothesis_template: str | None = None,
        song_ids: Sequence[str] | None = None,
        out_csv: Path | None = None,
    ) -> pd.DataFrame:
        """Score lyrics against the configured (or custom) emotion bank."""
        return self.score_directory(
            lrc_dir,
            labels=labels if labels is not None else self.config.emotion_bank,
            hypothesis_template=hypothesis_template or self.config.emotion_template,
            song_ids=song_ids,
            out_csv=out_csv,
        )
