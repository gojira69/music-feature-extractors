"""Low-memory, configurable Essentia audio feature extraction pipeline.

Extracts genre, mood/theme, and valence/arousal (VA) predictions from the
middlemost 30-second mono 16 kHz excerpt of each audio track. Models are
configurable per stage and automatically downloaded from ``essentia.upf.edu``
(or a custom URL) when not present locally.

Default stages:
  - ``effnet``:  ``discogs-effnet-bs64-1`` + ``discogs400``, ``jamendo_genre``, ``jamendo_moodtheme``
  - ``musicnn``: ``msd-musicnn-1`` + ``deam``, ``emomusic``, ``muse`` (VA)
  - ``vggish``:  ``audioset-vggish-3`` + ``deam``, ``emomusic``, ``muse`` (VA)
"""

from __future__ import annotations

import csv
import gc
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

from music_extractors.utils.audio import load_middle_excerpt_mono
from music_extractors.utils.io import setup_logger

SAMPLE_RATE = 16000
EXCERPT_SECONDS = 30.0
TOP_K = 5
STAGES: tuple[str, ...] = ("effnet", "musicnn", "vggish")

ESSENTIA_MODELS_BASE_URL = "https://essentia.upf.edu/models"


@dataclass(frozen=True)
class ModelArtifact:
    """Identifies a TensorFlow ``.pb`` + ``.json`` model pair and its download source."""

    stem: str
    url_path: str

    def resolve_urls(self, base_url: str = ESSENTIA_MODELS_BASE_URL) -> tuple[str, str]:
        """Return ``(pb_url, json_url)`` for this artifact."""
        if self.url_path.startswith(("http://", "https://")):
            prefix = self.url_path.rstrip("/")
        else:
            prefix = f"{base_url.rstrip('/')}/{self.url_path.lstrip('/')}"
        return f"{prefix}.pb", f"{prefix}.json"


@dataclass(frozen=True)
class BackboneSpec(ModelArtifact):
    """Embedding backbone specification."""

    predictor_cls: str = "TensorflowPredictEffnetDiscogs"
    output: str = "PartitionedCall:1"


@dataclass(frozen=True)
class HeadSpec(ModelArtifact):
    """Downstream classification or VA regression head specification."""

    key: str = ""
    kind: Literal["classification", "regression_va"] = "classification"


@dataclass(frozen=True)
class StageSpec:
    """Complete backbone + heads configuration for one extraction stage."""

    name: str
    backbone: BackboneSpec
    heads: tuple[HeadSpec, ...]


DEFAULT_STAGE_SPECS: dict[str, StageSpec] = {
    "effnet": StageSpec(
        name="effnet",
        backbone=BackboneSpec(
            stem="discogs-effnet-bs64-1",
            url_path="feature-extractors/discogs-effnet/discogs-effnet-bs64-1",
            predictor_cls="TensorflowPredictEffnetDiscogs",
            output="PartitionedCall:1",
        ),
        heads=(
            HeadSpec(
                key="discogs400",
                stem="genre_discogs400-discogs-effnet-1",
                url_path="classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1",
                kind="classification",
            ),
            HeadSpec(
                key="jamendo_genre",
                stem="mtg_jamendo_genre-discogs-effnet-1",
                url_path="classification-heads/mtg_jamendo_genre/mtg_jamendo_genre-discogs-effnet-1",
                kind="classification",
            ),
            HeadSpec(
                key="jamendo_moodtheme",
                stem="mtg_jamendo_moodtheme-discogs-effnet-1",
                url_path="classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1",
                kind="classification",
            ),
        ),
    ),
    "musicnn": StageSpec(
        name="musicnn",
        backbone=BackboneSpec(
            stem="msd-musicnn-1",
            url_path="feature-extractors/msd-musicnn/msd-musicnn-1",
            predictor_cls="TensorflowPredictMusiCNN",
            output="model/dense/BiasAdd",
        ),
        heads=(
            HeadSpec(
                key="deam_musicnn",
                stem="deam-msd-musicnn-2",
                url_path="classification-heads/deam/deam-msd-musicnn-2",
                kind="regression_va",
            ),
            HeadSpec(
                key="emomusic_musicnn",
                stem="emomusic-msd-musicnn-2",
                url_path="classification-heads/emomusic/emomusic-msd-musicnn-2",
                kind="regression_va",
            ),
            HeadSpec(
                key="muse_musicnn",
                stem="muse-msd-musicnn-2",
                url_path="classification-heads/muse/muse-msd-musicnn-2",
                kind="regression_va",
            ),
        ),
    ),
    "vggish": StageSpec(
        name="vggish",
        backbone=BackboneSpec(
            stem="audioset-vggish-3",
            url_path="feature-extractors/vggish/audioset-vggish-3",
            predictor_cls="TensorflowPredictVGGish",
            output="model/vggish/embeddings",
        ),
        heads=(
            HeadSpec(
                key="deam_vggish",
                stem="deam-audioset-vggish-2",
                url_path="classification-heads/deam/deam-audioset-vggish-2",
                kind="regression_va",
            ),
            HeadSpec(
                key="emomusic_vggish",
                stem="emomusic-audioset-vggish-2",
                url_path="classification-heads/emomusic/emomusic-audioset-vggish-2",
                kind="regression_va",
            ),
            HeadSpec(
                key="muse_vggish",
                stem="muse-audioset-vggish-2",
                url_path="classification-heads/muse/muse-audioset-vggish-2",
                kind="regression_va",
            ),
        ),
    ),
}

VA_MODELS: tuple[str, ...] = tuple(
    head.key
    for spec in DEFAULT_STAGE_SPECS.values()
    for head in spec.heads
    if head.kind == "regression_va"
)


@dataclass
class EssentiaConfig:
    """Configuration for :class:`EssentiaExtractorPipeline`."""

    models_dir: Path
    out_dir: Path
    batch_size: int = 25
    cooldown_sec: float = 0.25
    excerpt_seconds: float = EXCERPT_SECONDS
    sample_rate: int = SAMPLE_RATE
    top_k: int = TOP_K
    stages: tuple[str, ...] = STAGES
    stage_specs: dict[str, StageSpec] = field(default_factory=lambda: dict(DEFAULT_STAGE_SPECS))
    auto_download: bool = True
    models_base_url: str = ESSENTIA_MODELS_BASE_URL


def ensure_model_artifact(
    models_dir: Path,
    subdir: str,
    artifact: ModelArtifact,
    *,
    auto_download: bool = True,
    overwrite: bool = False,
    base_url: str = ESSENTIA_MODELS_BASE_URL,
) -> tuple[Path, Path]:
    """Ensure ``.pb`` and ``.json`` exist for ``artifact``, downloading if missing."""
    dest_dir = models_dir / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    pb_path = dest_dir / f"{artifact.stem}.pb"
    json_path = dest_dir / f"{artifact.stem}.json"
    pb_url, json_url = artifact.resolve_urls(base_url)

    for local_path, url in ((pb_path, pb_url), (json_path, json_url)):
        if local_path.exists() and not overwrite:
            continue
        if not auto_download:
            raise FileNotFoundError(
                f"Missing Essentia model file: {local_path}. "
                f"Set auto_download=True or download from {url}"
            )
        tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
        urllib.request.urlretrieve(url, tmp_path)
        tmp_path.replace(local_path)

    return pb_path, json_path


def verify_essentia_models(
    models_dir: Path,
    *,
    stage_specs: dict[str, StageSpec] | None = None,
) -> list[Path]:
    """Return a list of any missing Essentia ``.pb`` or ``.json`` files in ``models_dir``."""
    specs = stage_specs or DEFAULT_STAGE_SPECS
    missing: list[Path] = []
    for spec in specs.values():
        fe_dir = models_dir / "feature-extractors"
        for ext in (".pb", ".json"):
            p = fe_dir / f"{spec.backbone.stem}{ext}"
            if not p.exists():
                missing.append(p)
        heads_dir = models_dir / "actual-model-stuff"
        for head in spec.heads:
            for ext in (".pb", ".json"):
                p = heads_dir / f"{head.stem}{ext}"
                if not p.exists():
                    missing.append(p)
    return missing


def download_essentia_models(
    models_dir: Path,
    *,
    stage_specs: dict[str, StageSpec] | None = None,
    overwrite: bool = False,
    base_url: str = ESSENTIA_MODELS_BASE_URL,
) -> Path:
    """Download all configured Essentia backbones and heads into ``models_dir``."""
    specs = stage_specs or DEFAULT_STAGE_SPECS
    for spec in tqdm(specs.values(), desc="Essentia stage models", unit="stage"):
        ensure_model_artifact(
            models_dir,
            "feature-extractors",
            spec.backbone,
            auto_download=True,
            overwrite=overwrite,
            base_url=base_url,
        )
        for head in spec.heads:
            ensure_model_artifact(
                models_dir,
                "actual-model-stuff",
                head,
                auto_download=True,
                overwrite=overwrite,
                base_url=base_url,
            )
    return models_dir


def _configure_low_ram_env() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")


def _load_model_metadata(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        return json.load(f)


class SingleStageExtractor:
    """Loads a single Essentia embedding backbone and its classification/regression heads."""

    def __init__(
        self,
        stage: str,
        models_dir: Path,
        *,
        stage_spec: StageSpec | None = None,
        excerpt_seconds: float = EXCERPT_SECONDS,
        sample_rate: int = SAMPLE_RATE,
        top_k: int = TOP_K,
        auto_download: bool = True,
        models_base_url: str = ESSENTIA_MODELS_BASE_URL,
    ) -> None:
        _configure_low_ram_env()
        try:
            import essentia
            import essentia.standard as es
        except ImportError as exc:
            raise ImportError(
                "essentia-tensorflow is required for Essentia feature extraction. "
                "Install with: pip install 'music-feature-extractors[essentia]'"
            ) from exc

        essentia.log.infoActive = False
        essentia.log.warningActive = False

        if stage_spec is None:
            if stage not in DEFAULT_STAGE_SPECS:
                raise ValueError(
                    f"Unknown Essentia stage: {stage!r}. Expected one of {tuple(DEFAULT_STAGE_SPECS)}."
                )
            stage_spec = DEFAULT_STAGE_SPECS[stage]

        self.stage = stage
        self.stage_spec = stage_spec
        self.excerpt_seconds = excerpt_seconds
        self.sample_rate = sample_rate
        self.top_k = top_k

        bb_pb, _ = ensure_model_artifact(
            models_dir,
            "feature-extractors",
            stage_spec.backbone,
            auto_download=auto_download,
            base_url=models_base_url,
        )
        predictor_fn = getattr(es, stage_spec.backbone.predictor_cls)
        self.emb_model = predictor_fn(
            graphFilename=str(bb_pb),
            output=stage_spec.backbone.output,
        )

        self.head_specs: dict[str, dict[str, Any]] = {}
        self.heads: dict[str, Any] = {}
        for head in stage_spec.heads:
            head_pb, head_json = ensure_model_artifact(
                models_dir,
                "actual-model-stuff",
                head,
                auto_download=auto_download,
                base_url=models_base_url,
            )
            meta = _load_model_metadata(head_json)
            inp = meta["schema"]["inputs"][0]["name"]
            outp = meta["schema"]["outputs"][0]["name"]
            self.head_specs[head.key] = {"classes": meta["classes"], "kind": head.kind}
            self.heads[head.key] = es.TensorflowPredict2D(
                graphFilename=str(head_pb),
                input=inp,
                output=outp,
            )

    @staticmethod
    def top_k_labels(
        probs_2d: np.ndarray, classes: list[str], k: int = TOP_K
    ) -> tuple[list[str], list[float]]:
        mean_probs = np.mean(probs_2d, axis=0)
        top_idx = np.argsort(mean_probs)[::-1][:k]
        return [classes[i] for i in top_idx], [float(mean_probs[i]) for i in top_idx]

    @staticmethod
    def mean_va(preds_2d: np.ndarray, classes: list[str]) -> tuple[float, float]:
        mean_vals = np.mean(preds_2d, axis=0)
        return float(mean_vals[classes.index("valence")]), float(mean_vals[classes.index("arousal")])

    def extract(self, audio_path: str | Path) -> dict[str, Any]:
        """Extract features for a single audio file's middlemost mono excerpt."""
        excerpt, full_dur, start_sec, end_sec, excerpt_dur = load_middle_excerpt_mono(
            audio_path,
            excerpt_seconds=self.excerpt_seconds,
            sample_rate=self.sample_rate,
        )
        emb = self.emb_model(excerpt)

        row: dict[str, Any] = {
            "full_duration_sec": round(full_dur, 3),
            "excerpt_start_sec": round(start_sec, 3),
            "excerpt_end_sec": round(end_sec, 3),
            "excerpt_duration_sec": round(excerpt_dur, 3),
            "sample_rate": self.sample_rate,
            "mono": True,
        }

        for head in self.stage_spec.heads:
            preds = self.heads[head.key](emb)
            classes = self.head_specs[head.key]["classes"]
            if head.kind == "classification":
                labels, scores = self.top_k_labels(preds, classes, k=self.top_k)
                row[f"{head.key}_top{self.top_k}_summary"] = "; ".join(
                    f"{lbl} ({scr:.4f})" for lbl, scr in zip(labels, scores)
                )
                for rank in range(self.top_k):
                    row[f"{head.key}_top{rank + 1}_label"] = labels[rank]
                    row[f"{head.key}_top{rank + 1}_score"] = round(scores[rank], 6)
            else:
                val, aro = self.mean_va(preds, classes)
                row[f"{head.key}_valence"] = round(val, 6)
                row[f"{head.key}_arousal"] = round(aro, 6)

        del excerpt, emb
        gc.collect()
        return row


def extract_essentia_features(
    audio_path: str | Path,
    models_dir: Path,
    *,
    stages: Sequence[str] = STAGES,
    stage_specs: dict[str, StageSpec] | None = None,
    excerpt_seconds: float = EXCERPT_SECONDS,
    sample_rate: int = SAMPLE_RATE,
    top_k: int = TOP_K,
    auto_download: bool = True,
) -> dict[str, Any]:
    """Extract Essentia VA, genre, and mood/theme features for a single audio file."""
    specs = stage_specs or DEFAULT_STAGE_SPECS
    combined: dict[str, Any] = {"audio_path": str(audio_path)}
    for stage in stages:
        extractor = SingleStageExtractor(
            stage,
            models_dir,
            stage_spec=specs.get(stage),
            excerpt_seconds=excerpt_seconds,
            sample_rate=sample_rate,
            top_k=top_k,
            auto_download=auto_download,
        )
        combined.update(extractor.extract(audio_path))
        del extractor
        gc.collect()
    return combined


def stage_fieldnames(
    stage: str,
    top_k: int = TOP_K,
    *,
    stage_spec: StageSpec | None = None,
) -> list[str]:
    spec = stage_spec or DEFAULT_STAGE_SPECS.get(stage)
    if spec is None:
        raise ValueError(f"Unknown Essentia stage: {stage!r}")

    base = [
        "row_number",
        "video_id",
        "song_title",
        "song_artist",
        "audio_path",
        "extraction_status",
        "error_message",
        "full_duration_sec",
        "excerpt_start_sec",
        "excerpt_end_sec",
        "excerpt_duration_sec",
        "sample_rate",
        "mono",
    ]
    for head in spec.heads:
        if head.kind == "classification":
            base.append(f"{head.key}_top{top_k}_summary")
            for rank in range(1, top_k + 1):
                base.extend([f"{head.key}_top{rank}_label", f"{head.key}_top{rank}_score"])
        else:
            base.extend([f"{head.key}_valence", f"{head.key}_arousal"])
    return base


def compute_va_pairwise_correlations(
    df: pd.DataFrame,
    out_dir: Path,
    logger: logging.Logger | None = None,
    va_models: Sequence[str] = VA_MODELS,
) -> pd.DataFrame:
    """Compute pairwise Pearson and Spearman correlations across VA models."""
    ok_df = df[df["extraction_status"] == "ok"].copy()
    if len(ok_df) < 3:
        if logger:
            logger.warning("Too few valid tracks (%d) to compute VA correlations.", len(ok_df))
        return pd.DataFrame()

    long_rows: list[dict[str, Any]] = []
    for dim in ("valence", "arousal"):
        cols = [f"{m}_{dim}" for m in va_models if f"{m}_{dim}" in ok_df.columns]
        if not cols:
            continue
        for c in cols:
            ok_df[c] = pd.to_numeric(ok_df[c], errors="coerce")

        ok_df[cols].corr(method="pearson").to_csv(out_dir / f"va_{dim}_pearson_matrix.csv")
        ok_df[cols].corr(method="spearman").to_csv(out_dir / f"va_{dim}_spearman_matrix.csv")

        for m1, m2 in combinations(va_models, 2):
            c1, c2 = f"{m1}_{dim}", f"{m2}_{dim}"
            if c1 not in ok_df.columns or c2 not in ok_df.columns:
                continue
            pair = ok_df[[c1, c2]].dropna()
            n = len(pair)
            if n >= 3:
                pr, pp = pearsonr(pair[c1], pair[c2])
                sr, sp = spearmanr(pair[c1], pair[c2])
            else:
                pr = pp = sr = sp = np.nan

            long_rows.append(
                {
                    "dimension": dim,
                    "model_1": m1,
                    "model_2": m2,
                    "n_tracks": n,
                    "pearson_r": round(float(pr), 6) if np.isfinite(pr) else np.nan,
                    "pearson_p": float(pp) if np.isfinite(pp) else np.nan,
                    "spearman_rho": round(float(sr), 6) if np.isfinite(sr) else np.nan,
                    "spearman_p": float(sp) if np.isfinite(sp) else np.nan,
                }
            )

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "va_pairwise_correlations_long.csv", index=False)
    return long_df


class EssentiaExtractorPipeline:
    """Orchestrates multi-stage subprocess-isolated Essentia extraction with checkpointing."""

    def __init__(self, config: EssentiaConfig) -> None:
        self.config = config
        self.config.out_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger(
            "music_extractors.essentia", self.config.out_dir / "logs" / "essentia_extraction.log"
        )

    @staticmethod
    def run_worker_batch(
        stage: str,
        batch_json: Path,
        models_dir: Path,
        cooldown_sec: float = 0.25,
        auto_download: bool = True,
    ) -> None:
        """Process a batch JSON in an isolated worker subprocess and emit JSON lines."""
        try:
            os.nice(10)
        except OSError:
            pass

        tracks = json.loads(batch_json.read_text(encoding="utf-8"))
        extractor = SingleStageExtractor(stage, models_dir, auto_download=auto_download)

        for track in tracks:
            vid = str(track["video_id"])
            audio_path = str(track["audio_path"])
            base_row = {
                "row_number": track.get("row_number", ""),
                "video_id": vid,
                "song_title": track.get("song_title", ""),
                "song_artist": track.get("song_artist", ""),
                "audio_path": audio_path,
            }
            try:
                if not Path(audio_path).exists():
                    raise FileNotFoundError(f"Audio file not found: {audio_path}")
                feats = extractor.extract(audio_path)
                out_row = {**base_row, "extraction_status": "ok", "error_message": "", **feats}
            except Exception as exc:  # noqa: BLE001
                out_row = {**base_row, "extraction_status": "error", "error_message": str(exc)}

            sys.stdout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            sys.stdout.flush()

            if cooldown_sec > 0:
                time.sleep(cooldown_sec)

    def run_stage(
        self,
        stage: str,
        tracks_df: pd.DataFrame,
        *,
        retry_errors: bool = False,
    ) -> Path:
        """Run one backbone stage across ``tracks_df`` with per-track ``fsync`` checkpointing."""
        spec = self.config.stage_specs[stage]
        if self.config.auto_download:
            ensure_model_artifact(
                self.config.models_dir,
                "feature-extractors",
                spec.backbone,
                auto_download=True,
                base_url=self.config.models_base_url,
            )
            for head in spec.heads:
                ensure_model_artifact(
                    self.config.models_dir,
                    "actual-model-stuff",
                    head,
                    auto_download=True,
                    base_url=self.config.models_base_url,
                )

        stage_csv = self.config.out_dir / f"stage_{stage}_checkpoint.csv"
        fields = stage_fieldnames(stage, self.config.top_k, stage_spec=spec)

        completed_ids: set[str] = set()
        if stage_csv.exists():
            prev_df = pd.read_csv(stage_csv, dtype={"video_id": str})
            if retry_errors:
                prev_df = prev_df[prev_df["extraction_status"] == "ok"].copy()
                prev_df.to_csv(stage_csv, index=False)
            completed_ids.update(prev_df["video_id"].dropna().tolist())

        todo_df = tracks_df[~tracks_df["video_id"].isin(completed_ids)].copy()
        self.logger.info("Stage [%s]: %d done, %d remaining.", stage, len(completed_ids), len(todo_df))
        if todo_df.empty:
            return stage_csv

        records = todo_df[
            ["row_number", "video_id", "song_title", "song_artist", "audio_path"]
        ].to_dict(orient="records")
        batch_file = self.config.out_dir / f"_current_batch_{stage}.json"

        file_exists = stage_csv.exists() and stage_csv.stat().st_size > 0
        with stage_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not file_exists:
                writer.writeheader()
                f.flush()

            pbar = tqdm(total=len(records), desc=f"Stage {stage}", unit="track")
            for start in range(0, len(records), self.config.batch_size):
                batch = records[start : start + self.config.batch_size]
                batch_file.write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")

                cmd = [
                    sys.executable,
                    "-m",
                    "music_extractors.audio.essentia_extractor",
                    "--worker-stage",
                    stage,
                    "--worker-batch-json",
                    str(batch_file),
                    "--models-dir",
                    str(self.config.models_dir),
                    "--cooldown",
                    str(self.config.cooldown_sec),
                ]
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    out_row = json.loads(line)
                    writer.writerow({k: out_row.get(k, "") for k in fields})
                    f.flush()
                    os.fsync(f.fileno())
                    pbar.set_postfix_str(str(out_row.get("video_id", "")))
                    pbar.update(1)

                ret = proc.wait()
                if ret != 0:
                    err = proc.stderr.read().strip() if proc.stderr else ""
                    raise RuntimeError(f"Stage [{stage}] worker exited {ret}: {err[-500:]}")
            pbar.close()

        if batch_file.exists():
            batch_file.unlink()
        return stage_csv

    def merge_stages(self) -> pd.DataFrame:
        """Merge completed stage checkpoint CSVs into ``essentia_extracted_features.csv``."""
        s_eff = (
            pd.read_csv(self.config.out_dir / "stage_effnet_checkpoint.csv", dtype={"video_id": str})
            if (self.config.out_dir / "stage_effnet_checkpoint.csv").exists()
            else pd.DataFrame()
        )
        s_mus = (
            pd.read_csv(self.config.out_dir / "stage_musicnn_checkpoint.csv", dtype={"video_id": str})
            if (self.config.out_dir / "stage_musicnn_checkpoint.csv").exists()
            else pd.DataFrame()
        )
        s_vgg = (
            pd.read_csv(self.config.out_dir / "stage_vggish_checkpoint.csv", dtype={"video_id": str})
            if (self.config.out_dir / "stage_vggish_checkpoint.csv").exists()
            else pd.DataFrame()
        )

        frames = [df for df in (s_eff, s_mus, s_vgg) if not df.empty]
        if not frames:
            return pd.DataFrame()

        merged = (
            s_eff.drop_duplicates(subset=["video_id"], keep="last").copy()
            if not s_eff.empty
            else frames[0].drop_duplicates(subset=["video_id"], keep="last").copy()
        )

        if not s_mus.empty and merged is not s_mus:
            mus_cols = ["video_id"] + [
                f"{m}_{d}"
                for m in ("deam_musicnn", "emomusic_musicnn", "muse_musicnn")
                for d in ("valence", "arousal")
            ]
            merged = merged.merge(
                s_mus.drop_duplicates(subset=["video_id"], keep="last")[mus_cols],
                on="video_id",
                how="outer",
            )
        if not s_vgg.empty and merged is not s_vgg:
            vgg_cols = ["video_id"] + [
                f"{m}_{d}"
                for m in ("deam_vggish", "emomusic_vggish", "muse_vggish")
                for d in ("valence", "arousal")
            ]
            merged = merged.merge(
                s_vgg.drop_duplicates(subset=["video_id"], keep="last")[vgg_cols],
                on="video_id",
                how="outer",
            )

        final_csv = self.config.out_dir / "essentia_extracted_features.csv"
        merged.to_csv(final_csv, index=False)
        return merged

    def run(
        self,
        download_summary_csv: Path | None = None,
        *,
        audio_files: Sequence[str | Path] | None = None,
        retry_errors: bool = False,
        compute_correlations: bool = True,
    ) -> pd.DataFrame:
        """Execute configured Essentia stages from ``download_summary_csv`` or ``audio_files``."""
        if download_summary_csv is not None:
            ds = pd.read_csv(download_summary_csv)
            if "status" in ds.columns:
                ds = ds[ds["status"] == "downloaded"].copy()
            ds["video_id"] = ds["video_id"].astype(str)
        elif audio_files is not None:
            ds = pd.DataFrame(
                [
                    {
                        "row_number": idx + 1,
                        "video_id": Path(fp).stem,
                        "song_title": "",
                        "song_artist": "",
                        "audio_path": str(Path(fp)),
                    }
                    for idx, fp in enumerate(audio_files)
                ]
            )
        else:
            raise ValueError("Provide either download_summary_csv or audio_files.")

        for stage in self.config.stages:
            self.run_stage(stage, ds, retry_errors=retry_errors)

        merged = self.merge_stages()
        if compute_correlations and not merged.empty:
            va_models = tuple(
                h.key
                for s in self.config.stage_specs.values()
                for h in s.heads
                if h.kind == "regression_va"
            )
            compute_va_pairwise_correlations(
                merged, self.config.out_dir, self.logger, va_models=va_models
            )

        return merged


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-stage", type=str, required=True)
    parser.add_argument("--worker-batch-json", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--cooldown", type=float, default=0.25)
    _args = parser.parse_args()
    EssentiaExtractorPipeline.run_worker_batch(
        _args.worker_stage, _args.worker_batch_json, _args.models_dir, _args.cooldown
    )
