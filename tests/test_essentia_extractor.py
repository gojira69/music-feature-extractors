"""Unit tests for Essentia VA, genre, and mood/theme extraction utilities."""

from pathlib import Path

import numpy as np
import pandas as pd

from music_extractors.audio.essentia_extractor import (
    DEFAULT_STAGE_SPECS,
    VA_MODELS,
    EssentiaConfig,
    EssentiaExtractorPipeline,
    ModelArtifact,
    SingleStageExtractor,
    compute_va_pairwise_correlations,
    ensure_model_artifact,
    stage_fieldnames,
    verify_essentia_models,
)


def test_stage_fieldnames_and_va_models():
    eff_fields = stage_fieldnames("effnet", top_k=5)
    assert "discogs400_top5_summary" in eff_fields
    assert "jamendo_genre_top1_label" in eff_fields
    assert "jamendo_moodtheme_top5_score" in eff_fields

    mus_fields = stage_fieldnames("musicnn")
    assert "deam_musicnn_valence" in mus_fields
    assert "muse_musicnn_arousal" in mus_fields

    vgg_fields = stage_fieldnames("vggish")
    assert "emomusic_vggish_valence" in vgg_fields
    assert len(VA_MODELS) == 6


def test_top_k_labels_and_mean_va():
    probs = np.array([[0.2, 0.7, 0.1], [0.3, 0.5, 0.2]])
    labels, scores = SingleStageExtractor.top_k_labels(probs, ["a", "b", "c"], k=2)
    assert labels == ["b", "a"]
    assert np.allclose(scores, [0.6, 0.25])

    va_preds = np.array([[0.4, 0.8], [0.6, 0.4]])
    v, a = SingleStageExtractor.mean_va(va_preds, ["valence", "arousal"])
    assert np.isclose(v, 0.5)
    assert np.isclose(a, 0.6)


def test_verify_essentia_models(tmp_path: Path):
    missing = verify_essentia_models(tmp_path)
    total_expected = sum(
        2 * (1 + len(spec.heads)) for spec in DEFAULT_STAGE_SPECS.values()
    )
    assert len(missing) == total_expected

    art = ModelArtifact(stem="custom-model", url_path="https://example.com/models/custom-model")
    assert art.resolve_urls() == (
        "https://example.com/models/custom-model.pb",
        "https://example.com/models/custom-model.json",
    )
    try:
        ensure_model_artifact(tmp_path, "feature-extractors", art, auto_download=False)
        raise AssertionError("Expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_compute_va_pairwise_correlations_and_merge(tmp_path: Path):
    eff_df = pd.DataFrame(
        [
            {"row_number": 1, "video_id": "v1", "extraction_status": "ok", "discogs400_top1_label": "Rock"},
            {"row_number": 2, "video_id": "v2", "extraction_status": "ok", "discogs400_top1_label": "Pop"},
            {"row_number": 3, "video_id": "v3", "extraction_status": "ok", "discogs400_top1_label": "Jazz"},
        ]
    )
    mus_df = pd.DataFrame(
        [
            {
                "video_id": "v1",
                "deam_musicnn_valence": 0.2, "deam_musicnn_arousal": 0.3,
                "emomusic_musicnn_valence": 0.3, "emomusic_musicnn_arousal": 0.4,
                "muse_musicnn_valence": 0.4, "muse_musicnn_arousal": 0.5,
            },
            {
                "video_id": "v2",
                "deam_musicnn_valence": 0.5, "deam_musicnn_arousal": 0.6,
                "emomusic_musicnn_valence": 0.6, "emomusic_musicnn_arousal": 0.7,
                "muse_musicnn_valence": 0.7, "muse_musicnn_arousal": 0.8,
            },
            {
                "video_id": "v3",
                "deam_musicnn_valence": 0.8, "deam_musicnn_arousal": 0.9,
                "emomusic_musicnn_valence": 0.9, "emomusic_musicnn_arousal": 0.95,
                "muse_musicnn_valence": 0.85, "muse_musicnn_arousal": 0.9,
            },
        ]
    )

    eff_df.to_csv(tmp_path / "stage_effnet_checkpoint.csv", index=False)
    mus_df.to_csv(tmp_path / "stage_musicnn_checkpoint.csv", index=False)

    pipe = EssentiaExtractorPipeline(EssentiaConfig(models_dir=tmp_path, out_dir=tmp_path))
    merged = pipe.merge_stages()
    assert len(merged) == 3
    assert (tmp_path / "essentia_extracted_features.csv").exists()

    corr_df = compute_va_pairwise_correlations(merged, tmp_path)
    assert not corr_df.empty
    assert (tmp_path / "va_pairwise_correlations_long.csv").exists()
