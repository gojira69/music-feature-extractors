"""Audio feature extraction pipelines using Essentia TensorFlow models."""

from music_extractors.audio.essentia_extractor import (
    DEFAULT_STAGE_SPECS,
    ESSENTIA_MODELS_BASE_URL,
    STAGES,
    VA_MODELS,
    BackboneSpec,
    EssentiaConfig,
    EssentiaExtractorPipeline,
    HeadSpec,
    ModelArtifact,
    SingleStageExtractor,
    StageSpec,
    compute_va_pairwise_correlations,
    download_essentia_models,
    ensure_model_artifact,
    extract_essentia_features,
    verify_essentia_models,
)

__all__ = [
    "DEFAULT_STAGE_SPECS",
    "ESSENTIA_MODELS_BASE_URL",
    "STAGES",
    "VA_MODELS",
    "BackboneSpec",
    "EssentiaConfig",
    "EssentiaExtractorPipeline",
    "HeadSpec",
    "ModelArtifact",
    "SingleStageExtractor",
    "StageSpec",
    "compute_va_pairwise_correlations",
    "download_essentia_models",
    "ensure_model_artifact",
    "extract_essentia_features",
    "verify_essentia_models",
]
