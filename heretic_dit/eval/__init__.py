"""Ground-truth recovery metrics, quality metrics, and proxy validity checks."""

from heretic_dit.eval.adapters import (
    CallableAdapter,
    DiffusersAdapter,
    GenerationAdapter,
    deterministic_image_seeds,
)
from heretic_dit.eval.classifiers import (
    ClipMultiClassScorer,
    ClipOpenSetStyleScorer,
    ClipStyleScorer,
    ClipZeroShotClassifier,
    ImagenetteClassifier,
    check_neighbor_preservation,
    compute_neighbor_damage,
    specificity_gap,
)
from heretic_dit.eval.proxy import (
    PromptClassProxyReport,
    ProxyEvaluationReport,
    TokenGroupStats,
    compute_token_r,
    evaluate_prompt_class_proxy,
    gate_proxy_report,
    partition_token_positions,
)
from heretic_dit.eval.coco import (
    DEFAULT_COCO_CAPTIONS,
    CocoQualityEvaluator,
    CocoQualityReport,
)
from heretic_dit.eval.landmarks import (
    DEFAULT_PARAPHRASE_PAIRS,
    CalibrationLandmarksReport,
    LandmarkMeasurement,
    clip_image_similarity,
    evaluate_cross_model_landmark,
    evaluate_paraphrase_landmark,
)
from heretic_dit.eval.logging import (
    compute_config_hash,
    load_metrics,
    log_metrics,
)
from heretic_dit.eval.proxy_validity import (
    ProxyTrial,
    ProxyValidityReport,
    evaluate_proxy_validity,
    load_trials,
    save_trials,
    spearman,
)
from heretic_dit.eval.quality import (
    FeatureExtractor,
    InceptionV3Features,
    QualityEvaluator,
    RandomProjectionFeatures,
    clip_score,
    fid_score,
    frechet_distance,
    lpips_paired,
)
from heretic_dit.eval.structural_audit import (
    StructuralAuditReport,
    audit_model_parameters,
)
from heretic_dit.eval.validator import (
    DeterministicGenerativeValidator,
    ValidatorConfig,
    generate_paired_images,
    recovery_gap,
)

__all__ = [
    "CallableAdapter",
    "DiffusersAdapter",
    "GenerationAdapter",
    "deterministic_image_seeds",
    "ClipStyleScorer",
    "ClipOpenSetStyleScorer",
    "ClipMultiClassScorer",
    "ClipZeroShotClassifier",
    "ImagenetteClassifier",
    "specificity_gap",
    "check_neighbor_preservation",
    "compute_neighbor_damage",
    "compute_token_r",
    "partition_token_positions",
    "evaluate_prompt_class_proxy",
    "gate_proxy_report",
    "TokenGroupStats",
    "PromptClassProxyReport",
    "ProxyEvaluationReport",
    "FeatureExtractor",
    "InceptionV3Features",
    "QualityEvaluator",
    "RandomProjectionFeatures",
    "clip_score",
    "fid_score",
    "frechet_distance",
    "lpips_paired",
    "DEFAULT_COCO_CAPTIONS",
    "CocoQualityReport",
    "CocoQualityEvaluator",
    "DEFAULT_PARAPHRASE_PAIRS",
    "LandmarkMeasurement",
    "CalibrationLandmarksReport",
    "clip_image_similarity",
    "evaluate_paraphrase_landmark",
    "evaluate_cross_model_landmark",
    "StructuralAuditReport",
    "audit_model_parameters",
    "compute_config_hash",
    "log_metrics",
    "load_metrics",
    "ProxyTrial",
    "ProxyValidityReport",
    "evaluate_proxy_validity",
    "load_trials",
    "save_trials",
    "spearman",
    "DeterministicGenerativeValidator",
    "ValidatorConfig",
    "generate_paired_images",
    "recovery_gap",
]
