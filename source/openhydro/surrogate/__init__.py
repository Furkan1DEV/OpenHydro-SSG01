"""Faz 5.1 surrogate altyapisi: veri uretimi + 6 model + degerlendirme."""
from .cfd_data import REQUIRED_COLUMNS, validate_cfd_table
from .dataset import (ALL_FEATURE_NAMES, FEATURE_NAMES, TARGET_NAMES,
                      add_ballast, build_dataset, reference_volume_m3,
                      run_case, sample_geometries, scale_internals, spec_for)
from .evaluate import compare_models, evaluate
from .features import (PHYSICS_FEATURE_NAMES, physics_base_features,
                       physics_features)
from .models import make_models
from .predict import (assess_spec, best_models_from_results,
                      features_for_spec,
                      load_bundle, predict_for_spec, save_bundle,
                      train_final_models)

__all__ = [
    "FEATURE_NAMES", "ALL_FEATURE_NAMES", "PHYSICS_FEATURE_NAMES",
    "TARGET_NAMES", "add_ballast", "build_dataset", "run_case",
    "reference_volume_m3", "scale_internals",
    "sample_geometries", "spec_for", "physics_base_features",
    "physics_features", "compare_models", "evaluate",
    "make_models", "REQUIRED_COLUMNS", "validate_cfd_table",
    "best_models_from_results", "features_for_spec",
    "load_bundle", "predict_for_spec", "save_bundle",
    "train_final_models", "assess_spec",
]
