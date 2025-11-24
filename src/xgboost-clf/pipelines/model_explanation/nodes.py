from typing import Any, Dict, Optional, Tuple, Union, List
import os
import json
import logging
import importlib
import tempfile
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import mlflow
import warnings
from mlflow.tracking import MlflowClient
from .xai_utils import _normalize_base_values

warnings.filterwarnings("ignore", category=UserWarning, module="shap.explainers._deep.deep_tf")
warnings.filterwarnings("ignore", category=UserWarning, module="keras.src.models.functional")

# 0 = all, 1 = INFO, 2 = WARNING, 3 = ERROR
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ------------------------------
# Utility imports
# ------------------------------

def _try(name: str):
    """Attempt to import a module if available, else return None."""
    if importlib.util.find_spec(name):
        return importlib.import_module(name)
    return None


_xgb = _try("xgboost")
_lgb = _try("lightgbm")
_tf = _try("tensorflow")
_torch = _try("torch")


# ------------------------------
# Model utilities
# ------------------------------

def _detect_model_type(model: Any) -> str:
    """Detect the type of model (xgboost, lightgbm, keras, etc.)."""
    t = str(type(model)).lower()

    if (
        _xgb
        and ("xgboost" in t or "xgb" in t or hasattr(model, "get_booster"))
    ):
        return "xgboost"

    if (
        _lgb and ("lightgbm" in t or "lgbm" in t or hasattr(model, "booster_"))
    ):
        return "lightgbm"

    if (
        "randomforest" in t
        or "forest" in t
        or hasattr(model, "feature_importances_")
    ):
        return "tree"

    if (
        "sklearn" in t
        or hasattr(model, "predict_proba")
    ):
        return "sklearn"

    if (
        _tf
        and (
            "tensorflow" in t
            or "keras" in t
            or hasattr(model, "fit"))
    ):
        return "keras"

    if (
        _torch
        and (
            "torch" in t
            or "pytorch" in t)
    ):
        return "pytorch"

    if (
        "pyfunc" in t
        or (
            hasattr(model, "predict")
            and hasattr(model, "_model_impl")
        )
    ):
        return "pyfunc"

    return "unknown"


def _make_predictable_callable(model: Any):
    """Create a prediction callable from the model."""
    if hasattr(model, "predict"):
        return lambda x: model.predict(x)
    if hasattr(model, "predict_proba"):
        return lambda x: model.predict_proba(x)
    return lambda x: model(x)


# ------------------------------
# Intrinsically explainable models
# ------------------------------

def _handle_intrinsically_explainable_model(
    model: Any,
    feature_names: List[str],
    save_dir: str,
    X_array: Optional[np.ndarray] = None
) -> Tuple[List[str], str]:
    """
    Handle intrinsically explainable models (linear/logistic regression, decision trees).
    Extract coefficients or feature importances directly and save them as artifacts.
    Also save metadata in a consistent format for plotting.
    """
    importance_array = None

    if hasattr(model, "coef_"):
        importance_array = np.asarray(model.coef_).flatten()
        logger.info("Extracted coefficients from intrinsically explainable model.")
    elif hasattr(model, "feature_importances_"):
        importance_array = np.asarray(model.feature_importances_)
        logger.info("Extracted feature importances from intrinsically explainable model.")

    if importance_array is not None:
        p = os.path.join(save_dir, "intrinsic_importances.npy")
        np.save(p, importance_array)

        # Save input data for plotting convenience
        if X_array is not None:
            df = pd.DataFrame(X_array, columns=feature_names)
            df.to_csv(os.path.join(save_dir, "X_for_shap_input.csv"), index=False)

        # Save metadata in a consistent schema (no SHAP keys!)
        meta = {
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "detected_type": "intrinsic",
            "explainer_type": "intrinsic",
            "intrinsic": True,
            "intrinsic_importances_saved": os.path.basename(p),
        }
        meta_path = os.path.join(save_dir, "intrinsic_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Saved intrinsic explainability artifacts to %s and metadata to %s", p, meta_path)
        return [p], meta_path

    logger.info("Model is not intrinsically explainable (no coef_ or feature_importances_).")
    return [], ""


def _log_intrinsic_to_mlflow(
    intrinsic_paths: List[str],
    meta_path: str,
    target_run_id: Optional[str]
) -> None:
    """
    Attach intrinsic explainability artifacts (coefficients/feature importances) to MLflow run.
    """
    if not target_run_id:
        logger.info("No target run_id available or mlflow_log_artifacts disabled; intrinsic artifacts remain on disk.")
        return

    client = MlflowClient()
    try:
        logger.info("Uploading intrinsic explainability artifacts to MLflow run %s", target_run_id)
        for pth in intrinsic_paths:
            try:
                client.log_artifact(run_id=target_run_id, local_path=os.path.abspath(pth), artifact_path="intrinsic")
            except Exception as e:
                logger.warning("Failed to log intrinsic artifact %s to run %s: %s", pth, target_run_id, e)

        if meta_path and os.path.exists(meta_path):
            try:
                client.log_artifact(run_id=target_run_id, local_path=os.path.abspath(meta_path), artifact_path="intrinsic")
            except Exception as e:
                logger.warning("Failed to log intrinsic metadata %s to run %s: %s", meta_path, target_run_id, e)

        logger.info("Successfully uploaded intrinsic explainability artifacts to run %s", target_run_id)
    except Exception:
        logger.exception("Failed to upload intrinsic artifacts to run %s", target_run_id)


# ------------------------------
# Explainer selection
# ------------------------------

def _choose_explainer_by_type(
    explainer_type: str,
    model: Any,
    model_type: str,
    X_background: Union[np.ndarray, pd.DataFrame],
    pred_callable: Optional[callable],
    gpu_enabled: bool,
    use_gradient: bool
) -> Tuple[Any, Optional[callable]]:
    """Choose appropriate SHAP explainer based on type and model."""
    et = (explainer_type or "auto").lower()
    pc_in = pred_callable

    def _try_tree():
        if not hasattr(shap, "TreeExplainer"):
            raise RuntimeError("TreeExplainer not available")
        logger.info("Using TreeExplainer for tree-based model (detected_type=%s)", model_type)        
        return shap.TreeExplainer(model), None

    def _try_deep():
        if not hasattr(shap, "DeepExplainer"):
            raise RuntimeError("DeepExplainer not available")
        if model_type not in ("keras", "tensorflow", "pytorch"):
            raise RuntimeError("DeepExplainer requires a Keras/TensorFlow or PyTorch model")
        logger.info("Using DeepExplainer for Deep Learning model (detected_type=%s)", model_type)
        return shap.DeepExplainer(model, X_background), None

    def _try_gradient():
        if not hasattr(shap, "GradientExplainer"):
            raise RuntimeError("GradientExplainer not available")
        if model_type not in ("keras", "tensorflow", "pytorch"):
            raise RuntimeError("GradientExplainer requires a Keras/TensorFlow or PyTorch model")
        logger.info("Using GradientExplainer for Deep Learning model (detected_type=%s)", model_type)
        return shap.GradientExplainer(model, X_background), None

    def _try_kernel():
        if not hasattr(shap, "KernelExplainer"):
            raise RuntimeError("KernelExplainer not available")
        pc_local = pc_in if pc_in is not None else _make_predictable_callable(model)
        logger.info("Using KernelExplainer for the model (detected_type=%s)", model_type)
        return shap.KernelExplainer(pc_local, X_background), pc_local

    def _try_explainer():
        pc_local = pc_in if pc_in is not None else (_make_predictable_callable(model) if hasattr(model, "predict") else None)
        try:
            return shap.Explainer(pc_local if pc_local is not None else model, X_background), pc_local
        except Exception:
            return shap.Explainer(model, X_background), pc_local

    if et == "auto":
        if model_type in ("xgboost", "lightgbm", "tree", "sklearn"):
            return _try_tree()
        if use_gradient and model_type in ("keras", "tensorflow", "pytorch"):
            return _try_gradient()
        return _try_explainer()

    if et == "tree":
        return _try_tree()
    if et == "deep":
        return _try_deep()
    if et == "gradient":
        return _try_gradient()
    if et == "kernel":
        return _try_kernel()

    raise ValueError(f"Unknown explainer_type: {explainer_type}")


# ------------------------------
# Data preparation
# ------------------------------

def _prepare_X(X: Union[pd.DataFrame, np.ndarray]) -> Tuple[List[str], np.ndarray]:
    """Prepare X and feature_names consistently."""
    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
        X_array = X.values
    else:
        if X is None or getattr(X, "shape", (None,))[0] in (None, 0):
            raise ValueError("Input X has zero rows or is None")
        feature_names = [f"f{i}" for i in range(X.shape[1])]
        X_array = np.asarray(X)
    return feature_names, X_array


def _prepare_background(
    X_array: np.ndarray,
    feature_names: List[str],
    background_size: int,
    sample_seed: int,
    explainer_type: str,
    use_exact_threshold: int,
    approx_threshold: int
) -> Union[pd.DataFrame, np.ndarray]:
    """Prepare background dataset for SHAP explainer."""
    rng = np.random.default_rng(sample_seed)
    total_rows = X_array.shape[0]

    if total_rows <= use_exact_threshold:
        chosen = X_array if X_array.shape[0] <= background_size else X_array[rng.choice(X_array.shape[0], background_size, replace=False)]
    elif total_rows <= approx_threshold:
        chosen = X_array[rng.choice(X_array.shape[0], min(background_size, X_array.shape[0]), replace=False)]
    else:
        chosen = X_array[rng.choice(X_array.shape[0], max(200, background_size), replace=False)]

    try:
        df = pd.DataFrame(chosen, columns=feature_names)
    except Exception:
        df = chosen

    # If using KernelExplainer, summarize background to K samples
    if explainer_type.lower() == "kernel":
        K = background_size
        try:
            # Use SHAP's built-in summarization
            df = shap.sample(df, K, random_state=sample_seed)
            logger.info("Summarized background to %d samples for KernelExplainer", K)
        except Exception as e:
            logger.warning("Failed shap.sample; falling back to random subsample: %s", e)
            df = df.sample(n=K, random_state=sample_seed)

    return df


def _sample_rows_for_shap(
    X_array: np.ndarray, approx_threshold: int, sampling_size: int, rng: np.random.Generator
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Sampling for very large datasets (sampling_size parameter)."""    
    idxs = None
    if X_array.shape[0] > approx_threshold:
        n_to_explain = min(sampling_size, X_array.shape[0])
        idxs = rng.choice(X_array.shape[0], n_to_explain, replace=False)
        X_for_shap = X_array[idxs]
        logger.info("Large dataset: sampling %d rows for SHAP computation (approx).", n_to_explain)
    else:
        X_for_shap = X_array
    return X_for_shap, idxs


# ------------------------------
# SHAP computation
# ------------------------------

def _call_explainer_on_batch(
    explainer: Any, batch: np.ndarray, pred_callable: Optional[callable], background: Union[pd.DataFrame, np.ndarray]
) -> Any:
    """Run explainer on a batch of data."""
    try:
        if callable(explainer):
            return explainer(batch)
    except Exception:
        pass
    if hasattr(explainer, "shap_values"):
        return explainer.shap_values(batch)
    if pred_callable is not None:
        preds = pred_callable(batch)
        base = pred_callable(background).mean(0)
        return np.asarray(preds) - np.asarray(base)
    raise RuntimeError("Unable to call explainer on batch")


def _compute_shap_batches(
    explainer: Any,
    X_for_shap: np.ndarray,
    batch_size: int,
    pred_callable: Optional[callable],
    background: Union[pd.DataFrame, np.ndarray]
) -> List[Tuple[Any, np.ndarray]]:
    """Compute SHAP values in batches."""
    explanations: List[Tuple[Any, np.ndarray]] = []
    for start in range(0, X_for_shap.shape[0], batch_size):
        end = min(start + batch_size, X_for_shap.shape[0])
        batch = X_for_shap[start:end]
        logger.info("Computing SHAP for rows %d-%d", start, end)
        sv = _call_explainer_on_batch(explainer, batch, pred_callable, background)
        explanations.append((sv, batch))
    return explanations


# ------------------------------
# Baseline extraction and normalization
# ------------------------------

def _extract_expected_value_from_creation(explainer: Any) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Initial attempt to get expected value from explainer object."""
    expected_value = getattr(explainer, "expected_value", None)
    if expected_value is None:
        expected_value = getattr(explainer, "expected_values", None)

    if expected_value is not None:
        # If it's a TF EagerTensor or similar, convert to numpy
        try:
            if hasattr(expected_value, "numpy"):
                expected_value = expected_value.numpy()
        except Exception:
            pass

        expected_value_full = np.asarray(expected_value)
        expected_value_meta = float(np.mean(expected_value_full))
        logger.info(
            "Explainer provided expected_value at creation (mean): %s; shape=%s",
            expected_value_meta,
            getattr(expected_value_full, "shape", None),
        )
        return expected_value_full, expected_value_meta

    logger.info("Explainer did not provide expected_value at creation; will defer to batch outputs.")
    return None, None


def _extract_expected_value_from_batches(
    explainer: Any, explanations: List[Tuple[Any, np.ndarray]]
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Extract expected/base values from Explanation batches or explainer attributes."""
    expected_value_full: Optional[np.ndarray] = None
    expected_value_meta: Optional[float] = None

    for sv, _batch in explanations:
        # Explanation object
        if isinstance(sv, shap.Explanation):
            base = getattr(sv, "base_values", getattr(sv, "base_value", None))
            if expected_value_full is None and base is not None:
                if isinstance(base, (np.ndarray, list)):
                    expected_value_full = np.asarray(base)          # full array for plotting
                    expected_value_meta = float(np.mean(base))      # scalar for logs/metadata
                    logger.info("Expected value obtained from first Explanation batch (mean): %s", expected_value_meta)
                else:
                    expected_value_full = np.asarray([base])
                    expected_value_meta = float(base)
                    logger.info("Expected value obtained from first Explanation batch: %s", expected_value_meta)

    # Fallback to explainer attributes if not found in batches
    if expected_value_full is None:
        ev = getattr(explainer, "expected_value", getattr(explainer, "base_value", None))
        if ev is not None:
            expected_value_full = np.asarray(ev) if not isinstance(ev, np.ndarray) else ev
            expected_value_meta = float(np.mean(expected_value_full))

    return expected_value_full, expected_value_meta


def _normalize_expected_value(
    expected_value_full: Optional[np.ndarray],
    n_samples: int,
    n_outputs: int = 1
) -> Tuple[np.ndarray, float]:
    """Normalize expected/base values and guarantee per-sample baseline array for plotting.

    Returns:
      - expected_value_norm: np.ndarray with shape (n_samples,) for single-output
                             or (n_samples, n_outputs) for multi-output
      - expected_value_meta: scalar mean for logging
    """
    if expected_value_full is None:
        logger.warning("No expected/base values found; substituting zeros baseline.")
        expected_value_full = np.zeros(n_outputs)
        expected_value_meta = 0.0
    else:
        expected_value_meta = float(np.mean(expected_value_full))

    # Use n_outputs when normalizing via helper
    expected_value_norm = _normalize_base_values(expected_value_full, n_outputs=n_outputs, n_samples=n_samples)

    # Ensure returned shape is (n_samples,) or (n_samples, n_outputs)
    if not isinstance(expected_value_norm, np.ndarray):        
        if n_outputs == 1:
            expected_value_norm = np.full(n_samples, float(expected_value_norm))
        else:
            expected_value_norm = np.tile(np.asarray(expected_value_norm).reshape(1, -1), (n_samples, 1))
    else:
        # If array, coerce to desired shape
        if n_outputs == 1:
            # want (n_samples,)
            if expected_value_norm.ndim == 2 and expected_value_norm.shape[1] == 1:
                expected_value_norm = expected_value_norm.reshape(-1)
            elif expected_value_norm.ndim == 0:
                expected_value_norm = np.full(n_samples, float(expected_value_norm))
            elif expected_value_norm.ndim == 1 and expected_value_norm.shape[0] == 1:
                expected_value_norm = np.full(n_samples, float(expected_value_norm[0]))
            elif expected_value_norm.ndim == 1 and expected_value_norm.shape[0] == n_samples:
                pass
            else:                
                expected_value_norm = np.full(n_samples, float(np.mean(expected_value_norm)))
        else:
            # want (n_samples, n_outputs)
            if expected_value_norm.ndim == 1 and expected_value_norm.shape[0] == n_outputs:
                expected_value_norm = np.tile(expected_value_norm.reshape(1, -1), (n_samples, 1))
            elif expected_value_norm.ndim == 2 and expected_value_norm.shape != (n_samples, n_outputs):
                expected_value_norm = np.tile(expected_value_norm.reshape(1, -1), (n_samples, 1))

    logger.info(
        "expected_value_norm type=%s, ndim=%s, shape=%s",
        type(expected_value_norm),
        getattr(expected_value_norm, "ndim", None),
        getattr(expected_value_norm, "shape", None),
    )

    return expected_value_norm, expected_value_meta


# ------------------------------
# SHAP values aggregation
# ------------------------------

def _aggregate_shap_values(
    explanations: List[Tuple[Any, np.ndarray]],
    feature_names: List[str]
) -> Union[np.ndarray, List[np.ndarray]]:
    """Normalize/concatenate outputs into shap_values_result."""
    vals_batches: List[np.ndarray] = []

    for sv, _batch in explanations:
        # Explanation object
        if isinstance(sv, shap.Explanation):
            v = np.asarray(sv.values)
            vals_batches.append(v)
            continue

        # List-of-arrays (older APIs)
        if isinstance(sv, list):
            arrs = [np.asarray(x) for x in sv]
            try:
                stacked = np.stack(arrs, axis=1)
            except Exception:
                stacked = np.stack(arrs, axis=0).transpose(1, 0, 2)
            vals_batches.append(stacked)
            continue

        # Raw ndarray
        arr = np.asarray(sv)
        vals_batches.append(arr)

    if len(vals_batches) == 0:
        raise RuntimeError("No SHAP outputs produced by explainer.")

    first = vals_batches[0]
    # Single-output: (n_batch, n_features)
    if first.ndim == 2:
        shap_values_result = np.concatenate(vals_batches, axis=0)  # (n_total, n_features)
        return shap_values_result

    # Multi-output: either (n_batch, n_features, n_outputs) or (n_batch, n_outputs, n_features)
    if first.ndim == 3:
        b0, s1, s2 = first.shape
        if s1 == len(feature_names):            
            batches_transposed = [b.transpose(0, 2, 1) for b in vals_batches]
        elif s2 == len(feature_names):
            batches_transposed = vals_batches
        else:
            raise RuntimeError(f"Cannot infer axis order for SHAP batches: first batch shape={first.shape} vs features={len(feature_names)}")

        concat = np.concatenate(batches_transposed, axis=0)  # (n_total, n_outputs, n_features)
        n_outputs = concat.shape[1]
        return [concat[:, c, :] for c in range(n_outputs)]

    raise RuntimeError(f"Unhandled shap batch ndim={first.ndim}")


# ------------------------------
# Artifact management
# ------------------------------

def _save_shap_outputs(
    shap_values_result: Union[np.ndarray, List[np.ndarray]],
    save_dir: str
) -> List[str]:
    """Save numpy SHAP outputs."""
    shap_saved_paths: List[str] = []
    if isinstance(shap_values_result, list):
        class_paths = []
        for i, arr in enumerate(shap_values_result):
            p = os.path.join(save_dir, f"shap_values_class_{i}.npy")
            np.save(p, arr)
            class_paths.append(p)
        json_path = os.path.join(save_dir, "shap_values_class_paths.json")
        with open(json_path, "w") as f:
            json.dump(class_paths, f)
        shap_saved_paths = class_paths
    else:
        p = os.path.join(save_dir, "shap_values.npy")
        np.save(p, shap_values_result)
        shap_saved_paths = [p]
    return shap_saved_paths


def _save_expected_value(
    expected_value_norm: np.ndarray,
    expected_value_meta: float,
    save_dir: str
) -> str:
    """Save expected_value array; if save fails, write meta scalar."""
    expected_path = os.path.join(save_dir, "shap_expected_value.npy")
    try:
        np.save(expected_path, expected_value_norm)
    except Exception:
        with open(os.path.join(save_dir, "shap_expected_value_meta.json"), "w") as f:
            json.dump(expected_value_meta, f)
    return expected_path


def _save_idxs_if_sampling(idxs: Optional[np.ndarray], save_dir: str) -> None:
    """Save idxs if sampling was performed."""
    if idxs is not None:
        np.save(os.path.join(save_dir, "shap_idxs.npy"), np.asarray(idxs))


def _save_metadata(
    feature_names: List[str],
    shap_values_result: Union[np.ndarray, List[np.ndarray]],
    shap_saved_paths: List[str],
    expected_path: str,
    detected_type: str,
    explainer_type: str,
    save_dir: str
) -> str:
    """Save metadata schema (documented and consistent)."""
    meta = {
        "feature_names": feature_names,
        "n_rows_explained": int(shap_values_result[0].shape[0]) if isinstance(shap_values_result, list) else int(shap_values_result.shape[0]),
        "n_features": len(feature_names),
        "expected_value_saved": os.path.basename(expected_path),
        "shap_saved_paths": [os.path.basename(p) for p in shap_saved_paths],
        "detected_type": detected_type,
        "explainer_type": explainer_type,
    }
    meta_path = os.path.join(save_dir, "shap_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved SHAP artifacts to %s and metadata to %s", shap_saved_paths, meta_path)
    return meta_path


# ------------------------------
# MLflow logging
# ------------------------------

def _resolve_run_id_and_tracking_uri(xai: Dict[str, Any]) -> Optional[str]:
    """Resolve MLflow tracking URI and target run id."""
    tracking_uri = xai.get("mlflow_tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    target_run_id = xai.get("run_id")
    if not target_run_id and mlflow.active_run() is not None:
        active_run_id = mlflow.active_run().info.run_id
        logger.info("Using active run_id=%s for artifact logging", active_run_id)
        target_run_id = active_run_id
    return target_run_id


def _log_to_mlflow(
    explainer: Any,
    shap_saved_paths: List[str],
    meta_path: str,
    target_run_id: Optional[str]
) -> None:
    """Attach SHAP explainer and artifacts to MLflow run."""
    if not target_run_id:
        logger.info("No target run_id available or mlflow_log_artifacts disabled; artifacts remain on disk.")
        return

    client = MlflowClient()
    try:
        logger.info("Uploading SHAP explainer and artifacts to MLflow run %s", target_run_id)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Only attempt to save if explainer supports it
            if hasattr(explainer, "save") and not isinstance(explainer, shap.GradientExplainer):
                expl_file = os.path.join(tmpdir, "explainer.shap")
                with open(expl_file, "wb") as f:
                    explainer.save(f, model_saver=False)
                client.log_artifact(run_id=target_run_id,
                                    local_path=os.path.abspath(expl_file),
                                    artifact_path="shap_explainer")
            else:
                logger.info("Explainer type %s does not support .save(); skipping explainer serialization",
                            type(explainer).__name__)

            for pth in shap_saved_paths:
                try:
                    client.log_artifact(run_id=target_run_id, local_path=os.path.abspath(pth), artifact_path="shap")
                except Exception as e:
                    logger.warning("Failed to log artifact %s to run %s: %s", pth, target_run_id, e)

            if meta_path and os.path.exists(meta_path):
                try:
                    client.log_artifact(run_id=target_run_id, local_path=os.path.abspath(meta_path), artifact_path="shap")
                except Exception as e:
                    logger.warning("Failed to log metadata %s to run %s: %s", meta_path, target_run_id, e)
        logger.info("Successfully uploaded SHAP artifacts to run %s", target_run_id)
    except Exception:
        logger.exception("Failed to upload SHAP artifacts to run %s", target_run_id)


# ------------------------------
# Wrapper node
# ------------------------------

def explainability_node(
    X: Union[pd.DataFrame, np.ndarray],
    y: Optional[Union[pd.Series, np.ndarray]],
    model: Any,
    params: Dict[str, Any],
    catalog: Optional[Any] = None,
    _trigger: Optional[bool] = None
) -> Dict[str, Any]:
    """Kedro node: orchestrates SHAP explainability, saving, and MLflow logging."""
    if _trigger is False:
        return {}

    params = {} if params is None else params
    xai = params.get("xai", params)

    logger.debug("explainability_node inputs types: model=%s, X=%s, params=%s, catalog=%s, _trigger=%s",
                 type(model), type(X), type(params), type(catalog), type(_trigger))

    # Parameters
    explainer_type = xai.get("explainer_type", xai.get("explainer", "auto"))
    gpu_enabled = bool(xai.get("gpu", False))
    save_dir = xai.get("save_dir", xai.get("results_dir", "shap_results"))
    background_size = int(xai.get("background_size", 500))
    sampling_size = int(xai.get("sampling_size", 5000))
    batch_size = int(xai.get("batch_size", 10000))
    sample_seed = int(xai.get("sample_seed", 42))
    use_exact_threshold = int(xai.get("use_exact_threshold", 1000))
    approx_threshold = int(xai.get("approx_threshold", 50000))
    mlflow_log_artifacts = bool(xai.get("mlflow_log_artifacts", True))

    os.makedirs(save_dir, exist_ok=True)
    logger.info("Explainability node started. save_dir=%s", save_dir)

    # Prepare X
    feature_names, X_array = _prepare_X(X)
    total_rows = X_array.shape[0]
    logger.info("Dataset size: %d rows", total_rows)
    
    # Resolve MLflow run id early
    target_run_id = _resolve_run_id_and_tracking_uri(xai)

    # --- Intrinsically explainable models shortcut ---
    intrinsic_paths, intrinsic_meta = _handle_intrinsically_explainable_model(model, feature_names, save_dir, X_array)
    if intrinsic_paths and mlflow_log_artifacts:
        _log_intrinsic_to_mlflow(intrinsic_paths, intrinsic_meta, target_run_id)

    # Model detection
    detected_type = _detect_model_type(model)
    logger.info("Detected model type: %s", detected_type)

    # Detect potentially unsupported activations (Keras)
    use_gradient = False
    if detected_type == "keras":
        try:
            for layer in getattr(model, "layers", []) or []:
                act = getattr(layer, "activation", None)
                if act is None:
                    continue
                name = getattr(act, "__name__", "")
                if name in ("gelu", "swish", "selu", "softplus", "<lambda>"):
                    use_gradient = True
                    logger.warning("Detected potentially unsupported activation: %s", name)
                    break
        except Exception:
            pass

    rng = np.random.default_rng(sample_seed)
    # Background selection (+ Kernel summarization)
    chosen_background_df = _prepare_background(
        X_array=X_array,
        feature_names=feature_names,
        background_size=background_size,
        sample_seed=sample_seed,
        explainer_type=explainer_type,
        use_exact_threshold=use_exact_threshold,
        approx_threshold=approx_threshold
    )

    # Prediction callable (for Kernel / Explainer backend selection)
    pred_callable = _make_predictable_callable(model) if hasattr(model, "predict") else None

    if pred_callable is not None:
        bg = chosen_background_df.values if hasattr(chosen_background_df, "values") else np.asarray(chosen_background_df)
        try:
            bg_preds = np.asarray(pred_callable(bg))
            logger.info("Background preds mean=%s, shape=%s", float(np.mean(bg_preds)), bg_preds.shape)
        except Exception as e:
            logger.warning("Could not compute background preds for debug: %s", e)

    # Create explainer
    try:
        explainer, pred_callable = _choose_explainer_by_type(
            explainer_type=explainer_type,
            model=model,
            model_type=detected_type,
            X_background=chosen_background_df,
            pred_callable=pred_callable,
            gpu_enabled=gpu_enabled,
            use_gradient=use_gradient
        )
        logger.info("Created explainer type=%s (detected_type=%s)", explainer_type, detected_type)
        # Initial expected value from explainer (if any)
        expected_value_full, expected_value_meta = _extract_expected_value_from_creation(explainer)
    except Exception as e:
        logger.exception("Explainer creation failed for type=%s: %s", explainer_type, e)
        raise
    
    logger.info("Explainer class: %s", type(explainer).__name__)
    ev_attr = getattr(explainer, "expected_value", getattr(explainer, "expected_values", None))
    logger.info("Explainer.expected_value attr: type=%s, repr=%s", type(ev_attr).__name__, str(ev_attr)[:200])


    # Sampling rows for SHAP
    X_for_shap, idxs = _sample_rows_for_shap(
        X_array=X_array,
        approx_threshold=approx_threshold,
        sampling_size=sampling_size,
        rng=rng
    )

    # Compute SHAP per batch
    explanations = _compute_shap_batches(
        explainer=explainer,
        X_for_shap=X_for_shap,
        batch_size=batch_size,
        pred_callable=pred_callable,
        background=chosen_background_df
    )

    # If expected value was not obtained at creation, extract from batches/explainer
    if expected_value_full is None:
        ev_full_b, ev_meta_b = _extract_expected_value_from_batches(explainer, explanations)
        expected_value_full = ev_full_b
        expected_value_meta = ev_meta_b

    # Aggregate SHAP values into final arrays
    shap_values_result = _aggregate_shap_values(explanations, feature_names)
    
    # Infer number of outputs (1 for single-output, else number of classes/outputs)
    if isinstance(shap_values_result, list):
        n_outputs = len(shap_values_result)
    else:
        n_outputs = 1

    # Normalize expected value and ensure per-sample baseline array (respect outputs)
    expected_value_norm, expected_value_meta = _normalize_expected_value(
        expected_value_full,
        n_samples=X_for_shap.shape[0],
        n_outputs=n_outputs
    )

    # Save numpy SHAP outputs
    shap_saved_paths = _save_shap_outputs(shap_values_result, save_dir)

    # Save expected_value
    expected_path = _save_expected_value(expected_value_norm, expected_value_meta, save_dir)

    # Save idxs if sampling
    _save_idxs_if_sampling(idxs, save_dir)

    # Save metadata (documented and consistent)
    meta_path = _save_metadata(
        feature_names=feature_names,
        shap_values_result=shap_values_result,
        shap_saved_paths=shap_saved_paths,
        expected_path=expected_path,
        detected_type=detected_type,
        explainer_type=explainer_type,
        save_dir=save_dir
    )

    # MLflow logging (attach to provided run_id if any)
    target_run_id = _resolve_run_id_and_tracking_uri(xai)
    if target_run_id and mlflow_log_artifacts:
        _log_to_mlflow(
            explainer=explainer,
            shap_saved_paths=shap_saved_paths,
            meta_path=meta_path,
            target_run_id=target_run_id
        )
    else:
        logger.info("No target run_id available or mlflow_log_artifacts disabled; artifacts remain on disk at %s", save_dir)

    return {
        "shap_paths": shap_saved_paths,
        "metadata_path": meta_path,
        "expected_path": expected_path,
        "intrinsic_paths": intrinsic_paths,
        "intrinsic_metadata": intrinsic_meta,
    }



