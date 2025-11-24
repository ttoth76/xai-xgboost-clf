# shap_utils.py
import numpy as np
import shap
import logging
import re
import mlflow

logger = logging.getLogger(__name__)

def get_active_run_info(run_id: str | None = None,
                        run_name: str | None = None) -> tuple[str, str]:
    """
    Resolve run_id and run_name. If run_id is None/null, try mlflow.active_run().
    """
    # If run_id is explicitly provided and not null, use it
    if run_id and run_id != "null":
        safe_run_id = run_id
    else:
        active = mlflow.active_run()
        safe_run_id = active.info.run_id if active else "no_runid"

    # Resolve run_name
    if run_name:
        safe_run_name = run_name
    else:
        active = mlflow.active_run()
        if active:
            safe_run_name = active.data.tags.get("mlflow.runName", "no_runname")
        else:
            safe_run_name = "no_runname"

    # sanitize run_name
    safe_run_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(safe_run_name))
    return safe_run_id, safe_run_name


def make_artifact_filename(base_name: str,
                           run_id: str | None = None,
                           run_name: str | None = None,
                           ext: str = "png") -> str:
    """
    Build a unique artifact filename including MLflow run_id and run_name.
    """
    safe_run_id, safe_run_name = get_active_run_info(run_id, run_name)
    return f"{base_name}_{safe_run_id}_{safe_run_name}.{ext}"



def _normalize_base_values(expected_value, n_outputs: int = 1, n_samples: int | None = None):
    """
    Normalize expected_value into one of:
      - None
      - scalar for single-output
      - 1-D numpy array of length n_outputs for multi-output
      - 1-D numpy array of length 1 for single-output (converted to scalar later)
      - 1-D numpy array of length n_samples for per-sample baselines
    """
    if expected_value is None:
        return None

    try:
        base = np.asarray(expected_value)
    except Exception:
        base = np.array(expected_value, dtype=object)

    if base.ndim == 0:
        return base.item()

    if base.ndim == 1:
        if base.size == n_outputs:
            return base
        if base.size == 1:
            return base.item()

    if n_samples is not None and base.ndim == 2 and base.shape[0] == n_samples and base.shape[1] == 1:
        return base.squeeze(axis=1)

    if base.ndim == 2 and base.shape[1] == n_outputs:
        return base

    flat = base.ravel()
    if flat.size == n_outputs:
        return flat
    if flat.size == 1:
        return flat.item()
    return flat


def make_explanation(values, base_values, data_row, feature_names):
    """
    Build a shap.Explanation object.
    """
    vals = np.asarray(values)
    if vals.ndim == 2:
        n_outputs = 1
    elif vals.ndim == 3:
        n_outputs = vals.shape[1]
    else:
        raise RuntimeError(f"Unsupported values ndim={vals.ndim} for Explanation")

    base = _normalize_base_values(base_values, n_outputs=n_outputs)

    if n_outputs == 1 and isinstance(base, np.ndarray) and base.size == 1:
        base = base.item()

    data_arg = None
    try:
        if data_row is not None:
            darr = np.asarray(data_row)
            if darr.ndim == 1 and vals.shape[0] == 1:
                data_arg = darr.reshape(1, -1)
            else:
                data_arg = darr
    except Exception:
        data_arg = None

    try:
        return shap.Explanation(values=vals, base_values=base,
                                data=data_arg, feature_names=feature_names)
    except Exception as exc:
        logger.debug("shap.Explanation(...) failed: %s; retrying without data/feature_names", exc)
        return shap.Explanation(values=vals, base_values=base)
