import os, json, logging
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple
from mlflow import active_run
from mlflow.tracking import MlflowClient

from .xai_utils import _normalize_base_values, make_explanation, make_artifact_filename

logger = logging.getLogger(__name__)
plt.ioff()


def _load_shap_artifacts(save_dir: str) -> Tuple[Any, Any, List[str], Any, Dict[str, Any]]:
    """
    Load SHAP artifacts produced by the explainability node.

    Returns:
      - shap_values_result: np.ndarray (n_samples, n_features) or List[np.ndarray] for multiclass
      - expected_value: scalar, 1-D, or per-sample baseline array (shape varies)
      - feature_names: list[str]
      - idxs: Optional[np.ndarray] sampling indices
      - meta: dict metadata
    """
    meta_path = os.path.join(save_dir, "shap_metadata.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing metadata: {meta_path}")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    shap_paths = [os.path.join(save_dir, p) for p in meta.get("shap_saved_paths", [])]
    shap_values = []
    for p in shap_paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        shap_values.append(np.load(p))
    shap_values_result = shap_values[0] if len(shap_values) == 1 else shap_values

    expected_path = os.path.join(save_dir, meta.get("expected_value_saved", "shap_expected_value.npy"))
    expected_value = None
    if os.path.exists(expected_path):
        try:
            expected_value = np.load(expected_path, allow_pickle=True)
        except Exception:
            with open(expected_path, "r") as f:
                expected_value = json.load(f)

    idxs_path = os.path.join(save_dir, "shap_idxs.npy")
    idxs = np.load(idxs_path) if os.path.exists(idxs_path) else None

    feature_names = meta["feature_names"]
    return shap_values_result, expected_value, feature_names, idxs, meta


def _load_intrinsic_artifacts(save_dir: str) -> Tuple[Any, Dict[str, Any]]:
    """Load intrinsic artifacts only."""
    intrinsic_meta_path = os.path.join(save_dir, "intrinsic_metadata.json")
    if not os.path.exists(intrinsic_meta_path):
        return None, None
    with open(intrinsic_meta_path, "r") as f:
        meta = json.load(f)
    intrinsic_path = os.path.join(save_dir, meta["intrinsic_importances_saved"])
    importance_array = np.load(intrinsic_path)
    return importance_array, meta


def _select_class(shap_values_result: Any, expected_value: Any, plot_class_index: int) -> Tuple[np.ndarray, Any]:
    """
    Select class to plot for multiclass artifacts; otherwise pass through single-output.
    """
    if isinstance(shap_values_result, list):
        if plot_class_index < 0 or plot_class_index >= len(shap_values_result):
            logger.warning("plot_class_index out of range; defaulting to 0")
            plot_class_index = 0
        shap_to_plot = np.asarray(shap_values_result[plot_class_index])
        if isinstance(expected_value, (list, tuple, np.ndarray)):
            expected_for_plot = expected_value[plot_class_index]
        else:
            expected_for_plot = expected_value
    else:
        shap_to_plot = np.asarray(shap_values_result)
        expected_for_plot = expected_value
    return shap_to_plot, expected_for_plot


def _resolve_input_dataframe(save_dir: str, n_samples: int, feature_names: List[str]) -> pd.DataFrame:
    """
    Resolve the input dataframe for plotting. If not found on disk, create a zero-filled placeholder.
    """
    X_path = os.path.join(save_dir, "X_for_shap_input.csv")
    if os.path.exists(X_path):
        try:
            df = pd.read_csv(X_path)
            if list(df.columns) != feature_names:
                logger.warning("Loaded X_for_shap_input.csv column mismatch; coercing to expected feature_names.")
                df = df.loc[:, df.columns[:len(feature_names)]]
                df.columns = feature_names
            return df
        except Exception as e:
            logger.warning("Failed to load X_for_shap_input.csv: %s; using zero-filled DF.", e)
    return pd.DataFrame(np.zeros((n_samples, len(feature_names))), columns=feature_names)


def _generate_plots_from_artifacts(
    save_dir: str,
    plot_types: list = ["summary", "bar", "waterfall", "force", "decision"],
    max_display: int = 20,
    waterfall_n_samples: int = 5,
    plot_class_index: int = 0,
    run_id: str | None = None,
    run_name: str | None = None,
) -> Dict[str, Any]:
    """
    Load SHAP artifacts and generate requested plots.
    Supported plot_types: "summary", "bar", "waterfall", "force", "decision"
    """
    shap_values_result, expected_value, feature_names, idxs, shap_meta = _load_shap_artifacts(save_dir)
    intrinsic_importances, intrinsic_meta = _load_intrinsic_artifacts(save_dir)  

    plot_paths: Dict[str, Any] = {}

#  # Intrinsic bar plot
#     if intrinsic_importances is not None:
#         bp = os.path.join(save_dir, make_artifact_filename("intrinsic_bar", run_id, run_name, "png"))
#         plt.figure(figsize=(8, 6))
#         plt.barh(feature_names, intrinsic_importances, color="tab:blue")
#         plt.xlabel("Coefficient / Importance")
#         plt.title("Intrinsic Feature Importances")
#         plt.tight_layout()
#         plt.savefig(bp, dpi=150, bbox_inches="tight")
#         plt.close()
#         plot_paths["intrinsic_bar"] = bp

    # Intrinsic bar plot
    if intrinsic_importances is not None:
        # Parameters you can tweak
        top_k = min(30, len(feature_names))   # show at most 30 features
        label_wrap_width = 30                 # wrap long feature names
        value_fmt = "{:.3g}"                  # annotation format

        # Sort by absolute importance and take top_k
        idx_order = np.argsort(-np.abs(intrinsic_importances))
        top_idx = idx_order[:top_k]
        top_vals = intrinsic_importances[top_idx]
        top_names = [feature_names[i] for i in top_idx]

        # Wrap long names for readability
        import textwrap
        top_names_wrapped = [textwrap.fill(n, width=label_wrap_width) for n in top_names]

        # Dynamic figure height so labels don't overlap
        height_per_row = 0.35
        fig_h = max(4, height_per_row * top_k + 1.5)
        fig_w = 10
        plt.figure(figsize=(fig_w, fig_h))

        # Color positives/negatives differently
        colors = ["tab:green" if v >= 0 else "tab:red" for v in top_vals]

        y_pos = np.arange(len(top_vals))
        bars = plt.barh(y_pos, top_vals, color=colors, edgecolor="k", alpha=0.9)

        # Invert y so largest is on top
        plt.gca().invert_yaxis()

        # Labels and title
        plt.yticks(y_pos, top_names_wrapped, fontsize=10)
        plt.xlabel("Coefficient / Importance", fontsize=11)
        plt.title("Intrinsic Feature Importances", fontsize=12)

        # Annotate bar values at the end of each bar
        for i, b in enumerate(bars):
            val = top_vals[i]
            x = b.get_width()
            # place annotation slightly outside the bar
            offset = 0.01 * (np.max(np.abs(top_vals)) if np.max(np.abs(top_vals)) != 0 else 1.0)
            ha = "left" if val >= 0 else "right"
            xpos = x + offset if val >= 0 else x - offset
            plt.text(xpos, b.get_y() + b.get_height() / 2, value_fmt.format(val),
                    va="center", ha=ha, fontsize=9, color="black")

        # Grid, layout and save
        plt.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        bp = os.path.join(save_dir, make_artifact_filename("intrinsic_bar", run_id, run_name, "png"))
        plt.savefig(bp, dpi=150, bbox_inches="tight")
        plt.close()
        plot_paths["intrinsic_bar"] = bp

    
    # --- SHAP plotting logic ---
    shap_to_plot, expected_for_plot = _select_class(shap_values_result, expected_value, plot_class_index)
    
    # Infer n_outputs for normalization in plots (1 for single-output, else number of outputs)
    n_outputs = len(shap_values_result) if isinstance(shap_values_result, list) else 1
    
    # Ensure expected_for_plot is a per-sample numpy array (shape (n_samples,) or (n_samples, n_outputs))
    expected_for_plot_norm = _normalize_base_values(expected_for_plot, n_outputs=n_outputs, n_samples=shap_to_plot.shape[0])
    
    # _normalize_base_values should return an array; if not, coerce here:
    if not isinstance(expected_for_plot_norm, np.ndarray):
        expected_for_plot_norm = np.full((shap_to_plot.shape[0],) if n_outputs == 1 else (shap_to_plot.shape[0], n_outputs), float(expected_for_plot_norm))
    expected_for_plot = expected_for_plot_norm

    # validations
    if shap_to_plot.ndim != 2:
        raise RuntimeError(f"shap_to_plot must be 2D (n_samples, n_features); got {shap_to_plot.shape}")
    if shap_to_plot.shape[1] != len(feature_names):
        raise RuntimeError(f"feature count mismatch: shap {shap_to_plot.shape[1]} vs feature_names {len(feature_names)}")

    # Resolve input data for plots
    data_for_plot_df = _resolve_input_dataframe(save_dir, shap_to_plot.shape[0], feature_names)

    # SUMMARY
    if "summary" in plot_types:        
        sp = os.path.join(save_dir, make_artifact_filename("shap_summary", run_id, run_name, "png"))
        plt.figure(figsize=(8, 6))
        rng = np.random.default_rng(42)
        shap.summary_plot(shap_to_plot, data_for_plot_df, feature_names=feature_names, show=False, max_display=max_display, rng=rng)
        plt.tight_layout()
        plt.savefig(sp, dpi=150, bbox_inches="tight")
        plt.close()
        plot_paths["summary"] = sp

    # BAR
    if "bar" in plot_types:        
        bp = os.path.join(save_dir, make_artifact_filename("shap_bar", run_id, run_name, "png"))
        plt.figure(figsize=(8, 6))
        try:
            expl = make_explanation(shap_to_plot, expected_for_plot, data_for_plot_df.values, feature_names)
            shap.plots.bar(expl, max_display=max_display, show=False)
        except Exception as e:
            logger.warning("shap.plots.bar failed: %s; attempting fallback", e)
            try:
                expl_fallback = make_explanation(np.asarray(shap_to_plot), expected_for_plot, data_for_plot_df.values, feature_names)
                shap.plots.bar(expl_fallback, max_display=max_display, show=False)
            except Exception as e2:
                logger.exception("shap.plots.bar fallback failed: %s", e2)
                plt.close()
                raise
        plt.tight_layout()
        plt.savefig(bp, dpi=150, bbox_inches="tight")
        plt.close()
        plot_paths["bar"] = bp

    # WATERFALL
    if "waterfall" in plot_types:
        wf_paths: List[str] = []
        n_samples = min(waterfall_n_samples, shap_to_plot.shape[0])        
        normalized_base = _normalize_base_values(expected_for_plot, n_outputs=n_outputs, n_samples=shap_to_plot.shape[0])


        for i in range(n_samples):            
            wp = os.path.join(save_dir, make_artifact_filename(f"shap_waterfall_{i}", run_id, run_name, "png"))
            row = data_for_plot_df.iloc[i].values
            single_vals = np.asarray(shap_to_plot[i]).squeeze()
            base_for_sample = normalized_base[i] if isinstance(normalized_base, np.ndarray) else normalized_base

            success = False
            try:
                exp = shap.Explanation(values=single_vals, base_values=base_for_sample, data=row, feature_names=feature_names)
                shap.plots.waterfall(exp, max_display=max_display, show=False)
                success = True
            except Exception as e:
                logger.debug("modern waterfall failed for sample %d: %s", i, e)
                # Manual fallback
                try:
                    vals = np.asarray(single_vals).astype(float)
                    idx_order = np.argsort(-np.abs(vals))
                    sorted_vals = vals[idx_order]
                    sorted_names = [feature_names[j] for j in idx_order]

                    baseline = float(base_for_sample) if base_for_sample is not None else 0.0
                    cum = baseline
                    left, widths, colors = [], [], []
                    for v in sorted_vals:
                        left.append(cum)
                        widths.append(v)
                        colors.append("tab:green" if v >= 0 else "tab:red")
                        cum += v

                    y = np.arange(len(sorted_vals))
                    plt.figure(figsize=(10, 6))
                    plt.barh(y, widths, left=left, color=colors, align="center")
                    plt.yticks(y, sorted_names)
                    plt.xlabel("Contribution")
                    plt.title(f"Waterfall (sample {i}) — baseline {baseline:.4g} -> output {cum:.4g}")
                    plt.gca().invert_yaxis()
                    success = True
                except Exception as e2:
                    logger.warning("manual waterfall failed for sample %d: %s", i, e2)
                    plt.close()
                    continue

            if success:
                plt.tight_layout()
                plt.savefig(wp, dpi=150, bbox_inches="tight")
                plt.close()
                wf_paths.append(wp)

        plot_paths["waterfall"] = wf_paths

    # FORCE (per-sample force plots; saved as HTML)
    if "force" in plot_types:
        fp_paths: List[str] = []
        n_samples = min(waterfall_n_samples, shap_to_plot.shape[0])        
        normalized_base = _normalize_base_values(expected_for_plot, n_outputs=n_outputs, n_samples=shap_to_plot.shape[0])


        for i in range(n_samples):
            base_for_sample = normalized_base[i] if isinstance(normalized_base, np.ndarray) else normalized_base
            if base_for_sample is None:
                logger.warning("Base value is None for sample %d; substituting 0.0", i)
                base_for_sample = 0.0
            single_vals = np.asarray(shap_to_plot[i]).astype(float)
            row = data_for_plot_df.iloc[i].values

            try:
                exp = make_explanation(single_vals.reshape(1, -1), base_for_sample, row, feature_names)                
                html_path = os.path.join(save_dir, make_artifact_filename(f"shap_force_{i}", run_id, run_name, "html"))
                force_plot = shap.plots.force(exp, matplotlib=False)
                shap.save_html(html_path, force_plot)
                fp_paths.append(html_path)
            except Exception as e:
                logger.warning("Failed force plot for sample %d: %s", i, e)
                continue

        plot_paths["force"] = fp_paths

    # DECISION plot
    if "decision" in plot_types:        
        dp = os.path.join(save_dir, make_artifact_filename("shap_decision", run_id, run_name, "png"))
        plt.figure(figsize=(10, 6))
        try:            
            exp = make_explanation(shap_to_plot, expected_for_plot, data_for_plot_df.values, feature_names)
            shap.plots.decision(exp, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(dp, dpi=150, bbox_inches="tight")
            plot_paths["decision"] = dp
        except Exception as e_mod:
            logger.debug("Modern decision plot failed: %s; trying legacy decision_plot.", e_mod)
            plt.close()
            # Legacy API: shap.decision_plot(base_value, shap_values, ...)
        try:
            normalized_base_all = _normalize_base_values(
                expected_for_plot,
                n_outputs=1,
                n_samples=shap_to_plot.shape[0]
            )

            # Ensure we have a scalar baseline for legacy decision_plot
            if normalized_base_all is None:
                logger.warning("Decision plot baseline is None; substituting 0.0")
                base_for_decision = 0.0
            elif isinstance(normalized_base_all, np.ndarray):
                if normalized_base_all.ndim == 2:
                    # multi-output per-sample: reduce to mean across samples and outputs
                    base_for_decision = float(np.mean(normalized_base_all))
                elif normalized_base_all.size == 0:
                    base_for_decision = 0.0
                else:
                    base_for_decision = float(np.mean(normalized_base_all))
            else:
                base_for_decision = float(normalized_base_all)

            plt.figure(figsize=(10, 6))
            shap.decision_plot(
                base_for_decision,
                shap_to_plot,
                feature_names=feature_names,
                show=False,
                ignore_warnings=True
            )
            plt.tight_layout()
            plt.savefig(dp, dpi=150, bbox_inches="tight")
            plot_paths["decision"] = dp
        except Exception as e_leg:
            logger.warning("Failed decision plot (legacy): %s", e_leg)
        finally:
            plt.close()

    return plot_paths


def plot_shap_from_results(shap_results: Dict[str, Any], xai: Dict[str, Any]) -> Dict[str, Any]:
    """
    Kedro node wrapper that calls generate_plots_from_artifacts using xai params.
    Returns a dict of produced plot paths.
    """
    save_dir = xai.get("save_dir", "data/06_shap_results")
    plot_types = xai.get("plot_types", ["summary", "bar", "waterfall", "force", "decision"])
    max_display = int(xai.get("max_display", 20))
    waterfall_n_samples = int(xai.get("waterfall_n_samples", 5))
    plot_class_index = int(xai.get("plot_class_index", 0))
 
    # --- Resolve run_id/run_name ---
    run_id = xai.get("run_id")
    run_name = xai.get("run_name")

    if run_id in (None, "null"):
        active = active_run()
        if active:
            run_id = active.info.run_id
            run_name = active.data.tags.get("mlflow.runName", "no_runname")

    plot_paths = _generate_plots_from_artifacts(
        save_dir=save_dir,
        plot_types=plot_types,
        max_display=max_display,
        waterfall_n_samples=waterfall_n_samples,
        plot_class_index=plot_class_index,
        run_id=run_id,
        run_name=run_name,
    )

    logger.info("Generated SHAP plots: %s", plot_paths)
    
    # Log plots to MLflow if enabled
    if run_id and xai.get("mlflow_log_artifacts", True):
        client = MlflowClient()
        for path in plot_paths.values():
            paths = path if isinstance(path, list) else [path]
            for p in paths:
                if os.path.exists(p):
                    client.log_artifact(run_id=run_id,
                                        local_path=os.path.abspath(p),
                                        artifact_path="shap_plots")
        logger.info("Uploaded SHAP plots to MLflow run %s", run_id)
    else:
        logger.info("No MLflow run_id available; plots remain on disk.")   
    
    
    return plot_paths
