# src/xai/pipelines/model_explanation/pipeline.py
from kedro.pipeline import Pipeline, node
from .nodes import explainability_node
from .xai_plots import plot_shap_from_results

def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline([
        node(
            func=explainability_node,
            inputs=["X_test", "y_test", "trained_model", "params:xai", "params:xai_trigger"],
            outputs="shap_results",   # dictionary output, pickled for later use
            name="explain_model_node",
        ),
        node(
            func=plot_shap_from_results,
            inputs=["shap_results", "params:xai"], # load shap results from previous node and use it to plot
            outputs="shap_plots",     
            name="plot_shap_node",
        ),
    ])

