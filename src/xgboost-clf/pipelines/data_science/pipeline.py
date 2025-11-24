from kedro.pipeline import Pipeline, node, pipeline
from .nodes import compute_scale_pos_weight, create_hyperparameter_grid, xgb_training_node, xgb_predictions_node

def create_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(
            func=compute_scale_pos_weight,
            inputs="y_train",
            outputs="scale_pos_weight",
            name="compute_scale_pos_weight_node",
        ),
        node(
            func=create_hyperparameter_grid,
            inputs="params:hyper_parameters",  # All model hyperparameters come from parameters.yml
            outputs="param_grid",
            name="create_hyperparameter_grid_node",
        ),
        node(
            func=xgb_training_node,
            inputs=[
                "X_train",
                "X_test",
                "y_train",
                "y_test",
                "params:model",
                "param_grid",
                "scale_pos_weight"
            ],
            outputs=[
                "trained_model",
                "final_xgb_model",
                "xgb_feature_importance_json",
                "xgb_feature_importance_png",
                "train_auc",
                "test_auc",
                "optimal_threshold",
                "xgb_model_obj"
            ],
            name="xgb_training_node",
        ),
        node(
            func=xgb_predictions_node,
            inputs=[
                "encoded_df",
                "X_test",
                "y_test",
                "final_xgb_model",
                "xgb_model_obj"  # pass the XGBoostModeling instance if needed                
            ],
            outputs="xgb_test_predictions",
            name="xgb_predictions_node",
        )        
    ])
