# src/xgboost-clf/pipelines/data_processing/pipeline.py

from kedro.pipeline import Pipeline, node
from .nodes import impute_and_combine_arff_datasets, validate_missing_values, validate_outliers, plot_correlation_matrix, analyze_class_distribution, encode_class_label, split_features_and_target, split_train_test

def create_pipeline(**kwargs):
    return Pipeline(
        [
            node(
                func=impute_and_combine_arff_datasets,
                inputs=dict(
                    arff_dict="raw_arff",             # from catalog
                    years="params:data.years",        # from parameters.yml
                ),
                outputs="combined_raw_df",
                name="impute_and_combine_arff_datasets_node",
            ),
            node(
                func=validate_missing_values,
                inputs="combined_raw_df",
                outputs=None,  # No output needed, just prints validation
                name="validate_missing_values_node"
            ),
            node(
                func=validate_outliers,
                inputs=dict(
                   df="combined_raw_df",
                   output_path="params:outlier_plot_path"  
                ),
                outputs=None,
                name="validate_outliers_node"
            ),
            node(
                func=plot_correlation_matrix,
                inputs=dict(
                   df="combined_raw_df",
                   output_path="params:correlation_analysis_path"  
                ),
                outputs=None,
                name="plot_correlation_matrix_node"
            ),
            node(
                func=encode_class_label,
                inputs="combined_raw_df",
                outputs="encoded_df",
                name="encode_class_label_node",
            ),

            node(
                func=analyze_class_distribution,
                inputs="encoded_df",
                outputs=None,
                name="analyze_class_distribution_node",
            ),
            node(
                func=split_features_and_target,
                inputs="encoded_df",
                outputs=["X_df", "y_df"],
                name="split_features_and_target_node",
            ),
            node(
                func=split_train_test,
                inputs=["X_df", "y_df", "params:data.test_size"],
                outputs=["X_train", "X_test", "y_train", "y_test"],
                name="split_train_test_node",
            )
        ]
    )
