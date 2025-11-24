import pandas as pd
import numpy as np
from typing import Dict, Any
import logging
import cupy as cp
from sklearn.experimental import enable_halving_search_cv  # noqa
from sklearn.model_selection import StratifiedKFold, HalvingRandomSearchCV
from sklearn.metrics import roc_curve
from xgboost import XGBClassifier
import mlflow
import mlflow.xgboost
import matplotlib.pyplot as plt
# Metrics
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    precision_recall_curve,
    PrecisionRecallDisplay,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    make_scorer,
    roc_curve
)

import warnings

# XGBoost GPU warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r"xgboost\.core")

# MLflow schema warnings
warnings.filterwarnings("ignore", category=UserWarning, module=r"mlflow\.types\.utils")

# MLflow filesystem backend deprecation
warnings.filterwarnings("ignore", category=FutureWarning, module=r"mlflow\.tracking\._tracking_service\.utils")


logger = logging.getLogger(__name__)


# ==============================
# Compute scale_pos_weight to Handle Imbalanced Dataset
# ==============================
def compute_scale_pos_weight(y_train: pd.DataFrame) -> float:
    """
    Compute scale_pos_weight for imbalanced binary classification.

    Args:
        y_train: Target training dataset as a DataFrame with one column 'class'.

    Returns:
        scale_pos_weight: Float, ratio of negative to positive samples (0/1).
    """
    if y_train.shape[1] != 1:
        raise ValueError("y_train must have exactly one column named 'class'.")
    
    negatives = (y_train.iloc[:, 0] == 0).sum()
    positives = (y_train.iloc[:, 0] == 1).sum()

    if positives == 0:
        raise ValueError("No positive samples (class=1) in y_train; cannot compute scale_pos_weight.")

    scale_pos_weight = negatives / positives
    logger.info(f"[SCALE_POS_WEIGHT] scale_pos_weight = {scale_pos_weight:.2f}")

    # Return as dict for YAML
    return {"scale_pos_weight": float(scale_pos_weight)}



# ==============================
# Define hyperparameter search space
# ==============================
def create_hyperparameter_grid(model_params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare hyperparameter search space for the model from parameters.yml.

    Args:
        model_params: Dictionary with hyperparameters from parameters.yml.

    Returns:
        param_grid: Dictionary ready for hyperparameter search.
    """
    # If lambda is a list of floats as string, optionally convert to np.array
    if isinstance(model_params.get("lambda"), list):
        model_params["lambda"] = np.array(model_params["lambda"], dtype=float)

    param_grid = {
        "lambda": model_params.get("lambda"),
        "max_depth": model_params.get("max_depth"),
        "learning_rate": model_params.get("learning_rate"),
        "subsample": model_params.get("subsample"),
        "colsample_bytree": model_params.get("colsample_bytree"),
        "gamma": model_params.get("gamma"),
        "min_child_weight": model_params.get("min_child_weight"),
    }

    logger.info(f"[HYPERPARAM GRID] Hyperparameter grid created: {param_grid}")
    return param_grid

# ==============================
# XGBoost Modeling Class
# ==============================
class XGBoostModeling:
    def __init__(self, params: dict, scale_pos_weight: float, param_grid: dict):
        self.params = params
        self.scale_pos_weight = scale_pos_weight
        self.param_grid = param_grid
        self.best_params_: dict | None = None
        self.final_model: XGBClassifier | None = None
        self.optimal_threshold: float | None = None

    # ------------------------------
    # Step 1: Create k-fold splitter
    # ------------------------------
    def create_kfold(self) -> StratifiedKFold:
        return StratifiedKFold(
            n_splits=self.params.get("n_splits", 10),
            shuffle=self.params.get("shuffle", True),
            random_state=1
        )

    # ------------------------------
    # Step 2: Create XGBClassifier
    # ------------------------------
    def create_xgb_classifier(self) -> XGBClassifier:
        return XGBClassifier(
            random_state=1,
            objective=self.params.get("objective", "binary:logistic"),
            tree_method=self.params.get("tree_method", "hist"),
            scale_pos_weight=self.scale_pos_weight,
            eval_metric=self.params.get("eval_metric", "auc"),
            verbosity=0,
            gpu_id=0 if self.params.get("gpu_training", False) else -1,
            predictor='gpu_predictor' if self.params.get("gpu_training", False) else 'cpu_predictor'
        )

    # ------------------------------
    # Step 3: Create HalvingRandomSearchCV
    # ------------------------------
    def create_halving_cv(self, estimator: XGBClassifier, kfold: StratifiedKFold) -> HalvingRandomSearchCV:
        return HalvingRandomSearchCV(
            estimator=estimator,
            param_distributions=self.param_grid,
            factor=self.params.get("factor", 3),
            scoring=self.params.get("scoring", "roc_auc"),
            cv=kfold,
            min_resources=self.params.get("min_resources", 2000),
            max_resources=self.params.get("max_resources", "auto"),
            verbose=self.params.get("verbose", 1),
            n_jobs=self.params.get("n_jobs", -1),
            random_state=1
        )

    # ------------------------------
    # Step 4: Fit HalvingRandomSearchCV
    # ------------------------------
    def fit_halving_cv(self, X_train: pd.DataFrame, y_train: pd.Series):
        logger.info("[XGB] Starting HalvingRandomSearchCV...")
        kfold = self.create_kfold()
        estimator = self.create_xgb_classifier()
        halving_cv = self.create_halving_cv(estimator, kfold)
        halving_cv.fit(X_train, y_train)

        self.best_params_ = halving_cv.best_params_
        logger.info(f"[XGB] Best parameters from Halving CV: {self.best_params_}")
        logger.info(f"[XGB] Best CV score: {halving_cv.best_score_:.4f}")

    # ------------------------------
    # Step 5: Fit the final model
    # ------------------------------
    def fit_final_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_test: pd.DataFrame, y_test: pd.Series):
        if self.best_params_ is None:
            raise ValueError("fit_halving_cv must be called before fit_final_model.")

        device = 'cuda' if self.params.get("gpu_training", False) else 'cpu'
        self.final_model = XGBClassifier(
            **self.best_params_,
            n_estimators=self.params.get("n_estimators", 1000),
            tree_method=self.params.get("tree_method", "hist"),
            device=device,
            scale_pos_weight=self.scale_pos_weight,
            eval_metric=self.params.get("eval_metric", "auc"),
            early_stopping_rounds=self.params.get("early_stopping_rounds", 10)
        )

        self.final_model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            verbose=self.params.get("verbose", True)
        )

        best_iter = getattr(self.final_model, "best_iteration", None)
        if best_iter is not None and best_iter < self.final_model.n_estimators:
            best_val_auc = self.final_model.evals_result()['validation_0']['auc'][best_iter]
            logger.info(f"[XGB] Early stopping occurred at iteration {best_iter}, AUC={best_val_auc:.4f}")
        else:
            logger.info("[XGB] Early stopping did NOT occur.")
          
    # ------------------------------
    # Step 6: Compute optimal threshold
    # ------------------------------
    def compute_optimal_threshold(self, X_test: pd.DataFrame, y_test: pd.Series) -> float:
        # X_input = cp.asarray(X_test) if self.params.get("gpu_training", False) else X_test
        # y_pred_prob = self.final_model.predict_proba(X_input)[:, 1]
        
        # if self.params.get("gpu_training", False):            
        #     X_input = cp.asarray(X_test)
        # else:
        #     X_input = X_test

        # y_pred_prob = self.final_model.predict_proba(X_input)[:, 1]
        
        y_pred_prob = self.final_model.predict_proba(X_test)[:, 1]


        fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
        J = tpr - fpr
        self.optimal_threshold = thresholds[J.argmax()]
        logger.info(f"[XGB] Optimal threshold (Youden's J): {self.optimal_threshold:.4f}")
        return self.optimal_threshold
    
    # ------------------------------
    # Step 6: Log feature importance
    # ------------------------------
    def log_feature_importance(self, feature_names: list[str]):
        if self.final_model is None:
            raise ValueError("Final model is not fitted yet.")

        importances = self.final_model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)

        # Log as MLflow artifact table in JSON format
        mlflow.log_table(importance_df, artifact_file="feature_importance.json")
        logger.info("[MLFLOW] Feature importance logged as JSON.")



# # ==============================
# # Kedro node wrapper for XGBoost modeling
# # ==============================  
def xgb_training_node(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_params: dict,
    param_grid: dict,
    scale_pos_weight: dict    
) -> "XGBClassifier":
    """
    Kedro node wrapper for XGBoostModeling.
    Orchestrates halving CV, final model fitting, threshold computation,
    and optionally saves the final trained model.

    Args:
        X_train, X_test, y_train, y_test: Training and test datasets.
        model_params (dict): Parameters from parameters.yml.
        param_grid (dict): Parameter grid for HalvingRandomSearchCV.
        scale_pos_weight (dict): Loaded from YAML (e.g., {"scale_pos_weight": 5.2}).
        model_output_path (str, optional): File path to save the final model as pickle.

    Returns:
        XGBClassifier: Trained final XGBoost model.
    """
    # Extract scale_pos_weight
    spw = scale_pos_weight["scale_pos_weight"]

    # Initialize the XGBoostModeling class
    xgb_model = XGBoostModeling(model_params, spw, param_grid)
    
    # Step 1: Halving Random Search CV
    xgb_model.fit_halving_cv(X_train, y_train)

    # Step 2: Fit the final model using best params
    xgb_model.fit_final_model(X_train, y_train, X_test, y_test)
    
    # Step 2.5: Log train AUC
    y_train_pred_prob = xgb_model.final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_train_pred_prob)    
    logger.info(f"[XGB] Train AUC: {train_auc:.4f}")

    y_test_pred_prob = xgb_model.final_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_test_pred_prob)

    metrics = {
        "train_auc": train_auc,
        "test_auc": test_auc,
        "optimal_threshold": xgb_model.compute_optimal_threshold(X_test, y_test),
    }

    # Feature importance
    importance_df = pd.DataFrame({
        "feature": X_train.columns,
        "importance": xgb_model.final_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    
    # Feature importance plot
    fig, ax = plt.subplots(figsize=(8, 6))
    importance_df.plot.bar(x="feature", y="importance", ax=ax)
    ax.set_title("XGBoost Feature Importance")

    # Return outputs → catalog handles MLflow logging
    return (
            xgb_model.final_model,      # trained_model for mlflow
            xgb_model.final_model,      # final_xgb_model for pickle
            importance_df.to_dict(),    # xgb_feature_importance_json
            fig,                        # xgb_feature_importance_png
            train_auc,                  # train_auc
            test_auc,                   # test_auc
            xgb_model.optimal_threshold,
            xgb_model                   # model object for catalog
        )
 

# ==============================
# Kedro node wrapper for generating predictions
# ==============================
def xgb_predictions_node(
    encoded_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    trained_model: XGBClassifier,
    xgb_model_obj: XGBoostModeling,
) -> pd.DataFrame:
    """
    Generates predictions using the trained XGBoost model, applies the optimal threshold,
    and returns the test dataframe with a new 'predictions' column.

    Args:
        encoded_df (pd.DataFrame): Original encoded dataframe loaded from parquet.
        X_test (pd.DataFrame): Features of test set.
        y_test (pd.Series): Labels of test set.
        trained_model (XGBClassifier): Fitted XGBoost model.
        xgb_model_obj (XGBoostModeling): Class instance to access optimal threshold.

    Returns:
        pd.DataFrame: Test dataframe with 'predictions' column added.
    """
    # Generate predicted probabilities    
    y_pred_prob = trained_model.predict_proba(X_test)[:, 1]


    # Apply optimal threshold
    optimal_threshold = xgb_model_obj.optimal_threshold
    y_pred_labels = (y_pred_prob >= optimal_threshold).astype(int)

    # Merge predictions into a dataframe
    predictions_df = encoded_df.loc[X_test.index].copy()
    predictions_df["predictions"] = y_pred_labels
    
    # Log test AUC to MLflow
    test_auc = roc_auc_score(y_test, y_pred_prob)
    mlflow.log_metric("test_auc", test_auc)

    logger.info(f"[XGB] Predictions generated with optimal threshold {optimal_threshold:.4f}")
    return predictions_df
