# src/xgboost-clf/pipelines/data_processing/nodes.py
import os
from typing import Dict, List
import pandas as pd
import logging
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple
from sklearn.model_selection import train_test_split


logger = logging.getLogger(__name__)

#============================================================
#    Concatenating the dataframes into one    #
#============================================================
def impute_and_combine_arff_datasets(arff_dict: Dict[str, pd.DataFrame], years: list[int]) -> pd.DataFrame:
    """
    Perform mean imputation on ARFF dataframes and combine them into a single dataframe.

    Args:
        arff_dict: Dictionary of filename -> DataFrame loaded by ARFFDataset.
        years: List of years to include (matches filenames like '1year.arff').

    Returns:
        A single combined DataFrame after mean imputation.
    """
    imputed_dfs = []

    for year in years:
        file_key = f"{year}year.arff"
        matched_keys = [k for k in arff_dict.keys() if file_key in k]

        if not matched_keys:
            logger.warning(f"No ARFF file found for year {year}")            
            continue

        for key in matched_keys:
            df = arff_dict[key]
            df_imputed = df.fillna(df.mean(numeric_only=True))
            imputed_dfs.append(df_imputed)            
            logger.info(f"Year {year}: shape after imputation {df_imputed.shape}")

    if not imputed_dfs:
        raise ValueError("No dataframes were loaded or imputed — check your years list and files.")

    combined_df = pd.concat(imputed_dfs, ignore_index=True)    
    logger.info(f"Combined dataframe shape after imputation: {combined_df.shape}")

    return combined_df


#============================================================
# Missing value validation (used in notebook)               #
#============================================================

def validate_missing_values(df: pd.DataFrame) -> None:
    """
    Validates if there are any missing values in the DataFrame.

    Args:
        df: Combined DataFrame after imputation.

    Returns:
        None. Prints a report of missing values.
    """
    
    missing_percent = (df.isnull().sum() / df.shape[0] * 100).round(2)
    missing_percent = missing_percent[missing_percent > 0].sort_values(ascending=False)

    if missing_percent.empty:
        logger.info("No missing values remain in the combined dataframe.")
    else:
        logger.warning("Missing data percentages per column:")
        logger.warning(f"\n{missing_percent}")
        

#============================================================
#     Outlier Detection (used in notebook)    #
#============================================================
def validate_outliers(df: pd.DataFrame, output_path: str) -> None:
    """
    Generate boxplots for each numeric column and save each plot as a separate image.

    Args:
        df (pd.DataFrame): Input DataFrame.
        output_dir (str): Directory where the boxplot images will be saved.
    """
    logger = logging.getLogger(__name__)

    # Ensure output directory exists
    os.makedirs(output_path, exist_ok=True)

    # Select numeric columns
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if not num_cols:
        logger.warning("[OUTLIER CHECK] No numeric columns found.")
        return

    sns.set_style("darkgrid")
    plt.style.use("bmh")

    for col in num_cols:
        plt.figure(figsize=(10, 4))
        ax = sns.boxplot(
            x=df[col],
            whis=1.5,
            flierprops=dict(marker='o', color='green', markeredgecolor='yellow'),
            capprops=dict(color='green')
        )
        sns.boxplot(
            x=df[col],
            whis=3,
            flierprops=dict(marker='o', color='red', markeredgecolor='red'),
            capprops=dict(color='red'),
            ax=ax
        )
        ax.set_title(f"Boxplot: {col}")
        plt.tight_layout(pad=2)

        # Save individual plot
        file_path = os.path.join(output_path, f"{col}_boxplot.png")
        plt.savefig(file_path, dpi=300)
        plt.close()
        logger.info(f"[OUTLIER CHECK] Boxplot saved to '{file_path}'.")
        
        
#============================================================
#   Correlation Analysis (used in notebook)   #
#============================================================
def plot_correlation_matrix(df: pd.DataFrame, output_path: str) -> None:
    """
    Generate and save a correlation matrix heatmap for numeric columns in the DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame.
        output_path (str): File path where the heatmap image will be saved.
    """
    logger = logging.getLogger(__name__)

    # Select numeric columns
    num_df = df.select_dtypes(include=np.number)
    if num_df.empty:
        logger.warning("[CORRELATION CHECK] No numeric columns found.")
        return

    corr_matrix = num_df.corr()

    n_cols = corr_matrix.shape[1]
    n_rows = corr_matrix.shape[0]

    plt.figure(figsize=(max(12, n_cols*0.5), max(10, n_rows*0.5)))
    sns.set_style("whitegrid")

    annot = True if n_cols <= 20 else False
    sns.heatmap(
        corr_matrix,
        annot=annot,
        fmt=".2f",
        cmap="coolwarm",
        cbar_kws={"shrink": 0.8},
        square=True,
        linewidths=0.5,
        annot_kws={"fontsize": max(6, 12 - n_cols // 5)}
    )

    plt.title("Correlation Matrix Heatmap", fontsize=16)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info(f"[CORRELATION CHECK] Correlation matrix heatmap saved to '{output_path}'.")
    

# ============================================================
# ENCODE CLASS LABEL
# ============================================================    
def encode_class_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode the binary class column from bytes to integers.

    Args:
        df: Input DataFrame containing a 'class' column with b'0' and b'1'.

    Returns:
        DataFrame with 'class' column mapped to integers (0 and 1).
    """
    if 'class' not in df.columns:
        raise KeyError("The DataFrame does not contain a 'class' column.")

    df = df.copy()
    df['class'] = df['class'].map({b'1': 1, b'0': 0})
    df['class'] = df['class'].astype(int)

    return df        
   

# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def analyze_class_distribution(df: pd.DataFrame) -> None:
    """
    Logs the percentage of normal vs bankrupt customers in the dataset.
    Future-proofed for upcoming pandas changes (label-based access).
    """
    logger = logging.getLogger(__name__)

    if 'class' not in df.columns:
        logger.warning("[CLASS ANALYSIS] Column 'class' not found in DataFrame.")
        return

    class_counts = df['class'].value_counts(dropna=False)
    total_samples = len(df)
    
    normal_count = class_counts.loc[0] if 0 in class_counts.index else (
        class_counts.loc["0"] if "0" in class_counts.index else 0
    )
    bankrupt_count = class_counts.loc[1] if 1 in class_counts.index else (
        class_counts.loc["1"] if "1" in class_counts.index else 0
    )

    percent_normal = (normal_count / total_samples) * 100 if total_samples else 0
    percent_bankrupt = (bankrupt_count / total_samples) * 100 if total_samples else 0

    logger.info(f"[CLASS ANALYSIS] {percent_normal:.2f}% of the customers are in a normal financial situation.")
    logger.info(f"[CLASS ANALYSIS] {percent_bankrupt:.2f}% of the customers are bankrupt.")
    
    
# ============================================================
# SPLIT FEATURES AND TARGET
# ============================================================   
def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the encoded dataset into features (X) and target (y),
    returning both as DataFrames for Parquet compatibility.

    Args:
        df: DataFrame containing all columns including 'class'.

    Returns:
        X: DataFrame with features (all columns except 'class').
        y: DataFrame with single target column ('class').
    """
    if 'class' not in df.columns:
        raise KeyError("The DataFrame does not contain a 'class' column.")

    X = df.drop(['class'], axis=1)
    y = df[['class']]  # return as DataFrame, not Series

    logger.info(f"[FEATURE SPLIT] X shape: {X.shape}, y shape: {y.shape}")
    return X, y


# ============================================================
# SPLIT TRAIN TEST
# ============================================================  
def split_train_test(
    X: pd.DataFrame,
    y: pd.DataFrame,
    test_size: float,
    random_state: int = 1
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split features and target into training and test sets, stratified by y.

    Args:
        X (pd.DataFrame): Features dataset.
        y (pd.DataFrame): Target dataset (must contain one column 'class').
        test_size (float): Fraction of data to reserve for testing (from parameters.yml).
        random_state (int): Random seed for reproducibility.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            X_train, X_test, y_train, y_test
    """

    if y.shape[1] != 1:
        raise ValueError("Target DataFrame 'y' must have exactly one column.")
    if len(X) != len(y):
        raise ValueError("Feature and target DataFrames must have the same number of rows.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    total_rows = len(X)
    train_size_pct = (len(X_train) / total_rows) * 100
    test_size_pct = (len(X_test) / total_rows) * 100

    logger.info(f"[DATA SPLIT] Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    logger.info(f"[DATA SPLIT] Training vs Test split: {train_size_pct:.2f}% vs {test_size_pct:.2f}%")

    return X_train, X_test, y_train, y_test