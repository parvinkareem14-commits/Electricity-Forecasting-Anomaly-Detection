"""
Classification Module for Electricity Consumption.
Implements:
1. Module 4: Logistic Regression for High vs. Normal load classification.
2. Module 5: Support Vector Machine (SVM) for load classification and decision boundary visualization.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)


def create_classification_target(df, threshold_percentile=75):
    """
    Creates a binary target label:
    - 0: Normal Consumption (<= 75th percentile)
    - 1: High Consumption (> 75th percentile)
    
    IMPORTANT NOTE:
    These class labels are generated using statistical thresholding (upper quartile Q3)
    to identify periods of surge or heavy appliance utilization. They are not naturally
    present in the raw sensor recordings.
    """
    df_cls = df.copy()
    threshold_value = np.percentile(df_cls['Global_active_power'], threshold_percentile)
    
    df_cls['High_Consumption'] = (df_cls['Global_active_power'] > threshold_value).astype(int)
    
    label_info = {
        'threshold_percentile': threshold_percentile,
        'threshold_value_kW': float(threshold_value),
        'normal_count': int((df_cls['High_Consumption'] == 0).sum()),
        'high_count': int((df_cls['High_Consumption'] == 1).sum()),
        'explanation': (
            f"Labels created using the {threshold_percentile}th percentile ({threshold_value:.3f} kW). "
            f"Readings above {threshold_value:.3f} kW are categorized as 'High Consumption' (Class 1), "
            f"while readings below are 'Normal Consumption' (Class 0)."
        )
    }
    
    return df_cls, label_info


def prepare_classification_features(df_cls, test_size=0.2, random_state=42):
    """
    Selects numerical features, standardizes them, and splits into train/test sets.
    """
    feature_cols = [
        'Global_reactive_power',
        'Voltage',
        'Global_intensity',
        'Sub_metering_1',
        'Sub_metering_2',
        'Sub_metering_3',
        'Hour',
        'Day_of_Week',
        'Is_Weekend'
    ]
    feature_cols = [col for col in feature_cols if col in df_cls.columns]
    
    X = df_cls[feature_cols]
    y = df_cls['High_Consumption']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols


def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Trains Logistic Regression Classifier.
    """
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)
    return clf


def train_svm_classifier(X_train, y_train, max_samples=10000, random_state=42):
    """
    Trains Support Vector Machine Classifier.
    Uses stratified subsampling if dataset is excessively large to optimize training time.
    """
    if len(X_train) > max_samples:
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=max_samples, random_state=random_state, stratify=y_train
        )
    else:
        X_sub, y_sub = X_train, y_train
        
    clf = SVC(kernel='rbf', random_state=random_state)
    clf.fit(X_sub, y_sub)
    return clf


def evaluate_classifier(model, X_test, y_test, model_name="Classifier"):
    """
    Calculates comprehensive classification metrics and confusion matrix.
    """
    y_pred = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        df_score = model.decision_function(X_test)
        # Apply sigmoid to convert decision score into probability estimate
        y_prob = 1.0 / (1.0 + np.exp(-df_score))
    else:
        y_prob = None
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    
    metrics = {
        'Model': model_name,
        'Accuracy': float(acc),
        'Precision': float(prec),
        'Recall': float(rec),
        'F1_Score': float(f1),
        'Confusion_Matrix': cm.tolist(),
        'Report': report
    }
    
    return metrics, y_pred, y_prob


def plot_classification_results(cm, y_test, y_prob, model_name="Logistic Regression", save_dir=None):
    """
    Generates Confusion Matrix heatmap and ROC Curve.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Confusion Matrix Heatmap
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=['Normal (0)', 'High Load (1)'],
        yticklabels=['Normal (0)', 'High Load (1)'],
        ax=ax1, annot_kws={"size": 13, "weight": "bold"}
    )
    ax1.set_title(f'{model_name} Confusion Matrix', fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel('Predicted Class', fontsize=11)
    ax1.set_ylabel('Actual Class', fontsize=11)
    plt.tight_layout()
    
    # 2. ROC Curve
    fig2, ax2 = plt.subplots(figsize=(7, 6))
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, color='#1f77b4', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax2.plot([0, 1], [0, 1], color='grey', lw=1.5, linestyle='--', label='Random Chance')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
        ax2.set_ylabel('True Positive Rate (Sensitivity)', fontsize=11)
        ax2.set_title(f'{model_name} ROC Curve', fontsize=13, fontweight='bold', pad=12)
        ax2.legend(loc="lower right", frameon=True, fontsize=11)
        ax2.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        safe_name = model_name.lower().replace(' ', '_')
        fig1.savefig(os.path.join(save_dir, f'{safe_name}_confusion_matrix.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, f'{safe_name}_roc_curve.png'), dpi=300)
        
    return fig1, fig2
