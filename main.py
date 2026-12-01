"""
Main Pipeline Runner for Smart Electricity Load Forecasting, Consumption Monitoring,
Bill Analysis & Power Theft Alert System.

Executes all analytical, ML, and billing modules end-to-end and exports summary reports.
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

# Set UTF-8 encoding for Windows console compatibility
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.data_preprocessing import (
    find_dataset_path,
    load_raw_data,
    clean_and_preprocess_data,
    get_resampled_data
)
from src.eda import generate_eda_visualizations
from src.forecasting import (
    prepare_forecasting_data,
    train_linear_regression,
    evaluate_forecasting_model,
    calculate_expected_vs_actual,
    plot_forecasting_results,
    plot_expected_vs_actual_with_suspicious
)
from src.classification import (
    create_classification_target,
    prepare_classification_features,
    train_logistic_regression,
    train_svm_classifier,
    evaluate_classifier,
    plot_classification_results
)
from src.clustering import (
    prepare_clustering_features,
    compute_elbow_method,
    train_kmeans,
    interpret_clusters,
    apply_pca,
    plot_clustering_and_pca_results
)
from src.neural_network import (
    prepare_neural_network_data,
    build_and_train_nn,
    evaluate_nn_model,
    plot_nn_results
)
from src.anomaly_detection import (
    detect_anomalies_zscore,
    detect_anomalies_isolation_forest,
    plot_anomaly_results
)
from src.bill_calculator import ElectricityTariffEngine
from src.theft_detector import SuspiciousUsageDetector


def print_section(title):
    print("\n" + "=" * 80)
    print(f"  {title.upper()}")
    print("=" * 80)


def run_full_pipeline(sample_limit=None):
    output_dir = os.path.join(os.getcwd(), 'outputs')
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    pipeline_results = {}

    # =========================================================================
    # MODULE 1: DATA LOADING AND CLEANING
    # =========================================================================
    print_section("Module 1: Data Loading & Preprocessing")
    dataset_path = find_dataset_path()
    print(f"Detected Dataset File: {dataset_path}")
    
    raw_df = load_raw_data(dataset_path, nrows=sample_limit)
    print(f"Raw Dataset Shape: {raw_df.shape}")
    print(f"Columns: {list(raw_df.columns)}")
    
    clean_df = clean_and_preprocess_data(raw_df)
    print(f"Cleaned Dataset Shape: {clean_df.shape}")
    
    hourly_df = get_resampled_data(clean_df, freq='h')
    daily_df = get_resampled_data(clean_df, freq='d')

    # =========================================================================
    # MODULE 2: EXPLORATORY DATA ANALYSIS (EDA)
    # =========================================================================
    print_section("Module 2: Exploratory Data Analysis")
    print("Generating comprehensive EDA visualizations...")
    eda_figs = generate_eda_visualizations(clean_df, hourly_df, save_dir=plots_dir)
    print(f"Saved {len(eda_figs)} EDA charts to: {plots_dir}")

    # =========================================================================
    # MODULE 3: LINEAR REGRESSION FORECASTING & EXPECTED VS ACTUAL
    # =========================================================================
    print_section("Module 3: Linear Regression Load Forecasting & Expected Load")
    X_train_lr, X_test_lr, y_train_lr, y_test_lr, d_train_lr, d_test_lr, feat_cols_lr = prepare_forecasting_data(
        hourly_df, target_col='Global_active_power', test_ratio=0.2
    )
    lr_model = train_linear_regression(X_train_lr, y_train_lr)
    lr_metrics, lr_preds = evaluate_forecasting_model(lr_model, X_test_lr, y_test_lr)
    plot_forecasting_results(d_test_lr, y_test_lr, lr_preds, save_dir=plots_dir)
    
    comp_df = calculate_expected_vs_actual(d_test_lr, y_test_lr, lr_preds)
    plot_expected_vs_actual_with_suspicious(comp_df, save_dir=plots_dir)
    
    print("\nLinear Regression Evaluation Metrics:")
    for k, v in lr_metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    pipeline_results['Linear_Regression'] = lr_metrics

    # =========================================================================
    # MODULE 4: LOGISTIC REGRESSION CLASSIFICATION
    # =========================================================================
    print_section("Module 4: Logistic Regression Classification")
    cls_df, label_info = create_classification_target(hourly_df, threshold_percentile=75)
    X_tr_c, X_te_c, y_tr_c, y_te_c, scaler_c, feat_cols_c = prepare_classification_features(cls_df, test_size=0.2)
    log_reg = train_logistic_regression(X_tr_c, y_tr_c)
    log_metrics, log_preds, log_probs = evaluate_classifier(log_reg, X_te_c, y_te_c, model_name="Logistic Regression")
    plot_classification_results(np.array(log_metrics['Confusion_Matrix']), y_te_c, log_probs, model_name="Logistic Regression", save_dir=plots_dir)
    
    print("\nLogistic Regression Evaluation Metrics:")
    print(f"  Accuracy : {log_metrics['Accuracy']*100:.2f}% | F1: {log_metrics['F1_Score']:.4f}")
    pipeline_results['Logistic_Regression'] = log_metrics

    # =========================================================================
    # MODULE 5: SUPPORT VECTOR MACHINE (SVM) CLASSIFICATION
    # =========================================================================
    print_section("Module 5: Support Vector Machine (SVM)")
    svm_model = train_svm_classifier(X_tr_c, y_tr_c, max_samples=8000)
    svm_metrics, svm_preds, svm_probs = evaluate_classifier(svm_model, X_te_c, y_te_c, model_name="Support Vector Machine")
    plot_classification_results(np.array(svm_metrics['Confusion_Matrix']), y_te_c, svm_probs, model_name="Support Vector Machine", save_dir=plots_dir)
    
    print("\nSVM Evaluation Metrics:")
    print(f"  Accuracy : {svm_metrics['Accuracy']*100:.2f}% | F1: {svm_metrics['F1_Score']:.4f}")
    pipeline_results['SVM'] = svm_metrics

    # =========================================================================
    # MODULE 6: K-MEANS CLUSTERING & ELBOW METHOD
    # =========================================================================
    print_section("Module 6: K-Means Clustering")
    X_clust_raw, X_clust_scaled, scaler_clust, clust_features = prepare_clustering_features(hourly_df)
    k_range, inertias = compute_elbow_method(X_clust_scaled, max_k=8)
    kmeans_model, cluster_labels = train_kmeans(X_clust_scaled, n_clusters=3)
    cluster_summary, interpretations = interpret_clusters(X_clust_raw, cluster_labels)
    
    print("Identified 3 Consumption Profiles:")
    for cid, info in interpretations.items():
        print(f"  [{info['Name']}] ({info['Percentage']:.1f}%): {info['Description']}")

    # =========================================================================
    # MODULE 7: PRINCIPAL COMPONENT ANALYSIS (PCA)
    # =========================================================================
    print_section("Module 7: Principal Component Analysis (PCA)")
    pca_df, pca_obj, pca_info = apply_pca(X_clust_scaled, n_components=2)
    print(f"Total 2D Variance Explained: {pca_info['total_variance_explained']*100:.2f}%")
    plot_clustering_and_pca_results(k_range, inertias, X_clust_raw, cluster_labels, pca_df, save_dir=plots_dir)

    # =========================================================================
    # MODULE 8: NEURAL NETWORK FORECASTING
    # =========================================================================
    print_section("Module 8: Neural Network Load Forecasting")
    X_tr_nn, X_te_nn, y_tr_nn, y_te_nn, d_te_nn, scaler_nn, feat_nn = prepare_neural_network_data(
        hourly_df, target_col='Global_active_power', test_ratio=0.2
    )
    nn_model, tr_loss, val_loss, framework = build_and_train_nn(X_tr_nn, y_tr_nn, epochs=25, batch_size=64)
    nn_metrics, nn_preds = evaluate_nn_model(nn_model, X_te_nn, y_te_nn, framework=framework)
    plot_nn_results(tr_loss, val_loss, d_te_nn, y_te_nn, nn_preds, save_dir=plots_dir)
    
    print(f"\nNeural Network ({framework}) Metrics:")
    for k, v in nn_metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    pipeline_results['Neural_Network'] = nn_metrics

    # =========================================================================
    # MODULE 9: ANOMALY DETECTION ENGINE
    # =========================================================================
    print_section("Module 9: Anomaly Detection Engine")
    df_iso, iso_summary = detect_anomalies_isolation_forest(hourly_df, contamination=0.03)
    print(f"Isolation Forest Outliers: {iso_summary['Anomaly_Records']:,} ({iso_summary['Anomaly_Percentage']:.2f}%)")
    plot_anomaly_results(df_iso, target_col='Global_active_power', save_dir=plots_dir)
    pipeline_results['Anomaly_Detection'] = iso_summary

    # =========================================================================
    # MODULE 10: ELECTRICITY BILL ANALYSIS & THEFT DETECTION ENGINE
    # =========================================================================
    print_section("Module 10: Bill Analysis & Power Theft Detection")
    tariff_engine = ElectricityTariffEngine(currency="₹", fixed_charge=60.0, tax_percentage=5.0)
    monthly_units = float(hourly_df.tail(24 * 30)['Global_active_power'].sum())
    monthly_bill = tariff_engine.compute_total_bill(monthly_units)
    print(f"30-Day Total Consumption : {monthly_units:.1f} kWh")
    print(f"30-Day Estimated Bill    : Rs. {monthly_bill['Total_Bill']:,.2f}")
    pipeline_results['Monthly_Billing'] = monthly_bill

    theft_detector = SuspiciousUsageDetector()
    eval_df = comp_df.copy()
    eval_df['is_anomaly'] = df_iso.loc[eval_df.index, 'is_anomaly']
    theft_results = theft_detector.analyze_timeseries_stream(eval_df)
    
    high_suspicion_count = int((theft_results['Status_Level'] == 'HIGH_SUSPICION').sum())
    warning_count = int((theft_results['Status_Level'] == 'WARNING').sum())
    normal_count = int((theft_results['Status_Level'] == 'NORMAL').sum())
    
    print(f"\nPower Theft / Suspicious Usage Audit Summary:")
    print(f"  Normal Records        : {normal_count:,}")
    print(f"  Warning Records       : {warning_count:,}")
    print(f"  High Suspicion Flags  : {high_suspicion_count:,} (Inspection Recommended)")

    pipeline_results['Theft_Audit'] = {
        'Normal_Count': normal_count,
        'Warning_Count': warning_count,
        'High_Suspicion_Count': high_suspicion_count
    }

    # Save summary metrics
    with open(os.path.join(output_dir, 'pipeline_metrics.json'), 'w') as f:
        json.dump(pipeline_results, f, indent=4)
        
    plt.close('all')
    print_section("Smart Electricity Monitoring Pipeline Completed Successfully")
    print(f"Report metrics saved to: {os.path.join(output_dir, 'pipeline_metrics.json')}")
    print(f"Visual charts saved to : {plots_dir}")


if __name__ == '__main__':
    run_full_pipeline()
