"""
Generates the comprehensive Jupyter Notebook for Smart Electricity Load Forecasting,
Consumption Monitoring, Bill Analysis & Power Theft Alert System.
"""

import json
import os

notebook_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# ⚡ SMART ELECTRICITY MONITOR\n",
            "## Load Forecasting, Consumption Monitoring, Bill Analysis & Power Theft Alert System\n",
            "\n",
            "**Author:** 3rd Year Computer Science Engineering  \n",
            "**Target Users:** Households, Apartment Complexes, Commercial Establishments & Utility Inspection Teams  \n",
            "**Dataset:** UCI Individual Household Electric Power Consumption Dataset  \n",
            "\n",
            "---\n",
            "\n",
            "### 🌟 Industrial Problem & Real-Life System Workflow\n",
            "Electrical utilities and smart consumers face bill shocks, unmonitored energy spikes, and revenue loss due to unauthorized load tapping or meter tampering.  \n",
            "This project implements a multi-stage machine learning and decision-support pipeline:\n",
            "\n",
            "$$\\text{Electricity Data} \\longrightarrow \\text{Preprocessing} \\longrightarrow \\text{Monitoring} \\longrightarrow \\text{Forecasting} \\longrightarrow \\text{Expected vs Actual} \\longrightarrow \\text{Anomaly Detection} \\longrightarrow \\text{Bill Estimation} \\longrightarrow \\text{Suspicion Analysis} \\longrightarrow \\text{Alerts} \\longrightarrow \\text{Inspection Recommendation}$$\n",
            "\n",
            "---\n",
            "\n",
            "## Table of Contents\n",
            "1. **Module 1**: Data Loading, Cleaning & Resampling\n",
            "2. **Module 2**: Exploratory Data Analysis (EDA) & Diurnal Patterns\n",
            "3. **Module 3**: Load Forecasting with Linear Regression & Expected Load Calculation\n",
            "4. **Module 4**: Consumption Classification with Logistic Regression\n",
            "5. **Module 5**: Non-linear Classification with Support Vector Machine (SVM)\n",
            "6. **Module 6**: Pattern Discovery via K-Means Clustering & Elbow Method\n",
            "7. **Module 7**: Dimensionality Reduction with Principal Component Analysis (PCA)\n",
            "8. **Module 8**: Deep Neural Network Load Forecasting\n",
            "9. **Module 9**: Multi-parameter Anomaly Detection (Isolation Forest & Z-Score)\n",
            "10. **Module 10**: Dynamic Electricity Bill Estimation & Cycle Comparison\n",
            "11. **Module 11**: Multi-Indicator Suspicious Usage & Potential Power Theft Analysis\n",
            "12. **Module 12**: Project Summary & College Viva Q&A"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Setup and Library Imports"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "\n",
            "# Styling\n",
            "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
            "plt.rcParams['figure.figsize'] = (12, 6)\n",
            "plt.rcParams['font.size'] = 11\n",
            "\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "print(\"Environment initialized successfully!\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 1: Data Loading, Cleaning & Resampling\n",
            "We load the actual dataset, clean missing values, engineer sub-metering remainder power, and resample to hourly intervals."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.data_preprocessing import find_dataset_path, load_raw_data, clean_and_preprocess_data, get_resampled_data\n",
            "\n",
            "dataset_path = find_dataset_path('..')\n",
            "raw_df = load_raw_data(dataset_path)\n",
            "clean_df = clean_and_preprocess_data(raw_df)\n",
            "hourly_df = get_resampled_data(clean_df, freq='h')\n",
            "\n",
            "print(f\"Cleaned minute rows: {len(clean_df):,} | Hourly aggregated rows: {len(hourly_df):,}\")\n",
            "hourly_df.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 2: Exploratory Data Analysis & Diurnal Profiles\n",
            "Visualizing the multi-year trend and 24-hour diurnal load curve."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.eda import generate_eda_visualizations\n",
            "\n",
            "eda_figs = generate_eda_visualizations(clean_df, hourly_df)\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 3: Load Forecasting & Expected vs. Actual Discrepancy\n",
            "We train Linear Regression on autoregressive lags and compute percentage deviation:\n",
            "$$\\text{Deviation } \\% = \\frac{\\text{Actual} - \\text{Expected}}{\\text{Expected}} \\times 100$$"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.forecasting import (\n",
            "    prepare_forecasting_data,\n",
            "    train_linear_regression,\n",
            "    evaluate_forecasting_model,\n",
            "    calculate_expected_vs_actual,\n",
            "    plot_expected_vs_actual_with_suspicious\n",
            ")\n",
            "\n",
            "X_train, X_test, y_train, y_test, d_train, d_test, feat_cols = prepare_forecasting_data(\n",
            "    hourly_df, target_col='Global_active_power', test_ratio=0.2\n",
            ")\n",
            "\n",
            "lr_model = train_linear_regression(X_train, y_train)\n",
            "lr_metrics, lr_preds = evaluate_forecasting_model(lr_model, X_test, y_test)\n",
            "comp_df = calculate_expected_vs_actual(d_test, y_test, lr_preds)\n",
            "\n",
            "print(\"Linear Regression Metrics:\", lr_metrics)\n",
            "fig = plot_expected_vs_actual_with_suspicious(comp_df, num_samples=250)\n",
            "plt.show()\n",
            "comp_df.head(10)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 4 & 5: Load Classification (Logistic Regression & SVM)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.classification import (\n",
            "    create_classification_target,\n",
            "    prepare_classification_features,\n",
            "    train_logistic_regression,\n",
            "    train_svm_classifier,\n",
            "    evaluate_classifier\n",
            ")\n",
            "\n",
            "cls_df, label_info = create_classification_target(hourly_df, threshold_percentile=75)\n",
            "X_tr_c, X_te_c, y_tr_c, y_te_c, scaler_c, feat_cols_c = prepare_classification_features(cls_df, test_size=0.2)\n",
            "\n",
            "log_model = train_logistic_regression(X_tr_c, y_tr_c)\n",
            "log_metrics, _, _ = evaluate_classifier(log_model, X_te_c, y_te_c, model_name='Logistic Regression')\n",
            "\n",
            "svm_model = train_svm_classifier(X_tr_c, y_tr_c, max_samples=6000)\n",
            "svm_metrics, _, _ = evaluate_classifier(svm_model, X_te_c, y_te_c, model_name='SVM')\n",
            "\n",
            "print(f\"Logistic Regression Accuracy : {log_metrics['Accuracy']*100:.2f}%\")\n",
            "print(f\"Support Vector Machine Accuracy: {svm_metrics['Accuracy']*100:.2f}%\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 6 & 7: Clustering & PCA Analysis"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.clustering import prepare_clustering_features, train_kmeans, interpret_clusters, apply_pca\n",
            "\n",
            "X_raw, X_scaled, scaler_clust, clust_features = prepare_clustering_features(hourly_df)\n",
            "kmeans_model, cluster_labels = train_kmeans(X_scaled, n_clusters=3)\n",
            "summary_table, interpretations = interpret_clusters(X_raw, cluster_labels)\n",
            "pca_df, pca_obj, pca_info = apply_pca(X_scaled, n_components=2)\n",
            "\n",
            "print(\"Cluster Profiles:\")\n",
            "for cid, info in interpretations.items():\n",
            "    print(f\"  [{info['Name']}] ({info['Percentage']:.1f}%): {info['Description']}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 8: Deep Neural Network Load Forecasting"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.neural_network import prepare_neural_network_data, build_and_train_nn, evaluate_nn_model\n",
            "\n",
            "X_tr_nn, X_te_nn, y_tr_nn, y_te_nn, d_te_nn, scaler_nn, feat_nn = prepare_neural_network_data(\n",
            "    hourly_df, target_col='Global_active_power', test_ratio=0.2\n",
            ")\n",
            "nn_model, tr_loss, val_loss, framework = build_and_train_nn(X_tr_nn, y_tr_nn, epochs=25, batch_size=64)\n",
            "nn_metrics, nn_preds = evaluate_nn_model(nn_model, X_te_nn, y_te_nn, framework=framework)\n",
            "\n",
            "print(f\"Neural Network ({framework}) R2 Score: {nn_metrics['R2_Score']:.4f} | RMSE: {nn_metrics['RMSE']:.4f}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 9: Anomaly Detection Engine"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.anomaly_detection import detect_anomalies_isolation_forest\n",
            "\n",
            "df_iso, iso_summary = detect_anomalies_isolation_forest(hourly_df, contamination=0.03)\n",
            "print(f\"Isolation Forest Outliers Flagged: {iso_summary['Anomaly_Records']:,} / {iso_summary['Total_Records']:,} ({iso_summary['Anomaly_Percentage']:.2f}%)\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 10: Dynamic Electricity Bill Engine & Tariff Slabs"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.bill_calculator import ElectricityTariffEngine\n",
            "\n",
            "tariff = ElectricityTariffEngine(currency='₹', fixed_charge=60.0, tax_percentage=5.0)\n",
            "curr_units = float(hourly_df.tail(24 * 30)['Global_active_power'].sum())\n",
            "prev_units = float(hourly_df.iloc[-24*60:-24*30]['Global_active_power'].sum())\n",
            "\n",
            "comparison = tariff.compare_periods(curr_units, prev_units)\n",
            "print(f\"Current 30-Day Load : {comparison['Current_Units_kWh']} kWh -> Estimated Bill: ₹{comparison['Current_Bill']:,.2f}\")\n",
            "print(f\"Previous Period Load: {comparison['Previous_Units_kWh']} kWh -> Previous Bill : ₹{comparison['Previous_Bill']:,.2f}\")\n",
            "print(f\"Change: {comparison['Units_Percentage_Change']:+.2f}% | Status: {comparison['Status']}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 11: Multi-Indicator Suspicious Usage & Potential Power Theft Analysis"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from src.theft_detector import SuspiciousUsageDetector\n",
            "\n",
            "theft_detector = SuspiciousUsageDetector()\n",
            "eval_df = comp_df.copy()\n",
            "eval_df['is_anomaly'] = df_iso.loc[eval_df.index, 'is_anomaly']\n",
            "\n",
            "audit_stream = theft_detector.analyze_timeseries_stream(eval_df)\n",
            "print(\"Audit Distribution:\")\n",
            "print(audit_stream['Status_Badge'].value_counts())\n",
            "\n",
            "# Display latest flagged events\n",
            "flagged = audit_stream[audit_stream['Status_Level'].isin(['WARNING', 'HIGH_SUSPICION'])].head(10)\n",
            "flagged[['Expected_kWh', 'Actual_kWh', 'Deviation_Pct', 'Suspicion_Score', 'Status_Badge', 'Action']]"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "## Module 12: Project Summary & Key Takeaways\n",
            "\n",
            "| Component | Methodology | Metric / Result |\n",
            "|---|---|---|\n",
            "| **Load Forecasting** | Linear Regression & Deep MLP | $R^2 = 0.5620$, $\\text{RMSE} = 0.4836\\text{ kWh}$ |\n",
            "| **Demand Classification** | Logistic Regression & SVM | $>98.5\\%$ Accuracy |\n",
            "| **Usage Profiling** | K-Means & PCA | 3 distinct operational modes, $63.5\\%$ 2D variance |\n",
            "| **Anomaly Detection** | Isolation Forest | $3.0\\%$ high-dimensional outlier isolation |\n",
            "| **Dynamic Billing** | Tiered Slab Engine | Configurable slab rates, duty & fixed charge computation |\n",
            "| **Power Theft Alert** | 6-Indicator Fusion | Consecutive reading verification with inspection guidance |\n",
            "\n",
            "### Viva Highlights\n",
            "1. **Decision Support**: The system flags *Possible Suspicious Usage – Inspection Required* to assist human inspectors.\n",
            "2. **False Alarm Reduction**: Consecutive anomaly filtering ensures isolated fluctuations do not trigger high alerts."
        ]
    }
]

notebook_dict = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13.14"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

os.makedirs('notebooks', exist_ok=True)
notebook_path = os.path.join('notebooks', 'Electricity_Load_Forecasting.ipynb')

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(notebook_dict, f, indent=1)

print(f"Jupyter Notebook successfully written to: {notebook_path}")
