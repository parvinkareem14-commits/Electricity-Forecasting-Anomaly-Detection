"""
Anomaly Detection Module for Electricity Consumption.
Implements:
1. Statistical Z-score and IQR-based anomaly detection.
2. Unsupervised Machine Learning anomaly detection using Isolation Forest.
3. Visualization of abnormal spikes, distribution comparisons, and frequency statistics.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies_zscore(df, target_col='Global_active_power', z_threshold=3.0):
    """
    Identifies statistical anomalies using the Standard Z-score method (|Z| > threshold).
    """
    df_res = df.copy()
    mean = df_res[target_col].mean()
    std = df_res[target_col].std()
    
    df_res['z_score'] = (df_res[target_col] - mean) / std
    df_res['is_anomaly_zscore'] = (df_res['z_score'].abs() > z_threshold).astype(int)
    
    anomaly_count = int(df_res['is_anomaly_zscore'].sum())
    total_count = len(df_res)
    anomaly_pct = (anomaly_count / total_count) * 100
    
    summary = {
        'Method': 'Statistical Z-score',
        'Threshold': f'|Z| > {z_threshold}',
        'Total_Records': total_count,
        'Normal_Records': total_count - anomaly_count,
        'Anomaly_Records': anomaly_count,
        'Anomaly_Percentage': float(anomaly_pct),
        'Explanation': (
            f"Consumption points located more than {z_threshold} standard deviations from the historical mean "
            f"are flagged as statistical outliers (potential unusual usage surges or sensor spikes)."
        )
    }
    return df_res, summary


def detect_anomalies_isolation_forest(df, contamination=0.03, random_state=42):
    """
    Identifies multidimensional anomalies using the Unsupervised Isolation Forest algorithm.
    """
    df_res = df.copy()
    
    feature_cols = [
        'Global_active_power',
        'Global_reactive_power',
        'Voltage',
        'Global_intensity',
        'Sub_metering_1',
        'Sub_metering_2',
        'Sub_metering_3'
    ]
    feature_cols = [c for c in feature_cols if c in df_res.columns]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_res[feature_cols])
    
    iso = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100
    )
    
    # IsolationForest returns -1 for anomalies and 1 for normal data points
    preds = iso.fit_predict(X_scaled)
    df_res['anomaly_score'] = iso.decision_function(X_scaled)
    df_res['is_anomaly'] = (preds == -1).astype(int)
    
    anomaly_count = int((df_res['is_anomaly'] == 1).sum())
    total_count = len(df_res)
    anomaly_pct = (anomaly_count / total_count) * 100
    
    summary = {
        'Method': 'Isolation Forest (Machine Learning)',
        'Contamination_Rate': contamination,
        'Total_Records': total_count,
        'Normal_Records': total_count - anomaly_count,
        'Anomaly_Records': anomaly_count,
        'Anomaly_Percentage': float(anomaly_pct),
        'Explanation': (
            f"Isolation Forest isolates anomalies by randomly selecting a feature and split value. "
            f"Data points with shorter path lengths in the ensemble trees are marked as anomalous patterns "
            f"({contamination*100:.1f}% expected contamination)."
        )
    }
    return df_res, summary


def plot_anomaly_results(df_anomaly, target_col='Global_active_power', save_dir=None, sample_window=500):
    """
    Generates:
    1. Electricity consumption graph with anomalies highlighted in red
    2. Normal vs. Anomaly bar chart
    3. Anomaly distribution comparison plot
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Highlighted Time-Series Plot (subset for clear visualization)
    df_sub = df_anomaly.tail(sample_window)
    anomalies_sub = df_sub[df_sub['is_anomaly'] == 1]
    
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    ax1.plot(df_sub.index, df_sub[target_col], color='#1f77b4', lw=1.5, label='Normal Consumption Trend', alpha=0.8)
    ax1.scatter(anomalies_sub.index, anomalies_sub[target_col], color='red', s=45, label='Detected Anomaly / Spike', zorder=5, edgecolors='black', linewidth=0.8)
    ax1.set_title('Electricity Load Time-Series with Detected Anomalies Highlighted', fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel('Timestamp', fontsize=12)
    ax1.set_ylabel('Global Active Power (kW)', fontsize=12)
    ax1.legend(loc='upper right', frameon=True, fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # 2. Normal vs Anomaly Count Bar Chart
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    counts = df_anomaly['is_anomaly'].value_counts()
    categories = ['Normal Load (0)', 'Anomaly (1)']
    values = [counts.get(0, 0), counts.get(1, 0)]
    
    bars = ax2.bar(categories, values, color=['#2ca02c', '#d62728'], width=0.5, edgecolor='black')
    ax2.set_title('Normal vs. Anomalous Consumption Record Count', fontsize=13, fontweight='bold', pad=12)
    ax2.set_ylabel('Number of Records', fontsize=11)
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f'{height:,}\n({height/len(df_anomaly)*100:.1f}%)',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=10)
    plt.tight_layout()
    
    # 3. Distribution Comparison (KDE / Histogram)
    fig3, ax3 = plt.subplots(figsize=(9, 5))
    sns.kdeplot(data=df_anomaly[df_anomaly['is_anomaly'] == 0][target_col], ax=ax3, label='Normal Profile', fill=True, color='#2ca02c', alpha=0.4)
    sns.kdeplot(data=df_anomaly[df_anomaly['is_anomaly'] == 1][target_col], ax=ax3, label='Anomalous Profile', fill=True, color='#d62728', alpha=0.4)
    ax3.set_title('Probability Distribution: Normal vs. Anomalous Load Consumption', fontsize=13, fontweight='bold', pad=12)
    ax3.set_xlabel('Global Active Power (kW)', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.legend(frameon=True, fontsize=11)
    ax3.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, 'module9_anomalies_highlighted.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, 'module9_anomaly_record_counts.png'), dpi=300)
        fig3.savefig(os.path.join(save_dir, 'module9_anomaly_distribution_comparison.png'), dpi=300)
        
    return fig1, fig2, fig3
