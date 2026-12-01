"""
Forecasting Module for Electricity Load Forecasting.
Implements Linear Regression, Expected vs. Actual deviation analysis,
and multi-step future demand forecasting.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def prepare_forecasting_data(df, target_col='Global_active_power', test_ratio=0.2):
    """
    Prepares lag and temporal features for time-series forecasting,
    and performs a sequential train-test split to prevent data leakage.
    """
    df_feat = df.copy()
    
    # 1. Lag Features (autocorrelation values: past 1 hour, 2 hours, 3 hours, 24 hours)
    df_feat['lag_1'] = df_feat[target_col].shift(1)
    df_feat['lag_2'] = df_feat[target_col].shift(2)
    df_feat['lag_3'] = df_feat[target_col].shift(3)
    df_feat['lag_24'] = df_feat[target_col].shift(24)
    
    # 2. Rolling window features (past 6-hour and 24-hour moving averages and std)
    df_feat['rolling_mean_6'] = df_feat[target_col].shift(1).rolling(window=6).mean()
    df_feat['rolling_mean_24'] = df_feat[target_col].shift(1).rolling(window=24).mean()
    df_feat['rolling_std_24'] = df_feat[target_col].shift(1).rolling(window=24).std()
    
    # Drop rows with NaN resulting from shifts
    df_feat = df_feat.dropna().copy()
    
    # Feature columns
    feature_cols = [
        'lag_1', 'lag_2', 'lag_3', 'lag_24',
        'rolling_mean_6', 'rolling_mean_24', 'rolling_std_24',
        'Hour', 'Day_of_Week', 'Month', 'Is_Weekend'
    ]
    feature_cols = [col for col in feature_cols if col in df_feat.columns]
    
    X = df_feat[feature_cols]
    y = df_feat[target_col]
    
    # Time-series sequential split
    split_idx = int(len(df_feat) * (1 - test_ratio))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    dates_train = df_feat.index[:split_idx]
    dates_test = df_feat.index[split_idx:]
    
    return X_train, X_test, y_train, y_test, dates_train, dates_test, feature_cols


def train_linear_regression(X_train, y_train):
    """
    Trains a Linear Regression model for load forecasting.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_forecasting_model(model, X_test, y_test):
    """
    Computes regression evaluation metrics: R2, MAE, MSE, RMSE.
    """
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    
    metrics = {
        'R2_Score': float(r2),
        'MAE': float(mae),
        'MSE': float(mse),
        'RMSE': float(rmse)
    }
    return metrics, y_pred


def calculate_expected_vs_actual(dates_test, y_test, y_pred, warning_thresh=-40.0, high_thresh=-65.0):
    """
    Calculates expected vs. actual values and deviation percentages:
    Deviation % = ((Actual - Expected) / Expected) * 100
    """
    comp_df = pd.DataFrame({
        'Actual': y_test.values,
        'Expected': np.clip(y_pred, 0.05, None)  # Prevent division by zero
    }, index=dates_test)

    comp_df['Difference'] = comp_df['Actual'] - comp_df['Expected']
    comp_df['Deviation_Pct'] = ((comp_df['Difference']) / comp_df['Expected']) * 100.0

    # Categorize Deviation Status
    status_list = []
    for dev in comp_df['Deviation_Pct']:
        if dev <= high_thresh:
            status_list.append('🚨 Severe Load Drop (Potential Bypass / Anomaly)')
        elif dev <= warning_thresh:
            status_list.append('⚠️ Significant Under-Consumption')
        elif dev >= 75.0:
            status_list.append('⚠️ High Load Surge')
        else:
            status_list.append('🟢 Normal Expected Range')

    comp_df['Status'] = status_list
    return comp_df


def plot_forecasting_results(dates_test, y_test, y_pred, save_dir=None, num_samples=300):
    """
    Generates Actual vs. Predicted and Forecasting Trend plots.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    y_test_sub = pd.Series(y_test[:num_samples].values, index=dates_test[:num_samples])
    y_pred_sub = pd.Series(y_pred[:num_samples], index=dates_test[:num_samples])
    
    # 1. Forecasting Trend Plot
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    ax1.plot(y_test_sub.index, y_test_sub.values, label='Actual Load (kW)', color='#1f77b4', lw=2, alpha=0.85)
    ax1.plot(y_pred_sub.index, y_pred_sub.values, label='Linear Regression Forecast (kW)', color='#ff7f0e', lw=2, linestyle='--')
    ax1.set_title('Electricity Load Forecasting: Actual vs. Predicted Load Trend', fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel('Timestamp', fontsize=12)
    ax1.set_ylabel('Global Active Power (kW)', fontsize=12)
    ax1.legend(loc='upper right', frameon=True, fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # 2. Actual vs Predicted Scatter
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    ax2.scatter(y_test.values, y_pred, color='#2ca02c', alpha=0.3, edgecolors='none', s=20)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', lw=2, label='Perfect Fit ($y=x$)')
    ax2.set_title('Linear Regression: Actual vs. Predicted Scatter', fontsize=14, fontweight='bold', pad=12)
    ax2.set_xlabel('Actual Global Active Power (kW)', fontsize=12)
    ax2.set_ylabel('Predicted Global Active Power (kW)', fontsize=12)
    ax2.legend(loc='upper left', frameon=True, fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, 'module3_linear_regression_trend.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, 'module3_linear_regression_scatter.png'), dpi=300)
        
    return fig1, fig2


def plot_expected_vs_actual_with_suspicious(comp_df, save_dir=None, num_samples=300):
    """
    Renders Expected vs Actual Electricity Consumption graph with suspicious observations clearly visible.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    sub_df = comp_df.iloc[:num_samples].copy()
    suspicious_mask = (sub_df['Deviation_Pct'] <= -40.0) | (sub_df['Deviation_Pct'] >= 75.0)
    suspicious_points = sub_df[suspicious_mask]
    
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(sub_df.index, sub_df['Expected'], label='Expected Load Baseline (kWh)', color='#2ca02c', lw=2, linestyle='--')
    ax.plot(sub_df.index, sub_df['Actual'], label='Actual Metered Consumption (kWh)', color='#1f77b4', lw=2, alpha=0.8)
    
    if len(suspicious_points) > 0:
        ax.scatter(
            suspicious_points.index,
            suspicious_points['Actual'],
            color='#d62728',
            s=55,
            edgecolors='black',
            linewidths=1.0,
            label='Suspicious Deviation Observation',
            zorder=6
        )
        
    ax.set_title('Expected vs. Actual Electricity Consumption with Flagged Discrepancies', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Date / Time', fontsize=12)
    ax.set_ylabel('Electricity Consumption (kWh)', fontsize=12)
    ax.legend(loc='upper right', frameon=True, fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, 'expected_vs_actual_suspicious.png'), dpi=300)
        
    return fig
