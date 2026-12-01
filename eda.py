"""
Exploratory Data Analysis (EDA) Module for Electricity Consumption.
Generates comprehensive visualization charts for:
1. Electricity consumption over time.
2. Hourly electricity consumption (diurnal profile).
3. Daily / Day-of-week consumption patterns.
4. Monthly / Seasonal consumption patterns.
5. Electricity usage distribution & boxplot.
6. Correlation heatmap of electrical variables.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def generate_eda_visualizations(df_cleaned, df_hourly, save_dir=None):
    """
    Generates and saves all required Module 2 EDA figures.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    figures = {}
    
    # 1. Electricity Consumption Over Time
    fig1, ax1 = plt.subplots(figsize=(14, 6))
    df_daily = df_cleaned['Global_active_power'].resample('D').mean()
    ax1.plot(df_daily.index, df_daily.values, color='#1f77b4', lw=1.5, label='Daily Average Active Power (kW)')
    # Rolling 30-day moving average
    rolling_30d = df_daily.rolling(window=30, center=True).mean()
    ax1.plot(rolling_30d.index, rolling_30d.values, color='#ff7f0e', lw=2.5, label='30-Day Moving Trend')
    ax1.set_title('Household Electricity Consumption Trend Over Time', fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Global Active Power (kW)', fontsize=12)
    ax1.legend(loc='upper right', frameon=True, fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    figures['time_trend'] = fig1
    
    # 2. Hourly Electricity Consumption (Diurnal Profile)
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    hourly_avg = df_hourly.groupby('Hour')['Global_active_power'].agg(['mean', 'std'])
    ax2.plot(hourly_avg.index, hourly_avg['mean'], marker='o', color='#2ca02c', lw=2.5, label='Average Hourly Load')
    ax2.fill_between(
        hourly_avg.index,
        hourly_avg['mean'] - hourly_avg['std'],
        hourly_avg['mean'] + hourly_avg['std'],
        color='#2ca02c', alpha=0.2, label='±1 Std Deviation'
    )
    ax2.set_title('Average Hourly Electricity Consumption (Diurnal Cycle)', fontsize=14, fontweight='bold', pad=12)
    ax2.set_xlabel('Hour of the Day (0-23)', fontsize=12)
    ax2.set_ylabel('Average Global Active Power (kW)', fontsize=12)
    ax2.set_xticks(range(0, 24))
    ax2.legend(loc='upper left', frameon=True, fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    figures['hourly_profile'] = fig2
    
    # 3. Daily Electricity Consumption (Day of Week)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    sns.boxplot(
        data=df_hourly,
        x='Day_Name',
        y='Global_active_power',
        order=day_order,
        hue='Day_Name',
        palette='Blues_d',
        legend=False,
        ax=ax3,
        showfliers=False
    )
    ax3.set_title('Daily Electricity Consumption Distribution by Day of the Week', fontsize=14, fontweight='bold', pad=12)
    ax3.set_xlabel('Day of Week', fontsize=12)
    ax3.set_ylabel('Global Active Power (kW)', fontsize=12)
    ax3.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    figures['daily_profile'] = fig3
    
    # 4. Monthly Electricity Consumption (Seasonal Variation)
    fig4, ax4 = plt.subplots(figsize=(10, 5))
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_avg = df_hourly.groupby('Month')['Global_active_power'].mean()
    m_labels = [month_names[m-1] for m in monthly_avg.index]
    sns.barplot(x=m_labels, y=monthly_avg.values, hue=m_labels, palette='magma', legend=False, ax=ax4)
    ax4.set_title('Average Monthly Electricity Consumption (Seasonal Analysis)', fontsize=14, fontweight='bold', pad=12)
    ax4.set_xlabel('Month', fontsize=12)
    ax4.set_ylabel('Mean Active Power (kW)', fontsize=12)
    for i, v in enumerate(monthly_avg.values):
        ax4.text(i, v + 0.02, f'{v:.2f}', ha='center', fontweight='bold', fontsize=10)
    ax4.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    figures['monthly_profile'] = fig4
    
    # 5. Electricity Usage Distribution (Histogram + KDE)
    fig5, ax5 = plt.subplots(figsize=(10, 5))
    sns.histplot(df_hourly['Global_active_power'], kde=True, color='#9467bd', bins=50, ax=ax5, stat='density')
    mean_val = df_hourly['Global_active_power'].mean()
    median_val = df_hourly['Global_active_power'].median()
    ax5.axvline(mean_val, color='red', linestyle='--', lw=2, label=f'Mean: {mean_val:.2f} kW')
    ax5.axvline(median_val, color='green', linestyle='-', lw=2, label=f'Median: {median_val:.2f} kW')
    ax5.set_title('Electricity Usage Distribution and Probability Density', fontsize=14, fontweight='bold', pad=12)
    ax5.set_xlabel('Global Active Power (kW)', fontsize=12)
    ax5.set_ylabel('Density', fontsize=12)
    ax5.legend(frameon=True, fontsize=11)
    ax5.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    figures['distribution'] = fig5
    
    # 6. Correlation Heatmap
    fig6, ax6 = plt.subplots(figsize=(9, 7))
    corr_cols = [
        'Global_active_power', 'Global_reactive_power', 'Voltage',
        'Global_intensity', 'Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3'
    ]
    corr_cols = [c for c in corr_cols if c in df_cleaned.columns]
    corr_matrix = df_cleaned[corr_cols].corr()
    
    sns.heatmap(
        corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1,
        square=True, ax=ax6, annot_kws={"size": 10, "weight": "bold"}
    )
    ax6.set_title('Correlation Heatmap of Electrical Parameters', fontsize=14, fontweight='bold', pad=12)
    plt.tight_layout()
    figures['correlation_heatmap'] = fig6
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, 'module2_time_series_trend.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, 'module2_hourly_consumption.png'), dpi=300)
        fig3.savefig(os.path.join(save_dir, 'module2_daily_consumption.png'), dpi=300)
        fig4.savefig(os.path.join(save_dir, 'module2_monthly_consumption.png'), dpi=300)
        fig5.savefig(os.path.join(save_dir, 'module2_usage_distribution.png'), dpi=300)
        fig6.savefig(os.path.join(save_dir, 'module2_correlation_heatmap.png'), dpi=300)
        
    return figures
