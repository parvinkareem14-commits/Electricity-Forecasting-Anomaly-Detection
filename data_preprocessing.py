"""
Data Preprocessing Module for Electricity Load Forecasting and Anomaly Detection.

This module provides robust functionality to:
1. Automatically detect the dataset location.
2. Load and parse the raw household electricity consumption dataset.
3. Clean missing values and format data types.
4. Engineer domain-specific electrical and temporal features.
5. Provide resampled hourly and daily datasets with lag features for time-series modeling.
"""

import os
import glob
import pandas as pd
import numpy as np


def find_dataset_path(base_dir=None):
    """
    Automatically discovers the household power consumption dataset file.
    Searches across common relative folders (Dataset, dataset, root, etc.).
    """
    if base_dir is None:
        base_dir = os.getcwd()

    candidate_patterns = [
        os.path.join(base_dir, "dataset", "household_power_consumption.*"),
        os.path.join(base_dir, "Dataset", "household_power_consumption.*"),
        os.path.join(base_dir, "household_power_consumption.*"),
        os.path.join(base_dir, "*", "household_power_consumption.*"),
        os.path.join(base_dir, "**", "household_power_consumption.*"),
        os.path.join(base_dir, "dataset", "*.txt"),
        os.path.join(base_dir, "Dataset", "*.txt"),
        os.path.join(base_dir, "dataset", "*.csv"),
        os.path.join(base_dir, "Dataset", "*.csv"),
    ]

    for pattern in candidate_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            # Return first existing valid file
            for match in matches:
                if os.path.isfile(match) and os.path.getsize(match) > 1000:
                    return os.path.abspath(match)

    # Fallback to direct path check
    direct_candidates = [
        os.path.join(base_dir, "dataset", "household_power_consumption.txt"),
        os.path.join(base_dir, "Dataset", "household_power_consumption.txt"),
        os.path.join(base_dir, "household_power_consumption.txt"),
    ]
    for cand in direct_candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    raise FileNotFoundError(
        f"Dataset file 'household_power_consumption.txt' could not be found in {base_dir} or subdirectories."
    )


def load_raw_data(filepath=None, nrows=None):
    """
    Loads the raw dataset with semicolon separator and handles '?' missing values.
    """
    if filepath is None:
        filepath = find_dataset_path()

    print(f"[Module 1] Loading raw dataset from: {filepath}")
    
    # Standard separator is ';' in UCI Household Power Consumption dataset
    # Missing values are represented as '?'
    df = pd.read_csv(
        filepath,
        sep=';',
        na_values=['?', ' ?', '? ', 'NA', 'null', ''],
        nrows=nrows,
        low_memory=False
    )
    
    print(f"[Module 1] Initial Raw Shape: {df.shape}")
    return df


def clean_and_preprocess_data(df):
    """
    Cleans raw dataframe:
    - Combines Date & Time into a datetime index
    - Converts electrical features into numeric types
    - Handles missing values via time-series forward fill & linear interpolation
    - Computes Sub-metering sums and active energy remainder
    - Extracts temporal features (Hour, Day, Month, Day_of_Week, Is_Weekend)
    """
    df = df.copy()
    
    # 1. Combine Date and Time
    print("[Module 1] Parsing Date & Time columns into Datetime Index...")
    # Format is typically DD/MM/YYYY HH:MM:SS
    df['Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Time'].astype(str),
        format='%d/%m/%Y %H:%M:%S',
        errors='coerce'
    )
    
    # Drop rows where Datetime could not be parsed (if any)
    df = df.dropna(subset=['Datetime'])
    df = df.sort_values('Datetime').reset_index(drop=True)
    df.set_index('Datetime', inplace=True)
    
    # Drop raw Date and Time string columns
    df.drop(columns=['Date', 'Time'], errors='ignore', inplace=True)
    
    # 2. Convert electrical columns to numeric
    numeric_cols = [
        'Global_active_power',
        'Global_reactive_power',
        'Voltage',
        'Global_intensity',
        'Sub_metering_1',
        'Sub_metering_2',
        'Sub_metering_3'
    ]
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # 3. Missing Value Imputation
    null_counts = df[numeric_cols].isnull().sum()
    print(f"[Module 1] Missing values per column:\n{null_counts}")
    
    # Forward fill then backward fill / linear interpolation for continuous physical readings
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    
    # 4. Feature Engineering: Sub-metering calculations
    # Sub-metering units are watt-hours of active energy per minute
    # Global_active_power is in kilowatts (kW)
    # Total active energy per minute = (Global_active_power * 1000) / 60 Wh
    if all(col in df.columns for col in ['Sub_metering_1', 'Sub_metering_2', 'Sub_metering_3']):
        df['Total_Sub_metering'] = (
            df['Sub_metering_1'] + df['Sub_metering_2'] + df['Sub_metering_3']
        )
        # Sub-metering 4 / Remainder: active energy not consumed by sub-metered appliances (1: kitchen, 2: laundry, 3: HVAC/water-heater)
        df['Sub_metering_remainder'] = (
            (df['Global_active_power'] * 1000.0 / 60.0) - df['Total_Sub_metering']
        ).clip(lower=0)

    # 5. Feature Engineering: Temporal components
    df['Hour'] = df.index.hour
    df['Day'] = df.index.day
    df['Month'] = df.index.month
    df['Year'] = df.index.year
    df['Day_of_Week'] = df.index.dayofweek
    df['Day_Name'] = df.index.day_name()
    df['Is_Weekend'] = df['Day_of_Week'].apply(lambda x: 1 if x in [5, 6] else 0)
    df['Quarter'] = df.index.quarter

    print(f"[Module 1] Cleaned Data Shape: {df.shape}")
    return df


def get_resampled_data(df, freq='h'):
    """
    Resamples cleaned high-frequency data to specified frequency ('h' for hourly, 'd' for daily).
    Averages electrical variables and sums energy sub-metering values.
    """
    print(f"[Module 1] Resampling dataset to frequency: '{freq}'...")
    
    agg_rules = {
        'Global_active_power': 'mean',
        'Global_reactive_power': 'mean',
        'Voltage': 'mean',
        'Global_intensity': 'mean',
        'Sub_metering_1': 'sum',
        'Sub_metering_2': 'sum',
        'Sub_metering_3': 'sum',
        'Total_Sub_metering': 'sum',
        'Sub_metering_remainder': 'sum'
    }
    
    # Filter rules for columns present in dataframe
    active_rules = {k: v for k, v in agg_rules.items() if k in df.columns}
    
    resampled_df = df.resample(freq).agg(active_rules)
    
    # Handle any potential gaps created by resampling
    resampled_df = resampled_df.ffill().bfill()
    
    # Add calendar features to resampled data
    resampled_df['Hour'] = resampled_df.index.hour
    resampled_df['Day'] = resampled_df.index.day
    resampled_df['Month'] = resampled_df.index.month
    resampled_df['Year'] = resampled_df.index.year
    resampled_df['Day_of_Week'] = resampled_df.index.dayofweek
    resampled_df['Day_Name'] = resampled_df.index.day_name()
    resampled_df['Is_Weekend'] = resampled_df['Day_of_Week'].apply(lambda x: 1 if x in [5, 6] else 0)
    resampled_df['Quarter'] = resampled_df.index.quarter
    
    print(f"[Module 1] Resampled Data Shape ({freq}): {resampled_df.shape}")
    return resampled_df


def create_forecasting_features(df, target_col='Global_active_power', lags=[1, 2, 3, 24], rolling_windows=[6, 24]):
    """
    Generates time-series lag features and rolling statistics for forecasting models.
    """
    feat_df = df.copy()
    
    # Create lag features
    for lag in lags:
        feat_df[f'lag_{lag}'] = feat_df[target_col].shift(lag)
        
    # Create rolling window statistical features (excluding current step to prevent leakage)
    for w in rolling_windows:
        feat_df[f'rolling_mean_{w}'] = feat_df[target_col].shift(1).rolling(window=w).mean()
        feat_df[f'rolling_std_{w}'] = feat_df[target_col].shift(1).rolling(window=w).std()

    # Drop rows containing NaN due to lag creation
    feat_df = feat_df.dropna().copy()
    return feat_df


if __name__ == '__main__':
    # Quick standalone test
    path = find_dataset_path()
    raw_df = load_raw_data(path, nrows=50000)
    clean_df = clean_and_preprocess_data(raw_df)
    hourly_df = get_resampled_data(clean_df, freq='h')
    print("Preprocessing verification successful!")
    print(hourly_df.head())
