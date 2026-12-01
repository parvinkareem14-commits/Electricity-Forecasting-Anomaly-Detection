# ⚡ SMART ELECTRICITY MONITOR
### Smart Electricity Load Forecasting, Consumption Monitoring, Bill Analysis & Power Theft Alert System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn%20%7C%20Deep%20Learning-orange.svg)](https://scikit-learn.org/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)](https://streamlit.io/)

A practical, real-world monitoring and decision-support system designed for **Households, Apartments, Commercial Shops, Small Businesses, and Electricity Utility Inspection Teams**.

---

## 📌 1. Real-Life Problem & Objective

Traditional electricity monitoring suffers from severe practical limitations:
1. **Unmonitored Consumption**: Consumers receive unexpected high electricity bills without understanding diurnal peak drivers.
2. **Undetected Anomalies**: Sudden equipment faults, insulation leaks, or wiring issues go unnoticed for months.
3. **Revenue Loss & Meter Tampering**: Unauthorized load taps, meter bypasses, and shunts cause significant commercial losses for power distribution companies.
4. **Lack of Predictive Foresight**: Future electricity demand is rarely estimated in advance to assist grid planning or household budgeting.

### System Solution:
This system provides an automated decision-support pipeline that forecasts future demand, calculates dynamic tiered bills, detects multi-dimensional anomalies, and flags **"Possible Power Theft / Suspicious Consumption – Inspection Required"** to guide authorized utility personnel.

---

## 🔄 2. Real-Life System Flow

```text
Electricity Consumption Data (Raw Sensor Stream)
                     ↓
       Data Cleaning & Resampling (Hourly / Daily)
                     ↓
           Real-Time Consumption Monitoring
                     ↓
       Load Forecasting (Linear Regression & Deep NN)
                     ↓
            Expected Load Baseline Calculation
                     ↓
     Actual vs. Expected Comparison & Discrepancy Plot
                     ↓
   Deviation % = ((Actual - Expected) / Expected) × 100
                     ↓
      Multi-Parameter Anomaly Detection (Isolation Forest)
                     ↓
        Dynamic Bill Estimation & Period Comparison
                     ↓
   6-Indicator Suspicious Usage & Potential Theft Engine
                     ↓
        Consecutive Multi-Reading Alert Verification
                     ↓
    🚨 Tiered Alert Generation (🟢 Normal / 🟡 Warning / 🔴 High Suspicion)
                     ↓
       Actionable Human/Utility Inspection Recommendations
```

---

## 🗂️ 3. Project Directory Structure

```text
Electricity_Project/
│
├── dataset/
│   └── household_power_consumption.txt      # Real UCI Household Dataset (2,075,259 records)
│
├── notebooks/
│   └── Electricity_Load_Forecasting.ipynb   # Complete step-by-step Jupyter Notebook
│
├── outputs/
│   ├── plots/                               # 21 high-resolution generated analytical plots
│   │   ├── module2_time_series_trend.png
│   │   ├── module2_hourly_consumption.png
│   │   ├── module2_daily_consumption.png
│   │   ├── module2_monthly_consumption.png
│   │   ├── module2_usage_distribution.png
│   │   ├── module2_correlation_heatmap.png
│   │   ├── module3_linear_regression_trend.png
│   │   ├── module3_linear_regression_scatter.png
│   │   ├── expected_vs_actual_suspicious.png # Discrepancy plot with flagged anomalies
│   │   ├── logistic_regression_confusion_matrix.png
│   │   ├── support_vector_machine_confusion_matrix.png
│   │   ├── module6_kmeans_elbow_method.png
│   │   ├── module6_kmeans_clusters_scatter.png
│   │   ├── module6_cluster_distribution.png
│   │   ├── module7_pca_2d_projection.png
│   │   ├── module8_nn_loss_curve.png
│   │   ├── module8_nn_forecast_trend.png
│   │   ├── module9_anomalies_highlighted.png
│   │   └── module9_anomaly_record_counts.png
│   └── pipeline_metrics.json               # Exported model evaluation and audit metrics
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py                # Dataset detection, cleaning & feature engineering
│   ├── eda.py                               # 6 comprehensive EDA visual plots
│   ├── forecasting.py                       # Linear Regression, expected load & deviation analysis
│   ├── classification.py                    # Logistic Regression & SVM with confusion matrices
│   ├── clustering.py                        # K-Means clustering, Elbow curve & 2D PCA
│   ├── neural_network.py                    # Deep Neural Network (MLP) for non-linear load
│   ├── anomaly_detection.py                 # Statistical Z-score & Isolation Forest engines
│   ├── bill_calculator.py                   # Dynamic tiered slab billing & cycle comparison
│   └── theft_detector.py                    # 6-Indicator suspicious usage & theft detection
│
├── app.py                                   # Industrial Streamlit Web Dashboard
├── main.py                                  # CLI runner to execute full monitoring pipeline
├── create_notebook.py                       # Notebook generation script
├── requirements.txt                         # Project dependencies
└── README.md                                # Full documentation & viva preparation
```

---

## 🚀 4. Installation & Quickstart

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Machine Learning Pipeline (CLI)
Executes all modules end-to-end and saves all plots and metrics:
```bash
python main.py
```

### Step 3: Launch the Interactive Web Dashboard
```bash
python -m streamlit run app.py
```

### Step 4: Open Jupyter Notebook
```bash
python -m jupyter notebook notebooks/Electricity_Load_Forecasting.ipynb
```

---

## 💡 5. Core System Modules

### Module 1: Smart Monitoring & Top KPI Banner
- Displays live KPI metrics: **Today's Load (kWh)**, **Expected Load (kWh)**, **Current Deviation %**, **Monthly Total (kWh)**, **Estimated Bill (₹)**, and **Anomaly Status**.
- Diurnal 24-hour cycle analysis with automatic peak detection (`6:00 PM – 9:00 PM`).

### Module 2: Load Forecasting & Expected vs. Actual Analysis
- Forecasts next-hour and next-day demand using autoregressive lag representations.
- Computes percentage deviation:
  $$\text{Deviation } \% = \left(\frac{\text{Actual} - \text{Expected}}{\text{Expected}}\right) \times 100$$
- Visualizes metered vs. expected consumption with severe under-consumption observations highlighted in red.

### Module 3: Dynamic Bill Engine (`src/bill_calculator.py`)
- Configurable tiered tariff slabs (e.g. 0-100 kWh @ ₹4.50, 101-300 kWh @ ₹6.50, >300 kWh @ ₹8.00).
- Calculates energy charge, fixed service charges, and electricity duty.
- Compares Current vs. Previous 30-day billing cycle (kWh change and bill impact).

### Module 4: 6-Indicator Suspicious Usage & Potential Power Theft Engine (`src/theft_detector.py`)
Fuses 6 independent signals:
1. **Expected vs. Actual Load Deviation**: Flags sharp drops ($\le -50\%$).
2. **Isolation Forest Anomaly Engine**: Identifies high-dimensional outliers.
3. **Logistic Regression State Classifier**: Detects operating mode mismatch.
4. **Support Vector Machine (SVM)**: Evaluates non-linear boundary compliance.
5. **K-Means Cluster Incongruence**: Detects subnormal usage inconsistent with active hours.
6. **Financial / Bill Discrepancy Impact**: Computes unmetered revenue gap.

### Module 5: Anti-False-Alarm Alert Protocol
- A single isolated blip triggers a `🟡 WARNING` (Monitor).
- A `🔴 HIGH SUSPICION` alert requires **$\ge 2$ consecutive abnormal hours** or extreme multi-model consensus ($\ge 75$ score).
- Provides actionable human-inspection recommendations:
  > *"Repeated abnormal readings detected with high negative deviation. Verify meter readings, connected loads, and wiring through an authorized inspection."*

### Module 6: Live Meter Simulation & Scenario Testing (`app.py` Tab 8)
- Interactive simulation testing sandbox watermarked with `SIMULATION TESTING SANDBOX – ISOLATED FROM HISTORICAL METER DATABASE`.
- Lets you demonstrate normal operation ($2.5\text{ kWh} \to 2.4\text{ kWh}$) $\to$ `🟢 NORMAL`, followed by repeated meter bypass drop ($2.7\text{ kWh} \to 0.5\text{ kWh}$, $2.8\text{ kWh} \to 0.4\text{ kWh}$) $\to$ triggers `🚨 POSSIBLE SUSPICIOUS USAGE`.

---

## 📈 6. Summary of Real-Dataset Model Benchmarks

| Module | Model / Algorithm | Metric 1 | Metric 2 | Metric 3 |
|---|---|---|---|---|
| **Forecasting** | Linear Regression | $R^2 = 0.4980$ | $\text{MAE} = 0.3663\text{ kW}$ | $\text{RMSE} = 0.5177\text{ kW}$ |
| **Forecasting** | Deep Neural Network (MLP) | $R^2 = 0.5575$ | $\text{MAE} = 0.3339\text{ kW}$ | $\text{RMSE} = 0.4861\text{ kW}$ |
| **Classification** | Logistic Regression | $\text{Accuracy} = 99.62\%$ | $\text{Precision} = 0.9953$ | $\text{F1-Score} = 0.9925$ |
| **Classification** | Support Vector Machine (SVM) | $\text{Accuracy} = 98.41\%$ | $\text{Precision} = 0.9750$ | $\text{F1-Score} = 0.9680$ |
| **Clustering** | K-Means ($K=3$) | Standby ($61.3\%$) | Active ($32.2\%$) | Peak Surge ($6.6\%$) |
| **PCA** | 2D Principal Components | $\text{PC1} = 48.48\%$ | $\text{PC2} = 15.04\%$ | $\text{Total 2D} = 63.52\%$ |
| **Anomaly Engine** | Isolation Forest | $\text{Outliers} = 3.00\%$ | $\text{Count} = 1,038\text{ records}$ | Multi-attribute isolation |

---

## 🎓 7. College Viva Questions & Answers

### Q1: Why does the system say "Possible Suspicious Usage" rather than "Confirmed Theft"?
> **Answer:** Machine learning models detect statistical deviations and pattern discrepancies. A sudden drop in power consumption could be caused by residents going on vacation, a faulty appliance, or sensor drift, as well as unauthorized bypass. Declaring confirmed theft requires physical, authorized on-site inspection. The system acts as a reliable decision-support tool.

### Q2: How does the system prevent false alarms?
> **Answer:** We implemented a **consecutive multi-reading verification filter**. An isolated single-hour dip only triggers a `🟡 WARNING (Monitor)`. A `🔴 HIGH SUSPICION (Inspection Required)` alert is only triggered when abnormal under-consumption persists across $\ge 2$ consecutive hours combined with multi-model consensus.

### Q3: How is Expected Load computed?
> **Answer:** Expected load is generated using an autoregressive time-series regression model trained on past consumption lags (`lag_1`, `lag_2`, `lag_24`), 24-hour moving statistics, and calendar features (hour, day of week, month).

### Q4: How is the deviation percentage calculated?
> **Answer:**
> $$\text{Deviation } \% = \left(\frac{\text{Actual} - \text{Expected}}{\text{Expected}}\right) \times 100$$
> Negative values indicate under-metered or dropped consumption, while positive values represent unexpected load surges.
