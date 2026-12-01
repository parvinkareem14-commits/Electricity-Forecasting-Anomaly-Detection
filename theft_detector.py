"""
Suspicious Electricity Usage and Potential Power Theft Detection Engine.
Combines multiple analytical and ML indicators:
1. Expected vs. Actual Load Deviation
2. Statistical & ML Anomaly Detection (Z-score / Isolation Forest)
3. Logistic Regression Classification
4. Support Vector Machine (SVM) Classification
5. K-Means Usage Clustering Pattern Mismatch
6. Bill & Consumption Discrepancies

Features consecutive abnormal reading filtering to reduce false alarms,
assigns tiered Suspicion Levels, and outputs actionable human inspection recommendations.
"""

import numpy as np
import pandas as pd


class SuspiciousUsageDetector:
    """
    Multi-Indicator Suspicious Consumption & Potential Power Theft Analyzer.
    """
    
    def __init__(
        self,
        deviation_warning_thresh=-40.0,
        deviation_high_thresh=-65.0,
        consecutive_steps_required=2
    ):
        self.deviation_warning_thresh = deviation_warning_thresh
        self.deviation_high_thresh = deviation_high_thresh
        self.consecutive_steps_required = consecutive_steps_required

    @staticmethod
    def calculate_deviation(actual, expected):
        """
        Computes Deviation % = ((Actual - Expected) / Expected) * 100
        """
        if expected <= 0.001:
            return 0.0, 0.0
        diff = actual - expected
        pct = (diff / expected) * 100.0
        return round(diff, 3), round(pct, 2)

    def evaluate_single_observation(
        self,
        actual_kwh,
        expected_kwh,
        is_anomaly=0,
        logreg_pred=0,
        svm_pred=0,
        cluster_id=0,
        rate_per_kwh=6.50
    ):
        """
        Evaluates a single time-step across 6 indicators.
        """
        diff_kwh, dev_pct = self.calculate_deviation(actual_kwh, expected_kwh)
        
        # Indicator Scores (0 = Normal, 1 = Suspicious / Flagged)
        indicators = {}
        
        # Indicator 1: Severe Negative Deviation (Meter drop / bypass signature)
        # Or severe positive surge unexplained by historical trend
        if dev_pct <= self.deviation_high_thresh:
            ind1_score = 1.0
            ind1_reason = f"Severe Load Drop: {dev_pct:.1f}% below expected model baseline"
        elif dev_pct <= self.deviation_warning_thresh or dev_pct >= 80.0:
            ind1_score = 0.5
            ind1_reason = f"Significant Load Deviation: {dev_pct:.1f}% from expected"
        else:
            ind1_score = 0.0
            ind1_reason = "Load deviation within normal tolerance"
        indicators['Load_Deviation'] = {'score': ind1_score, 'detail': ind1_reason}

        # Indicator 2: Anomaly Detection Engine (Isolation Forest / Z-score)
        indicators['Anomaly_Engine'] = {
            'score': 1.0 if is_anomaly == 1 else 0.0,
            'detail': 'Statistical / Isolation Forest Outlier Flagged' if is_anomaly == 1 else 'Within expected distribution'
        }

        # Indicator 3: Logistic Regression Classifier
        indicators['Logistic_Regression'] = {
            'score': 0.8 if logreg_pred == 1 else 0.0,
            'detail': 'Classifier Flagged High / Abnormal Demand State' if logreg_pred == 1 else 'Normal state predicted'
        }

        # Indicator 4: Support Vector Machine (SVM)
        indicators['SVM_Classifier'] = {
            'score': 0.8 if svm_pred == 1 else 0.0,
            'detail': 'SVM Boundary Identified Irregular State' if svm_pred == 1 else 'SVM Normal'
        }

        # Indicator 5: K-Means Cluster Pattern
        # Cluster 1 is typically idle/standby, Cluster 2 is heavy surge
        indicators['Cluster_Pattern'] = {
            'score': 0.5 if (dev_pct < -50 and cluster_id != 1) or (dev_pct > 60 and cluster_id == 2) else 0.0,
            'detail': f'K-Means Cluster {cluster_id} profile evaluated'
        }

        # Indicator 6: Bill / Financial Impact
        bill_impact = abs(diff_kwh) * rate_per_kwh
        indicators['Bill_Impact'] = {
            'score': 0.5 if bill_impact > 15.0 else 0.0,
            'detail': f"Estimated Discrepancy Impact: ₹{bill_impact:.2f}"
        }

        # Aggregate Weighted Suspicion Score (0 to 100)
        total_score = (
            (ind1_score * 35.0) +
            (indicators['Anomaly_Engine']['score'] * 20.0) +
            (indicators['Logistic_Regression']['score'] * 15.0) +
            (indicators['SVM_Classifier']['score'] * 15.0) +
            (indicators['Cluster_Pattern']['score'] * 10.0) +
            (indicators['Bill_Impact']['score'] * 5.0)
        )

        return {
            'Actual_kWh': round(actual_kwh, 3),
            'Expected_kWh': round(expected_kwh, 3),
            'Difference_kWh': diff_kwh,
            'Deviation_Pct': dev_pct,
            'Bill_Impact': round(bill_impact, 2),
            'Suspicion_Score': round(total_score, 2),
            'Indicators': indicators
        }

    def analyze_timeseries_stream(
        self,
        df_merged,
        actual_col='Actual',
        expected_col='Expected',
        anomaly_col='is_anomaly',
        rate_per_kwh=6.50
    ):
        """
        Analyzes a sequence of historical or streaming observations,
        applying consecutive multi-reading verification to prevent random false alarms.
        """
        results = []
        consecutive_anomalous_count = 0

        for idx, row in df_merged.iterrows():
            act = float(row[actual_col])
            exp = float(row[expected_col])
            ano = int(row[anomaly_col]) if anomaly_col in row else 0
            logreg = int(row['logreg_pred']) if 'logreg_pred' in row else 0
            svm = int(row['svm_pred']) if 'svm_pred' in row else 0
            cluster = int(row['cluster']) if 'cluster' in row else 0

            obs_eval = self.evaluate_single_observation(
                actual_kwh=act,
                expected_kwh=exp,
                is_anomaly=ano,
                logreg_pred=logreg,
                svm_pred=svm,
                cluster_id=cluster,
                rate_per_kwh=rate_per_kwh
            )

            # Check if current observation is flagged as suspicious
            is_step_abnormal = (obs_eval['Deviation_Pct'] <= self.deviation_warning_thresh) or (obs_eval['Suspicion_Score'] >= 45.0)

            if is_step_abnormal:
                consecutive_anomalous_count += 1
            else:
                consecutive_anomalous_count = 0

            # Tiered Decision Logic:
            # Requires repeated abnormal readings (consecutive >= 2) OR extreme multi-indicator score >= 75
            if consecutive_anomalous_count >= self.consecutive_steps_required or obs_eval['Suspicion_Score'] >= 75.0:
                status_level = "HIGH_SUSPICION"
                status_badge = "🔴 HIGH SUSPICION"
                status_title = "Possible Power Theft / Suspicious Consumption – Inspection Required"
                action_text = "Inspect meter connection and consumption pattern"
                recommendation = (
                    "Repeated abnormal readings detected with high negative/positive deviation. "
                    "Verify meter physical integrity, wiring, and connected appliance loads through an authorized inspection."
                )
            elif is_step_abnormal or consecutive_anomalous_count == 1 or obs_eval['Suspicion_Score'] >= 30.0:
                status_level = "WARNING"
                status_badge = "🟡 WARNING"
                status_title = "Abnormal Load Variation – Monitor Consumption"
                action_text = "Monitor"
                recommendation = "Isolated deviation detected. Monitor electricity consumption during peak hours."
            else:
                status_level = "NORMAL"
                status_badge = "🟢 NORMAL"
                status_title = "Normal Consumption"
                action_text = "—"
                recommendation = "Consumption is within the expected normal range."

            obs_eval['Timestamp'] = idx
            obs_eval['Status_Level'] = status_level
            obs_eval['Status_Badge'] = status_badge
            obs_eval['Status_Title'] = status_title
            obs_eval['Action'] = action_text
            obs_eval['Recommendation'] = recommendation
            obs_eval['Consecutive_Anomalous_Steps'] = consecutive_anomalous_count

            results.append(obs_eval)

        results_df = pd.DataFrame(results)
        if 'Timestamp' in results_df.columns:
            results_df.set_index('Timestamp', inplace=True)

        return results_df
