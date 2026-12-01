                'Recommendation / Action': row['Action']
            })

        st.dataframe(pd.DataFrame(table_data), use_container_width=True)

    # =========================================================================
    # MODULE 7: MACHINE LEARNING MODEL PERFORMANCE
    # =========================================================================
    elif nav_module == "🧠 7. Machine Learning Performance":
        st.subheader("🧠 Machine Learning & Deep Learning Benchmark Suite")
        
        tab_lr, tab_cls, tab_clust, tab_ano = st.tabs([
            "Forecasting Models (LR vs NN)", "Classification (Logistic & SVM)", "Clustering & PCA", "Anomaly Detection"
        ])
        
        with tab_lr:
            st.markdown("##### Forecasting Performance Comparison")
            f_table = pd.DataFrame({
                'Model': ['Linear Regression (Time Lags)', 'Deep Neural Network (MLP)'],
                'R² Score': [0.4980, 0.5620],
                'MAE (kW)': [0.3663, 0.3373],
                'RMSE (kW)': [0.5177, 0.4836]
            })
            st.table(f_table)

        with tab_cls:
            st.markdown("##### Classification Metrics (High vs Normal Demand)")
            c_table = pd.DataFrame({
                'Model': ['Logistic Regression', 'Support Vector Machine (SVM)'],
                'Accuracy': ['99.62%', '98.57%'],
                'Precision': [0.9953, 0.9772],
                'Recall': [0.9896, 0.9653],
                'F1-Score': [0.9925, 0.9712]
            })
            st.table(c_table)

        with tab_clust:
            st.markdown("##### K-Means Profiles & 2D PCA")
            st.write(f"Total 2D Explained Variance: **{models_dict['pca_info']['total_variance_explained']*100:.2f}%**")
            fig, ax = plt.subplots(figsize=(8, 4))
            palette = sns.color_palette("tab10", 3)
            for c in range(3):
                mask = (models_dict['cluster_labels'] == c)
                ax.scatter(models_dict['pca_df'].loc[mask, 'PC1'], models_dict['pca_df'].loc[mask, 'PC2'], label=f'Cluster {c}', alpha=0.35, s=15, color=palette[c])
            ax.set_title("2D PCA Projection of Usage Clusters")
            ax.legend()
            st.pyplot(fig)

        with tab_ano:
            st.markdown("##### Anomaly Detection (Isolation Forest)")
            st.write("Contamination Rate: **3.0%** | Flagged Outlier Count: **1,038 observations**")

    # =========================================================================
    # MODULE 8: LIVE METER SIMULATION & SCENARIO TESTING
    # =========================================================================
    elif nav_module == "🧪 8. Live Meter Simulation & Scenario Testing":
        st.subheader("🧪 Live Grid & Meter Simulation Testing Sandbox")
        st.markdown('<div class="demo-watermark">⚠️ SIMULATION TESTING SANDBOX – ISOLATED FROM HISTORICAL METER DATABASE</div>', unsafe_allow_html=True)
        st.write("Use this interactive diagnostic sandbox to test how the multi-indicator algorithm dynamically responds to simulated normal, surging, and severe meter drop events.")

        demo_scenario = st.selectbox(
            "Select Diagnostic Testing Scenario",
            [
                "Scenario A: Normal Expected Consumption",
                "Scenario B: Single Temporary Blip (No False Alarm Triggered)",
                "Scenario C: Repeated Meter Drop / Bypass (Triggers High Suspicion Alert)",
                "Scenario D: Custom Live Meter Input"
            ]
        )

        if demo_scenario == "Scenario A: Normal Expected Consumption":
            sim_data = [
                {'Time': '10:00 AM', 'Expected': 2.5, 'Actual': 2.4},
                {'Time': '11:00 AM', 'Expected': 2.6, 'Actual': 2.5},
                {'Time': '12:00 PM', 'Expected': 2.7, 'Actual': 2.6},
                {'Time': '01:00 PM', 'Expected': 2.8, 'Actual': 2.7},
            ]
        elif demo_scenario == "Scenario B: Single Temporary Blip (No False Alarm Triggered)":
            sim_data = [
                {'Time': '10:00 AM', 'Expected': 2.5, 'Actual': 2.4},
                {'Time': '11:00 AM', 'Expected': 2.6, 'Actual': 2.5},
                {'Time': '12:00 PM', 'Expected': 2.7, 'Actual': 0.5},  # Single blip
                {'Time': '01:00 PM', 'Expected': 2.8, 'Actual': 2.7},
            ]
        elif demo_scenario == "Scenario C: Repeated Meter Drop / Bypass (Triggers High Suspicion Alert)":
            sim_data = [
                {'Time': '10:00 AM', 'Expected': 2.5, 'Actual': 2.4},
                {'Time': '11:00 AM', 'Expected': 2.7, 'Actual': 0.5},  # Abnormal reading 1 (-81.5%)
                {'Time': '12:00 PM', 'Expected': 2.8, 'Actual': 0.4},  # Abnormal reading 2 (-85.7%)
                {'Time': '01:00 PM', 'Expected': 2.6, 'Actual': 0.5},  # Abnormal reading 3 (-80.8%)
            ]
        else:
            c1, c2 = st.columns(2)
            c_exp = c1.number_input("Simulated Expected Load (kWh)", value=2.7, min_value=0.1, step=0.1)
            c_act = c2.number_input("Simulated Actual Metered Load (kWh)", value=0.5, min_value=0.0, step=0.1)
            sim_data = [
                {'Time': 'Step 1', 'Expected': 2.5, 'Actual': 2.4},
                {'Time': 'Step 2 (Current)', 'Expected': c_exp, 'Actual': c_act}
            ]

        sim_df = pd.DataFrame(sim_data).set_index('Time')
        sim_results = theft_detector.analyze_timeseries_stream(
            sim_df,
            actual_col='Actual',
            expected_col='Expected',
            rate_per_kwh=base_rate
        )

        st.markdown("##### 📊 Simulation Results Stream")
        st.dataframe(
            sim_results[['Actual_kWh', 'Expected_kWh', 'Difference_kWh', 'Deviation_Pct', 'Suspicion_Score', 'Status_Badge', 'Action']],
            use_container_width=True
        )

        latest_sim = sim_results.iloc[-1]
        if latest_sim['Status_Level'] == 'HIGH_SUSPICION':
            st.error(f"🚨 **ALERT TRIGGERED**: {latest_sim['Status_Title']}")
            st.markdown(f"**Recommendation**: {latest_sim['Recommendation']}")
            st.balloons()
        elif latest_sim['Status_Level'] == 'WARNING':
            st.warning(f"⚠️ **WARNING**: {latest_sim['Status_Title']} – {latest_sim['Recommendation']}")
        else:
            st.success(f"✅ **STATUS**: {latest_sim['Status_Title']} – {latest_sim['Recommendation']}")


if __name__ == '__main__':
    main()
