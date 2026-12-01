"""
Clustering and Dimensionality Reduction Module.
Implements:
1. Module 6: K-Means Clustering for electricity consumption patterns & Elbow Method.
2. Module 7: Principal Component Analysis (PCA) for 2D dimensionality reduction.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def prepare_clustering_features(df):
    """
    Selects numerical electrical consumption features and standardizes them.
    """
    feature_cols = [
        'Global_active_power',
        'Global_reactive_power',
        'Voltage',
        'Global_intensity',
        'Sub_metering_1',
        'Sub_metering_2',
        'Sub_metering_3'
    ]
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=df.index)
    
    return X, X_scaled, scaler, feature_cols


def compute_elbow_method(X_scaled, max_k=8, random_state=42):
    """
    Calculates WCSS (Within-Cluster Sum of Squares / Inertia) for K from 1 to max_k.
    """
    inertias = []
    k_range = list(range(1, max_k + 1))
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        
    return k_range, inertias


def train_kmeans(X_scaled, n_clusters=3, random_state=42):
    """
    Fits K-Means with specified number of clusters and generates human-interpretable labels.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    return kmeans, cluster_labels


def interpret_clusters(df_raw_features, cluster_labels):
    """
    Computes cluster profile means and generates intuitive descriptions.
    """
    df_temp = df_raw_features.copy()
    df_temp['Cluster'] = cluster_labels
    cluster_summary = df_temp.groupby('Cluster').mean()
    
    cluster_interpretations = {}
    for cl in cluster_summary.index:
        active_p = cluster_summary.loc[cl, 'Global_active_power']
        sub1 = cluster_summary.loc[cl, 'Sub_metering_1'] if 'Sub_metering_1' in cluster_summary.columns else 0
        sub2 = cluster_summary.loc[cl, 'Sub_metering_2'] if 'Sub_metering_2' in cluster_summary.columns else 0
        sub3 = cluster_summary.loc[cl, 'Sub_metering_3'] if 'Sub_metering_3' in cluster_summary.columns else 0
        
        # Simple domain-based heuristic explanation
        if active_p < 0.6:
            desc = "Low / Standby Load (Nighttime / Idle appliances)"
        elif active_p < 1.8:
            desc = "Moderate Load (Regular household activities & lighting)"
        elif sub3 > max(sub1, sub2) and sub3 > 10:
            desc = "High Thermal / HVAC Load (Electric heating or AC & water heater active)"
        elif sub2 > max(sub1, sub3) and sub2 > 10:
            desc = "High Appliance Load (Laundry room / Washing machine active)"
        else:
            desc = "Peak Active Demand (Multiple concurrent heavy household appliances)"
            
        cluster_interpretations[int(cl)] = {
            'Name': f"Cluster {cl}",
            'Description': desc,
            'Avg_Active_Power_kW': float(active_p),
            'Avg_Intensity_A': float(cluster_summary.loc[cl, 'Global_intensity']) if 'Global_intensity' in cluster_summary.columns else None,
            'Count': int((cluster_labels == cl).sum()),
            'Percentage': float((cluster_labels == cl).mean() * 100)
        }
        
    return cluster_summary, cluster_interpretations


def apply_pca(X_scaled, n_components=2, random_state=42):
    """
    Applies Principal Component Analysis (PCA) for 2D visualization and dimensionality reduction.
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    pca_transformed = pca.fit_transform(X_scaled)
    
    pca_df = pd.DataFrame(
        pca_transformed,
        columns=[f'PC{i+1}' for i in range(n_components)],
        index=X_scaled.index
    )
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    pca_info = {
        'explained_variance_ratio': explained_variance.tolist(),
        'cumulative_variance': cumulative_variance.tolist(),
        'total_variance_explained': float(cumulative_variance[-1]),
        'components': pca.components_
    }
    
    return pca_df, pca, pca_info


def plot_clustering_and_pca_results(k_range, inertias, df_raw, cluster_labels, pca_df, save_dir=None):
    """
    Generates Elbow Curve, K-Means Scatter, Cluster Distribution, and 2D PCA Projections.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    palette = sns.color_palette("tab10", len(np.unique(cluster_labels)))
    
    # 1. Elbow Method Graph
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(k_range, inertias, 'bo-', lw=2, markersize=8)
    ax1.set_title('Elbow Method for Optimal Number of Clusters (K)', fontsize=13, fontweight='bold', pad=12)
    ax1.set_xlabel('Number of Clusters (K)', fontsize=11)
    ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # 2. K-Means Scatter: Active Power vs Global Intensity / Sub-metering
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    for c in np.unique(cluster_labels):
        mask = (cluster_labels == c)
        ax2.scatter(
            df_raw.loc[mask, 'Global_intensity'],
            df_raw.loc[mask, 'Global_active_power'],
            label=f'Cluster {c}',
            alpha=0.4,
            s=25,
            color=palette[c]
        )
    ax2.set_title('K-Means Clusters: Global Active Power vs. Current Intensity', fontsize=13, fontweight='bold', pad=12)
    ax2.set_xlabel('Global Intensity (Amperes)', fontsize=11)
    ax2.set_ylabel('Global Active Power (kW)', fontsize=11)
    ax2.legend(title='Clusters', frameon=True)
    ax2.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    # 3. Cluster Distribution Bar Chart
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    c_indices = [str(i) for i in cluster_counts.index]
    sns.barplot(x=c_indices, y=cluster_counts.values, hue=c_indices, palette=palette, legend=False, ax=ax3)
    ax3.set_title('Cluster Sample Distribution', fontsize=13, fontweight='bold', pad=12)
    ax3.set_xlabel('Cluster ID', fontsize=11)
    ax3.set_ylabel('Number of Data Points', fontsize=11)
    for i, count in enumerate(cluster_counts.values):
        ax3.text(i, count + (max(cluster_counts.values)*0.01), f'{count:,}', ha='center', fontweight='bold')
    plt.tight_layout()
    
    # 4. 2D PCA Cluster Projection
    fig4, ax4 = plt.subplots(figsize=(9, 6))
    for c in np.unique(cluster_labels):
        mask = (cluster_labels == c)
        ax4.scatter(
            pca_df.loc[mask, 'PC1'],
            pca_df.loc[mask, 'PC2'],
            label=f'Cluster {c}',
            alpha=0.4,
            s=25,
            color=palette[c]
        )
    ax4.set_title('Module 7: 2D Principal Component Analysis (PCA) Projection', fontsize=13, fontweight='bold', pad=12)
    ax4.set_xlabel('Principal Component 1 (PC1)', fontsize=11)
    ax4.set_ylabel('Principal Component 2 (PC2)', fontsize=11)
    ax4.legend(title='K-Means Cluster', frameon=True)
    ax4.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, 'module6_kmeans_elbow_method.png'), dpi=300)
        fig2.savefig(os.path.join(save_dir, 'module6_kmeans_clusters_scatter.png'), dpi=300)
        fig3.savefig(os.path.join(save_dir, 'module6_cluster_distribution.png'), dpi=300)
        fig4.savefig(os.path.join(save_dir, 'module7_pca_2d_projection.png'), dpi=300)
        
    return fig1, fig2, fig3, fig4
