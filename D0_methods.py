"""
D0_methods.py - Shared functions for D0* notebooks (NMF/Differential analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for sparse NMF analysis,
differential abundance testing, and spatial distance calculations
that are used across multiple D0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from scipy.spatial.distance import pdist, cdist
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy import stats
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


def normalize_block(X: np.ndarray) -> np.ndarray:
    """
    Normalize a matrix block using Frobenius norm.

    Parameters
    ----------
    X : np.ndarray
        Input matrix to normalize

    Returns
    -------
    np.ndarray
        Normalized matrix with Frobenius norm = 1
    """
    frob_norm = np.linalg.norm(X, 'fro')
    if frob_norm > 0:
        return X / frob_norm
    return X


def hoyer_sparsity(x: np.ndarray) -> np.ndarray:
    """
    Calculate Hoyer sparsity measure for a matrix.

    Parameters
    ----------
    x : np.ndarray
        Input matrix

    Returns
    -------
    np.ndarray
        Sparsity scores for each column
    """
    n = np.sqrt(x.shape[0])
    return (n - np.sum(np.abs(x), axis=0) / np.sqrt(np.sum(x**2, axis=0))) / (n - 1)


def return_ordered_features(H_sample: np.ndarray, features: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Order features by hierarchical clustering for better visualization.

    Parameters
    ----------
    H_sample : np.ndarray
        H matrix from NMF (features x components)
    features : List[str]
        List of feature names

    Returns
    -------
    tuple
        (normalized_H, ordered_indices, ordered_features)
    """
    H_norm = H_sample.copy() / H_sample.max(axis=0)
    data = H_norm  # shape: features x components
    dist_mat = pdist(data, metric='cosine')
    linkage_matrix = linkage(dist_mat, method='single')
    ordered_idx = leaves_list(linkage_matrix)
    ordered_features = np.array(features)[ordered_idx]
    return H_norm, ordered_idx, ordered_features


def factor_reproducibility(W_list: List[np.ndarray]) -> Tuple[float, float]:
    """
    Measure reproducibility of factors across bootstrap runs.

    Parameters
    ----------
    W_list : List[np.ndarray]
        List of W matrices from different bootstrap runs

    Returns
    -------
    tuple
        (mean_reproducibility, standard_error)
    """
    n_boots = len(W_list)
    scores = []

    for i in range(n_boots):
        for j in range(i+1, n_boots):
            # Compare W matrices using correlation
            W1 = W_list[i]
            W2 = W_list[j]

            # Find best matching between components
            corr_matrix = np.corrcoef(W1.T, W2.T)[:W1.shape[1], W1.shape[1]:]
            max_corrs = corr_matrix.max(axis=1)
            scores.append(max_corrs.mean())

    return np.mean(scores), np.std(scores)/np.sqrt(len(scores))


def balanced_Experiments(adata, exps: List, n_per_combo: int,
                        ct_columns: List[str], cn_columns: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample balanced data from each experiment for bootstrapping.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    exps : List
        List of experiment identifiers
    n_per_combo : int
        Number of samples per experiment
    ct_columns : List[str]
        Cell type column names
    cn_columns : List[str]
        Cellular neighborhood column names

    Returns
    -------
    tuple
        (M, C, N) matrices transposed for NMF (features x cells)
    """
    idx = []

    for exp in exps:
        mask = (adata.obs['Experiment'] == exp)
        group_idx = np.where(mask)[0]

        if len(group_idx) == 0:
            continue

        n = min(n_per_combo, len(group_idx))
        sampled = np.random.choice(group_idx, size=n, replace=False)
        idx.extend(sampled)

    idx = np.array(idx)
    sampled = adata[idx, :]

    M = sampled.layers['log(CPM)']
    C = np.nan_to_num(sampled.obs[ct_columns].values, nan=0)
    C = np.log1p(C)
    N = np.nan_to_num(sampled.obs[cn_columns].values, nan=0)
    N = np.log1p(N)

    return M.T, C.T, N.T  # Return as features x cells


def plot_nmf_component_heatmap(W: np.ndarray, feature_names: List[str],
                              component_idx: int, title: str = None,
                              figsize: Tuple[int, int] = (10, 8)) -> Tuple:
    """
    Plot heatmap for a single NMF component.

    Parameters
    ----------
    W : np.ndarray
        W matrix from NMF (features x components)
    feature_names : List[str]
        Names of features
    component_idx : int
        Which component to visualize
    title : str, optional
        Plot title
    figsize : tuple
        Figure size

    Returns
    -------
    tuple
        (fig, ax) objects
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Get component loadings
    component = W[:, component_idx]

    # Sort features by loading
    sorted_idx = np.argsort(component)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_loadings = component[sorted_idx]

    # Create heatmap data
    heatmap_data = sorted_loadings.reshape(-1, 1)

    # Plot heatmap
    sns.heatmap(heatmap_data,
                xticklabels=[f'C{component_idx+1}'],
                yticklabels=sorted_features[:30],  # Show top 30
                cmap='RdBu_r',
                center=0,
                cbar_kws={'label': 'Loading'},
                ax=ax)

    if title:
        ax.set_title(title)
    else:
        ax.set_title(f'Component {component_idx+1} Loadings')

    plt.tight_layout()
    return fig, ax


def calculate_differential_abundance(adata, group_col: str, group1: str, group2: str,
                                    layer: str = 'log(CPM)', method: str = 'wilcoxon',
                                    multiple_testing: str = 'fdr_bh') -> pd.DataFrame:
    """
    Calculate differential abundance between two groups.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    group_col : str
        Column name containing group labels
    group1, group2 : str
        Names of groups to compare
    layer : str
        Which data layer to use
    method : str
        Statistical test ('wilcoxon', 't-test', 'mann-whitney')
    multiple_testing : str
        Multiple testing correction method

    Returns
    -------
    pd.DataFrame
        Results with statistics and adjusted p-values
    """
    from scipy.stats import mannwhitneyu, ttest_ind, wilcoxon
    from statsmodels.stats.multitest import multipletests

    # Get data for each group
    mask1 = adata.obs[group_col] == group1
    mask2 = adata.obs[group_col] == group2

    if layer in adata.layers:
        data1 = adata[mask1].layers[layer]
        data2 = adata[mask2].layers[layer]
    else:
        data1 = adata[mask1].X
        data2 = adata[mask2].X

    results = []

    # Test each feature
    for i in range(adata.n_vars):
        vals1 = data1[:, i]
        vals2 = data2[:, i]

        # Calculate statistics
        mean1 = np.mean(vals1)
        mean2 = np.mean(vals2)
        log2fc = np.log2((mean2 + 1e-10) / (mean1 + 1e-10))

        # Perform statistical test
        if method == 'wilcoxon':
            stat, pval = wilcoxon(vals1, vals2, alternative='two-sided')
        elif method == 'mann-whitney':
            stat, pval = mannwhitneyu(vals1, vals2, alternative='two-sided')
        elif method == 't-test':
            stat, pval = ttest_ind(vals1, vals2)
        else:
            raise ValueError(f"Unknown method: {method}")

        results.append({
            'feature': adata.var_names[i],
            'mean_group1': mean1,
            'mean_group2': mean2,
            'log2FC': log2fc,
            'statistic': stat,
            'pvalue': pval
        })

    # Create dataframe
    results_df = pd.DataFrame(results)

    # Multiple testing correction
    _, results_df['padj'], _, _ = multipletests(results_df['pvalue'],
                                                 method=multiple_testing)

    # Add significance
    results_df['significant'] = (results_df['padj'] < 0.05) & (np.abs(results_df['log2FC']) > 1)

    # Sort by adjusted p-value
    results_df = results_df.sort_values('padj')

    return results_df


def calculate_spatial_distances(adata, cell_type_col: str,
                               cell_type1: str, cell_type2: str,
                               max_distance: float = None) -> pd.DataFrame:
    """
    Calculate pairwise spatial distances between two cell types.

    Parameters
    ----------
    adata : AnnData
        Annotated data object with spatial coordinates
    cell_type_col : str
        Column containing cell type annotations
    cell_type1, cell_type2 : str
        Cell types to calculate distances between
    max_distance : float, optional
        Maximum distance to consider

    Returns
    -------
    pd.DataFrame
        Distance measurements and statistics
    """
    # Get coordinates for each cell type
    mask1 = adata.obs[cell_type_col] == cell_type1
    mask2 = adata.obs[cell_type_col] == cell_type2

    coords1 = adata.obs.loc[mask1, ['x', 'y']].values
    coords2 = adata.obs.loc[mask2, ['x', 'y']].values

    if len(coords1) == 0 or len(coords2) == 0:
        return pd.DataFrame()

    # Calculate pairwise distances
    distances = cdist(coords1, coords2, metric='euclidean')

    # Get nearest neighbor distances
    min_distances = distances.min(axis=1)

    # Filter by max distance if specified
    if max_distance is not None:
        min_distances = min_distances[min_distances <= max_distance]

    # Calculate statistics
    stats = {
        'mean_distance': np.mean(min_distances),
        'median_distance': np.median(min_distances),
        'std_distance': np.std(min_distances),
        'min_distance': np.min(min_distances),
        'max_distance': np.max(min_distances),
        'n_pairs': len(min_distances),
        'n_type1': len(coords1),
        'n_type2': len(coords2)
    }

    return pd.DataFrame([stats])


def plot_nmf_spatial_components(adata, component_col_prefix: str = 'NMF_C',
                               n_components: int = 5, ncols: int = 3,
                               cmap: str = 'viridis', size: float = 0.5) -> Tuple:
    """
    Plot spatial distribution of NMF components.

    Parameters
    ----------
    adata : AnnData
        Annotated data with spatial coordinates and NMF components
    component_col_prefix : str
        Prefix for component columns in adata.obs
    n_components : int
        Number of components to plot
    ncols : int
        Number of columns in subplot grid
    cmap : str
        Colormap to use
    size : float
        Point size for scatter plot

    Returns
    -------
    tuple
        (fig, axes) objects
    """
    nrows = int(np.ceil(n_components / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))

    if nrows == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_components):
        row = i // ncols
        col = i % ncols
        ax = axes[row, col]

        component_col = f'{component_col_prefix}{i+1}'
        if component_col in adata.obs.columns:
            scatter = ax.scatter(adata.obs['x'], adata.obs['y'],
                               c=adata.obs[component_col],
                               s=size, cmap=cmap)
            ax.set_title(f'Component {i+1}')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            plt.colorbar(scatter, ax=ax)
        else:
            ax.set_visible(False)

    # Hide unused subplots
    for i in range(n_components, nrows * ncols):
        row = i // ncols
        col = i % ncols
        axes[row, col].set_visible(False)

    plt.tight_layout()
    return fig, axes


def plot_volcano(results_df: pd.DataFrame, log2fc_col: str = 'log2FC',
                pval_col: str = 'padj', label_col: str = 'feature',
                log2fc_thresh: float = 1.0, pval_thresh: float = 0.05,
                n_labels: int = 10, title: str = 'Volcano Plot') -> Tuple:
    """
    Create a volcano plot from differential analysis results.

    Parameters
    ----------
    results_df : pd.DataFrame
        Results from differential analysis
    log2fc_col : str
        Column name for log2 fold change
    pval_col : str
        Column name for p-values
    label_col : str
        Column name for feature labels
    log2fc_thresh : float
        Threshold for log2 fold change
    pval_thresh : float
        Threshold for p-value significance
    n_labels : int
        Number of top features to label
    title : str
        Plot title

    Returns
    -------
    tuple
        (fig, ax) objects
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Calculate -log10(p-value)
    neg_log_pval = -np.log10(results_df[pval_col] + 1e-300)

    # Determine point colors
    colors = []
    for idx, row in results_df.iterrows():
        if row[pval_col] < pval_thresh and row[log2fc_col] > log2fc_thresh:
            colors.append('red')  # Upregulated
        elif row[pval_col] < pval_thresh and row[log2fc_col] < -log2fc_thresh:
            colors.append('blue')  # Downregulated
        else:
            colors.append('gray')  # Not significant

    # Create scatter plot
    ax.scatter(results_df[log2fc_col], neg_log_pval, c=colors, alpha=0.6, s=20)

    # Add threshold lines
    ax.axvline(x=log2fc_thresh, color='black', linestyle='--', alpha=0.3)
    ax.axvline(x=-log2fc_thresh, color='black', linestyle='--', alpha=0.3)
    ax.axhline(y=-np.log10(pval_thresh), color='black', linestyle='--', alpha=0.3)

    # Label top features
    if n_labels > 0:
        # Get top upregulated
        top_up = results_df[(results_df[log2fc_col] > log2fc_thresh) &
                           (results_df[pval_col] < pval_thresh)].nsmallest(n_labels//2, pval_col)

        # Get top downregulated
        top_down = results_df[(results_df[log2fc_col] < -log2fc_thresh) &
                             (results_df[pval_col] < pval_thresh)].nsmallest(n_labels//2, pval_col)

        # Add labels
        for idx in list(top_up.index) + list(top_down.index):
            ax.annotate(results_df.loc[idx, label_col],
                       (results_df.loc[idx, log2fc_col],
                        -np.log10(results_df.loc[idx, pval_col])),
                       fontsize=8, alpha=0.7)

    ax.set_xlabel('Log2 Fold Change')
    ax.set_ylabel('-Log10(Adjusted P-value)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.6, label='Upregulated'),
        Patch(facecolor='blue', alpha=0.6, label='Downregulated'),
        Patch(facecolor='gray', alpha=0.6, label='Not significant')
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    return fig, ax


def summarize_metric(results: Dict, param_values: List, metric: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Summarize a metric across bootstrap runs for each parameter value.

    Parameters
    ----------
    results : Dict
        Dictionary of results indexed by parameter value
    param_values : List
        List of parameter values
    metric : str
        Name of metric to summarize

    Returns
    -------
    tuple
        (means, lower_CI, upper_CI) arrays
    """
    means = []
    lowers = []
    uppers = []

    for p in param_values:
        if p in results and len(results[p]) > 0:
            vals = np.array([r[metric] for r in results[p] if metric in r])
            if len(vals) > 0:
                mean = vals.mean()
                sem = vals.std(ddof=1) / np.sqrt(len(vals))
                ci = 1.96 * sem

                means.append(mean)
                lowers.append(mean - ci)
                uppers.append(mean + ci)
            else:
                means.append(np.nan)
                lowers.append(np.nan)
                uppers.append(np.nan)
        else:
            means.append(np.nan)
            lowers.append(np.nan)
            uppers.append(np.nan)

    return np.array(means), np.array(lowers), np.array(uppers)


def cluster_metabolites_by_pattern(W_matrix: np.ndarray, metabolite_names: List[str],
                                  n_clusters: int = 5, method: str = 'kmeans') -> pd.DataFrame:
    """
    Cluster metabolites based on their NMF loading patterns.

    Parameters
    ----------
    W_matrix : np.ndarray
        W matrix from NMF (metabolites x components)
    metabolite_names : List[str]
        Names of metabolites
    n_clusters : int
        Number of clusters
    method : str
        Clustering method ('kmeans' or 'hierarchical')

    Returns
    -------
    pd.DataFrame
        DataFrame with metabolite names and cluster assignments
    """
    from sklearn.cluster import KMeans, AgglomerativeClustering

    # Normalize W matrix
    W_norm = W_matrix / (W_matrix.max(axis=0) + 1e-10)

    if method == 'kmeans':
        clusterer = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = clusterer.fit_predict(W_norm)
    elif method == 'hierarchical':
        clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        clusters = clusterer.fit_predict(W_norm)
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    # Create results dataframe
    results = pd.DataFrame({
        'metabolite': metabolite_names,
        'cluster': clusters
    })

    # Add dominant component for each metabolite
    dominant_comp = W_matrix.argmax(axis=1)
    results['dominant_component'] = dominant_comp + 1  # 1-indexed

    # Sort by cluster and dominant component
    results = results.sort_values(['cluster', 'dominant_component'])

    return results