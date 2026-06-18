"""
B0_methods.py - Shared functions for B0* notebooks (Preprocessing/Metabolomics analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for metabolomics preprocessing,
batch correction, and visualization that are used across multiple B0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import anndata as ad


def plot_pc_loadings(pcnum, LOADINGS, adata, edge_removed=None):
    """
    Plot principal component loadings as a bar chart.

    Parameters
    ----------
    pcnum : int
        Principal component number to plot (0-indexed)
    LOADINGS : np.ndarray
        Matrix of PC loadings
    adata : AnnData
        Annotated data object with metabolite information
    edge_removed : AnnData, optional
        Edge-removed version of the data

    Returns
    -------
    None
        Displays the plot
    """
    import seaborn as sns

    df = pd.DataFrame(LOADINGS)

    # Set index based on whether edge_removed is provided
    if edge_removed is not None:
        df.index = adata.var_names[edge_removed.var['name_library'].notnull()]
    else:
        df.index = adata.var_names

    custom_params = {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": True,
    }

    sns.set_theme(style="ticks", rc=custom_params)
    plt.figure(figsize=(10, 4))

    ppp = pcnum

    df = df.sort_values(ppp, ascending=False)
    df['x'] = df.index

    # Get top and bottom 5 loadings
    indices = list(df.index[:5])
    indices.extend(list(df.index[-5:]))

    sns.barplot(
        x='x', y=ppp,
        data=df.loc[indices, :],
        alpha=1, linestyle="-", linewidth=5,
        palette=['#e85f5f']*5 + ['#605fe8']*5,
        edgecolor="k",
        legend=True
    )

    plt.title(f"PC{ppp+1} loadings", fontsize=36)
    plt.tick_params(labelsize=22, rotation=45)
    plt.xticks(ha='right', fontsize=30)
    plt.ylabel("PC loadings", fontsize=30)
    plt.show()


def plot_all_edge_removal_info(original_data, edge_removed, edge_indices):
    """
    Plot comprehensive edge removal information for quality control.

    Parameters
    ----------
    original_data : AnnData
        Original data before edge removal
    edge_removed : AnnData
        Data after edge removal
    edge_indices : np.ndarray
        Boolean array indicating which spots were removed

    Returns
    -------
    tuple
        Figure and axes objects
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Plot 1: Spatial distribution of removed spots
    ax = axes[0, 0]
    ax.scatter(original_data.obs['x'][~edge_indices],
              original_data.obs['y'][~edge_indices],
              c='blue', s=1, alpha=0.5, label='Kept')
    ax.scatter(original_data.obs['x'][edge_indices],
              original_data.obs['y'][edge_indices],
              c='red', s=1, alpha=0.8, label='Removed')
    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Y coordinate')
    ax.set_title('Spatial Distribution of Edge Removal')
    ax.legend()

    # Plot 2: Total ion count comparison
    ax = axes[0, 1]
    if 'total_ion_count' in original_data.obs.columns:
        ax.hist(original_data.obs['total_ion_count'][~edge_indices],
               bins=50, alpha=0.5, label='Kept', color='blue')
        ax.hist(original_data.obs['total_ion_count'][edge_indices],
               bins=50, alpha=0.5, label='Removed', color='red')
        ax.set_xlabel('Total Ion Count')
        ax.set_ylabel('Frequency')
        ax.set_title('Total Ion Count Distribution')
        ax.legend()

    # Plot 3: Number of detected metabolites
    ax = axes[0, 2]
    n_detected_original = (original_data.X > 0).sum(axis=1)
    ax.hist(n_detected_original[~edge_indices],
           bins=50, alpha=0.5, label='Kept', color='blue')
    ax.hist(n_detected_original[edge_indices],
           bins=50, alpha=0.5, label='Removed', color='red')
    ax.set_xlabel('Number of Detected Metabolites')
    ax.set_ylabel('Frequency')
    ax.set_title('Metabolite Detection per Spot')
    ax.legend()

    # Plot 4: Summary statistics
    ax = axes[1, 0]
    ax.axis('off')
    stats_text = f"""
    Original spots: {original_data.n_obs:,}
    Removed spots: {edge_indices.sum():,} ({100*edge_indices.sum()/original_data.n_obs:.1f}%)
    Remaining spots: {edge_removed.n_obs:,}

    Metabolites: {original_data.n_vars}
    """
    ax.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
    ax.set_title('Summary Statistics')

    # Plot 5: Mean intensity heatmap (if applicable)
    ax = axes[1, 1]
    if hasattr(original_data, 'layers') and 'normalized' in original_data.layers:
        mean_intensities = original_data.layers['normalized'].mean(axis=1)
        scatter = ax.scatter(original_data.obs['x'],
                           original_data.obs['y'],
                           c=mean_intensities,
                           s=1,
                           cmap='viridis')
        plt.colorbar(scatter, ax=ax, label='Mean Intensity')
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        ax.set_title('Mean Metabolite Intensity')

    # Plot 6: Edge distance distribution
    ax = axes[1, 2]
    if 'edge_distance' in original_data.obs.columns:
        ax.hist(original_data.obs['edge_distance'], bins=50, color='gray', alpha=0.7)
        if edge_indices.sum() > 0:
            threshold = original_data.obs.loc[edge_indices, 'edge_distance'].max()
            ax.axvline(x=threshold, color='red', linestyle='--',
                      label=f'Threshold: {threshold:.2f}')
        ax.set_xlabel('Distance to Edge')
        ax.set_ylabel('Frequency')
        ax.set_title('Edge Distance Distribution')
        ax.legend()

    plt.suptitle('Edge Removal Quality Control', fontsize=16, fontweight='bold')
    plt.tight_layout()

    return fig, axes


def register_metabs(adata, shifted=0, tolerance=5, knowns_mzcol='mz_neg',
                   compound_db_location='../../../nanonail_AUG2023/pymt_temp/known_negs_ionization.csv'):
    """
    Register metabolites by matching m/z values to a known compound database.

    Parameters
    ----------
    adata : AnnData
        Annotated data object with metabolite m/z values
    shifted : float
        Manual ppm shift to apply when generating peak labels
    tolerance : float
        PPM error tolerance for metabolite matching
    knowns_mzcol : str
        Column name in knowns file for m/z values
    compound_db_location : str
        Path to the known compounds database CSV

    Returns
    -------
    AnnData
        Updated adata with labeled metabolites in .var
    """
    # Load known compounds database
    knowns_df = pd.read_csv(compound_db_location, index_col=0)

    # Create dataframe of knowns matched to closest untargeted peak
    ppl = []
    for index, row in knowns_df.iterrows():
        shifted_known_mz = row[knowns_mzcol] + shifted
        i, _, signed_ppm = get_index_ppm(shifted_known_mz, adata, 'm_z')
        ppl.append([index, row[knowns_mzcol], shifted_known_mz, i, signed_ppm])

    # Drop the larger ppm error entry for any duplicates
    ppldf = pd.DataFrame(ppl, columns=['name_library', 'mz_library', 'mz_library_shifted',
                                       'name_h5ad', 'ppm_error'])
    ppldf = ppldf[ppldf['ppm_error'].abs() < tolerance]  # Filter by ppm tolerance

    # Handle duplicates - keep the one with smallest error
    dups = ppldf[ppldf['name_h5ad'].duplicated(keep=False)]
    idx_to_drop = dups.groupby('name_h5ad')['ppm_error'].apply(lambda x: x.abs().idxmax())
    ppldf = ppldf.drop(index=idx_to_drop)

    # Add new columns to original adata.var
    ppldf = ppldf.set_index('name_h5ad')
    adata.var = adata.var.merge(ppldf, how='left', left_index=True, right_index=True)
    adata.var['name_h5ad'] = adata.var.index.values

    # Change variable name if matched to library
    adata.var.index = adata.var.index.map(
        lambda x: x if isinstance(adata.var.loc[x, 'name_library'], float)
        else adata.var.loc[x, 'name_library']
    )

    return adata


def get_index_ppm(target_mz, unk, mzcol='m_z'):
    """
    Helper function for register_metabs. Looks up closest untargeted peak for
    a given target m/z.

    Parameters
    ----------
    target_mz : float
        m/z value to look up
    unk : AnnData
        Untargeted peaks anndata
    mzcol : str
        Name of m/z column in unk.var

    Returns
    -------
    tuple
        (index, absolute_ppm_error, signed_ppm_error)
    """
    # Calculate ppm differences
    ppm_diffs = 1e6 * (unk.var[mzcol] - target_mz) / target_mz

    # Find minimum absolute ppm error
    abs_ppm_diffs = ppm_diffs.abs()
    min_idx = abs_ppm_diffs.idxmin()

    return min_idx, abs_ppm_diffs[min_idx], ppm_diffs[min_idx]


def calculate_batch_metrics(adata, batch_key='batch'):
    """
    Calculate metrics for batch effect assessment.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    batch_key : str
        Column name in adata.obs containing batch information

    Returns
    -------
    dict
        Dictionary containing various batch effect metrics
    """
    metrics = {}

    # Calculate variance explained by batch
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    batch_encoded = le.fit_transform(adata.obs[batch_key])

    # Calculate average silhouette coefficient if PCA is available
    if 'X_pca' in adata.obsm:
        from sklearn.metrics import silhouette_score
        metrics['silhouette_score'] = silhouette_score(adata.obsm['X_pca'][:, :10],
                                                       batch_encoded)

    # Calculate per-metabolite batch effects
    batch_effects = []
    for i in range(adata.n_vars):
        values = adata.X[:, i]
        # Calculate coefficient of variation between batches
        batch_means = pd.Series(values).groupby(adata.obs[batch_key]).mean()
        if batch_means.mean() > 0:
            cv = batch_means.std() / batch_means.mean()
            batch_effects.append(cv)

    metrics['mean_batch_cv'] = np.mean(batch_effects)
    metrics['median_batch_cv'] = np.median(batch_effects)

    return metrics