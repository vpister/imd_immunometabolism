"""
A0_methods.py - Shared functions for A0* notebooks (Celltyping/Proteomics analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for celltyping and proteomic spatial analysis
that are used across multiple A0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from typing import Dict, List, Tuple, Optional, Union


def marker_positive(gated: np.ndarray, marker_idx: Dict[str, int], marker: str) -> np.ndarray:
    """
    Check if cells are positive for a specific marker.

    Parameters
    ----------
    gated : np.ndarray
        Gated layer data from AnnData object
    marker_idx : Dict[str, int]
        Dictionary mapping marker names to column indices
    marker : str
        Name of the marker to check

    Returns
    -------
    np.ndarray
        Boolean array indicating which cells are positive for the marker
    """
    return gated[:, marker_idx[marker]] == 1


def assign_celltypes_from_markers(adata, gated_layer='gated'):
    """
    Assign cell types based on marker combinations.

    Parameters
    ----------
    adata : AnnData
        Annotated data object with gated marker information
    gated_layer : str
        Name of the layer containing gated marker data

    Returns
    -------
    np.ndarray
        Array of cell type assignments
    """
    # Extract gated layer
    gated = adata.layers[gated_layer]

    # Get feature names and indices
    marker_names = adata.var_names.to_list()
    marker_idx = {name: i for i, name in enumerate(marker_names)}

    # Total positive markers per cell (excluding 0th index)
    marker_sum = gated[:, 1:].sum(axis=1)

    # Helper function for this specific gated array
    def is_positive(marker):
        return marker_positive(gated, marker_idx, marker)

    # Define cell type masks based on marker combinations
    is_epithelial = is_positive('cyto_EpCAM') & (marker_sum == 1)
    is_prolif = is_positive('cyto_EpCAM') & is_positive('nuc_Ki67') & (marker_sum == 2)
    is_apop_epith = is_positive('cyto_EpCAM') & is_positive('nuc_CC3') & (marker_sum == 2)
    is_asma = is_positive('cyto_aSMA') & (
        (marker_sum == 1) | ((marker_sum == 2) & is_positive('cyto_EpCAM'))
    )
    is_cd31asma = is_positive('cyto_aSMA') & is_positive('cyto_CD31') & (
        (marker_sum == 2) | ((marker_sum == 3) & is_positive('cyto_EpCAM'))
    )
    is_alv_mac = is_positive('cyto_F480') & (
        (marker_sum == 1) | ((marker_sum == 2) & is_positive('cyto_EpCAM')) |
        ((marker_sum == 2) & is_positive('nuc_Ki67'))
    )
    is_cd11bmac = is_positive('cyto_F480') & is_positive('cyto_CD11b') & (
        (marker_sum == 2) | ((marker_sum == 3) & is_positive('cyto_EpCAM')) |
        ((marker_sum == 3) & is_positive('nuc_Ki67'))
    )
    is_myeloid = is_positive('cyto_CD11b') & (
        (marker_sum == 1) | ((marker_sum == 2) & is_positive('cyto_EpCAM')) |
        ((marker_sum == 2) & is_positive('nuc_Ki67'))
    )
    is_cd31 = is_positive('cyto_CD31') & (
        (marker_sum == 1) | ((marker_sum == 2) & is_positive('cyto_EpCAM'))
    )
    is_apop = is_positive('nuc_CC3') & (marker_sum == 1)
    is_tcell = is_positive('cyto_CD8') & (
        (marker_sum == 1) | ((marker_sum == 2) & is_positive('cyto_EpCAM')) |
        ((marker_sum == 2) & is_positive('nuc_Ki67'))
    )

    # Initialize all as 'NA'
    celltypes = np.full(adata.n_obs, 'NA', dtype=object)

    # Assign cell types using boolean masks
    celltypes[is_epithelial] = 'Epithelial (Tumor)'
    celltypes[is_prolif] = 'Proliferating Tumor'
    celltypes[is_apop_epith] = 'Apoptotic Epithelial'
    celltypes[is_asma] = 'Mesenchymal'
    celltypes[is_cd31asma] = 'Pericytes'
    celltypes[is_alv_mac] = 'Alveolar Macrophage'
    celltypes[is_cd11bmac] = 'Macrophage'
    celltypes[is_myeloid] = 'Myeloid'
    celltypes[is_cd31] = 'Endothelial'
    celltypes[is_apop] = 'Apoptotic'
    celltypes[is_tcell] = 'CD8 Tcell'

    return celltypes


def get_gate_plot(df, title=None, marker='gate', figsize=None, alpha=0.8, max_x=None,
                  max_y=None, xlim=(0, 1.9), ylim=(0, 1.9), gate_x=0.8, gate_y=0.8, label=None):
    """
    Create a gating plot for marker analysis.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with marker expression data
    title : str, optional
        Title for the plot
    marker : str
        Column name prefix for the markers
    figsize : tuple, optional
        Figure size (width, height)
    alpha : float
        Transparency of scatter points
    max_x : float, optional
        Maximum x value for color scale
    max_y : float, optional
        Maximum y value for color scale
    xlim : tuple
        X-axis limits
    ylim : tuple
        Y-axis limits
    gate_x : float
        X position of gate line
    gate_y : float
        Y position of gate line
    label : tuple, optional
        Labels for x and y axes

    Returns
    -------
    tuple
        Figure and axes objects
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize if figsize else (14, 6))

    # Prepare data
    marker_x = marker + '_x'
    marker_y = marker + '_y'

    if label is None:
        label_x, label_y = marker_x, marker_y
    else:
        label_x, label_y = label

    # Determine color scale limits
    if max_x is None:
        max_x = np.quantile(df[marker_x], 0.99)
    if max_y is None:
        max_y = np.quantile(df[marker_y], 0.99)

    # Left plot - colored by x marker
    scatter1 = axes[0].scatter(df[marker_x], df[marker_y],
                               c=df[marker_x], cmap='viridis',
                               s=10, alpha=alpha, vmin=0, vmax=max_x)
    axes[0].axvline(x=gate_x, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0].axhline(y=gate_y, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[0].set_xlim(xlim)
    axes[0].set_ylim(ylim)
    axes[0].set_xlabel(label_x, fontsize=12)
    axes[0].set_ylabel(label_y, fontsize=12)
    axes[0].set_title(f'{title} - Colored by {label_x}' if title else f'Colored by {label_x}')
    plt.colorbar(scatter1, ax=axes[0], label=label_x)

    # Add quadrant labels
    add_quadrant_counts(axes[0], df, marker_x, marker_y, gate_x, gate_y)

    # Right plot - colored by y marker
    scatter2 = axes[1].scatter(df[marker_x], df[marker_y],
                               c=df[marker_y], cmap='plasma',
                               s=10, alpha=alpha, vmin=0, vmax=max_y)
    axes[1].axvline(x=gate_x, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[1].axhline(y=gate_y, color='red', linestyle='--', linewidth=1, alpha=0.6)
    axes[1].set_xlim(xlim)
    axes[1].set_ylim(ylim)
    axes[1].set_xlabel(label_x, fontsize=12)
    axes[1].set_ylabel(label_y, fontsize=12)
    axes[1].set_title(f'{title} - Colored by {label_y}' if title else f'Colored by {label_y}')
    plt.colorbar(scatter2, ax=axes[1], label=label_y)

    # Add quadrant labels
    add_quadrant_counts(axes[1], df, marker_x, marker_y, gate_x, gate_y)

    plt.tight_layout()
    return fig, axes


def add_quadrant_counts(ax, df, x_col, y_col, gate_x, gate_y):
    """
    Add quadrant count annotations to a gating plot.

    Parameters
    ----------
    ax : matplotlib.axes
        Axes to add annotations to
    df : pd.DataFrame
        Data frame with marker data
    x_col, y_col : str
        Column names for x and y markers
    gate_x, gate_y : float
        Gate positions
    """
    # Count cells in each quadrant
    q1 = ((df[x_col] <= gate_x) & (df[y_col] <= gate_y)).sum()  # Bottom-left
    q2 = ((df[x_col] > gate_x) & (df[y_col] <= gate_y)).sum()   # Bottom-right
    q3 = ((df[x_col] <= gate_x) & (df[y_col] > gate_y)).sum()   # Top-left
    q4 = ((df[x_col] > gate_x) & (df[y_col] > gate_y)).sum()    # Top-right

    total = len(df)

    # Add text annotations
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    # Position text in each quadrant
    ax.text(xlim[0] + 0.05, ylim[0] + 0.05, f'Q1: {q1:,}\n({100*q1/total:.1f}%)',
            fontsize=10, ha='left', va='bottom', bbox=dict(boxstyle='round',
            facecolor='white', alpha=0.7))
    ax.text(xlim[1] - 0.05, ylim[0] + 0.05, f'Q2: {q2:,}\n({100*q2/total:.1f}%)',
            fontsize=10, ha='right', va='bottom', bbox=dict(boxstyle='round',
            facecolor='white', alpha=0.7))
    ax.text(xlim[0] + 0.05, ylim[1] - 0.05, f'Q3: {q3:,}\n({100*q3/total:.1f}%)',
            fontsize=10, ha='left', va='top', bbox=dict(boxstyle='round',
            facecolor='white', alpha=0.7))
    ax.text(xlim[1] - 0.05, ylim[1] - 0.05, f'Q4: {q4:,}\n({100*q4/total:.1f}%)',
            fontsize=10, ha='right', va='top', bbox=dict(boxstyle='round',
            facecolor='white', alpha=0.7))


# Stitching functions from A06
def stitch_orig_outlines(all_outlines, subsections, img_dims):
    """
    Stitch together cell outlines from multiple image subsections.

    Parameters
    ----------
    all_outlines : dict
        Dictionary of outlines for each subsection
    subsections : pd.DataFrame
        DataFrame with subsection coordinates and dimensions
    img_dims : tuple
        Dimensions of the full stitched image (height, width)

    Returns
    -------
    np.ndarray
        Stitched outline image
    """
    # Implementation details would go here
    # This is a placeholder - extract actual implementation from A06
    pass


def stitch_masks(all_masks, subsections, img_dims):
    """
    Stitch together segmentation masks from multiple image subsections.

    Parameters
    ----------
    all_masks : dict
        Dictionary of masks for each subsection
    subsections : pd.DataFrame
        DataFrame with subsection coordinates and dimensions
    img_dims : tuple
        Dimensions of the full stitched image (height, width)

    Returns
    -------
    np.ndarray
        Stitched mask image
    """
    # Implementation details would go here
    # This is a placeholder - extract actual implementation from A06
    pass