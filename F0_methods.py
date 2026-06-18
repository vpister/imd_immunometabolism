"""
F0_methods.py - Shared functions for F0* notebooks (Drug response analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for drug response spatial analysis,
theta sector visualization, and drug-recruited metabolic signatures
that are used across multiple F0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Wedge, Circle
import scanpy as sc
from scipy.spatial.distance import cdist
from scipy import stats
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')


def theta_plotting(x_ref: float, y_ref: float, ad_sub,
                  theta_min_deg: float, drug_name: str = "",
                  section_name: str = "", distance_max: float = 75,
                  show_plot: bool = True) -> plt.Figure:
    """
    Visualize theta sector for radial drug response analysis.

    Parameters
    ----------
    x_ref, y_ref : float
        Reference point coordinates (e.g., drug pellet location)
    ad_sub : AnnData
        Subset of data for the section
    theta_min_deg : float
        Starting angle in degrees
    drug_name : str
        Name of the drug
    section_name : str
        Section identifier
    distance_max : float
        Maximum radius for visualization
    show_plot : bool
        Whether to display the plot

    Returns
    -------
    plt.Figure
        The figure object
    """
    theta_max_deg = theta_min_deg + 120

    # Convert to radians
    theta_min = np.deg2rad(theta_min_deg)
    theta_max = np.deg2rad(theta_max_deg)

    # Generate points for sector boundary
    radii = np.linspace(0, distance_max, 100)
    theta1 = np.full_like(radii, theta_min)
    theta2 = np.full_like(radii, theta_max)

    # Convert polar to cartesian
    x1 = x_ref + radii * np.cos(theta1)
    y1 = y_ref + radii * np.sin(theta1)
    x2 = x_ref + radii * np.cos(theta2)
    y2 = y_ref + radii * np.sin(theta2)

    # Create figure
    fig = plt.figure(figsize=(6, 6))

    # Plot scatter
    plt.scatter(ad_sub.obs.x, ad_sub.obs.y, s=20, alpha=0.75, c='blue')
    plt.scatter(x_ref, y_ref, c='red', s=100, alpha=0.9, label='Drug location', zorder=5)

    # Plot sector boundaries
    plt.plot(x1, y1, 'g--', lw=2, label='Sector boundary')
    plt.plot(x2, y2, 'g--', lw=2)

    # Fill sector
    wedge = Wedge(
        (x_ref, y_ref), distance_max, theta_min_deg, theta_max_deg,
        facecolor='green', alpha=0.15, edgecolor='green', linewidth=2
    )
    plt.gca().add_patch(wedge)

    plt.axis('equal')
    plt.xlabel("X coordinate", fontsize=12)
    plt.ylabel("Y coordinate", fontsize=12)
    plt.title(f"{section_name} - {drug_name}\nTheta: {theta_min_deg}° to {theta_max_deg}°",
             fontsize=14)
    plt.legend(loc='best')
    plt.tight_layout()

    if show_plot:
        plt.show()

    return fig


def calculate_drug_distances(adata, x_ref: float, y_ref: float,
                            add_to_obs: bool = True) -> np.ndarray:
    """
    Calculate distances from each spot/cell to drug reference point.

    Parameters
    ----------
    adata : AnnData
        Annotated data object with spatial coordinates
    x_ref, y_ref : float
        Reference point coordinates (drug location)
    add_to_obs : bool
        Whether to add distance to adata.obs

    Returns
    -------
    np.ndarray
        Array of distances
    """
    # Get coordinates
    coords = adata.obs[['x', 'y']].values
    ref_point = np.array([[x_ref, y_ref]])

    # Calculate Euclidean distances
    distances = cdist(coords, ref_point, metric='euclidean').flatten()

    if add_to_obs:
        adata.obs['drug_distance'] = distances

    return distances


def filter_by_theta_sector(adata, x_ref: float, y_ref: float,
                          theta_min_deg: float, theta_range: float = 120,
                          distance_max: float = None) -> np.ndarray:
    """
    Filter spots/cells within a theta sector from reference point.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    x_ref, y_ref : float
        Reference point coordinates
    theta_min_deg : float
        Starting angle in degrees
    theta_range : float
        Angular range in degrees
    distance_max : float, optional
        Maximum distance to consider

    Returns
    -------
    np.ndarray
        Boolean mask for spots within sector
    """
    # Calculate relative positions
    dx = adata.obs['x'].values - x_ref
    dy = adata.obs['y'].values - y_ref

    # Calculate angles (in degrees)
    angles = np.degrees(np.arctan2(dy, dx))

    # Calculate distances
    distances = np.sqrt(dx**2 + dy**2)

    # Normalize angles to 0-360 range
    angles = (angles + 360) % 360
    theta_min = (theta_min_deg + 360) % 360
    theta_max = (theta_min + theta_range) % 360

    # Check if within angular range
    if theta_max > theta_min:
        angle_mask = (angles >= theta_min) & (angles <= theta_max)
    else:  # Wraps around 360
        angle_mask = (angles >= theta_min) | (angles <= theta_max)

    # Apply distance filter if specified
    if distance_max is not None:
        distance_mask = distances <= distance_max
        final_mask = angle_mask & distance_mask
    else:
        final_mask = angle_mask

    return final_mask


def load_experiment_config(config_path: str = 'experiment_config.csv') -> pd.DataFrame:
    """
    Load experiment configuration for drug locations and sectors.

    Parameters
    ----------
    config_path : str
        Path to configuration CSV file

    Returns
    -------
    pd.DataFrame
        Configuration dataframe
    """
    config_df = pd.read_csv(config_path)

    # Validate required columns
    required_cols = ['section', 'experiment', 'section_num', 'drug', 'x_ref', 'y_ref', 'theta']
    missing_cols = [col for col in required_cols if col not in config_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    return config_df


def analyze_drug_response_gradient(adata, x_ref: float, y_ref: float,
                                  n_bins: int = 10, max_distance: float = None,
                                  metabolite_subset: List[str] = None) -> pd.DataFrame:
    """
    Analyze metabolite gradients as function of distance from drug.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    x_ref, y_ref : float
        Drug reference coordinates
    n_bins : int
        Number of distance bins
    max_distance : float, optional
        Maximum distance to consider
    metabolite_subset : List[str], optional
        Subset of metabolites to analyze

    Returns
    -------
    pd.DataFrame
        Results with mean expression per distance bin
    """
    # Calculate distances
    distances = calculate_drug_distances(adata, x_ref, y_ref, add_to_obs=False)

    # Filter by max distance if specified
    if max_distance is not None:
        mask = distances <= max_distance
        adata_filtered = adata[mask].copy()
        distances = distances[mask]
    else:
        adata_filtered = adata
        max_distance = distances.max()

    # Create distance bins
    bin_edges = np.linspace(0, max_distance, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_labels = np.digitize(distances, bin_edges) - 1

    # Select metabolites
    if metabolite_subset is not None:
        metabolite_idx = [i for i, m in enumerate(adata.var_names) if m in metabolite_subset]
    else:
        metabolite_idx = list(range(adata.n_vars))

    # Calculate mean expression per bin
    results = []
    for bin_idx in range(n_bins):
        mask = bin_labels == bin_idx
        if mask.sum() == 0:
            continue

        # Get expression data for this bin
        if hasattr(adata_filtered, 'layers') and 'log(CPM)' in adata_filtered.layers:
            expr_data = adata_filtered.layers['log(CPM)'][mask][:, metabolite_idx]
        else:
            expr_data = adata_filtered.X[mask][:, metabolite_idx]

        for i, met_idx in enumerate(metabolite_idx):
            results.append({
                'metabolite': adata.var_names[met_idx],
                'bin': bin_idx,
                'distance_center': bin_centers[bin_idx],
                'distance_min': bin_edges[bin_idx],
                'distance_max': bin_edges[bin_idx + 1],
                'mean_expression': np.mean(expr_data[:, i]),
                'std_expression': np.std(expr_data[:, i]),
                'n_spots': mask.sum()
            })

    return pd.DataFrame(results)


def identify_drug_recruited_metabolites(gradient_df: pd.DataFrame,
                                       correlation_threshold: float = 0.7,
                                       p_threshold: float = 0.05) -> pd.DataFrame:
    """
    Identify metabolites with significant distance-dependent changes.

    Parameters
    ----------
    gradient_df : pd.DataFrame
        Results from analyze_drug_response_gradient
    correlation_threshold : float
        Minimum absolute correlation with distance
    p_threshold : float
        P-value threshold for significance

    Returns
    -------
    pd.DataFrame
        Metabolites with significant gradients
    """
    from scipy.stats import pearsonr, spearmanr

    recruited = []
    metabolites = gradient_df['metabolite'].unique()

    for metabolite in metabolites:
        met_data = gradient_df[gradient_df['metabolite'] == metabolite].sort_values('distance_center')

        if len(met_data) < 3:  # Need at least 3 points for correlation
            continue

        # Calculate correlation with distance
        distances = met_data['distance_center'].values
        expressions = met_data['mean_expression'].values

        # Pearson correlation
        pearson_r, pearson_p = pearsonr(distances, expressions)

        # Spearman correlation (for non-linear relationships)
        spearman_r, spearman_p = spearmanr(distances, expressions)

        # Check if significant
        if (abs(pearson_r) > correlation_threshold and pearson_p < p_threshold) or \
           (abs(spearman_r) > correlation_threshold and spearman_p < p_threshold):
            recruited.append({
                'metabolite': metabolite,
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p,
                'direction': 'increasing' if pearson_r > 0 else 'decreasing',
                'max_fold_change': expressions.max() / (expressions.min() + 1e-10)
            })

    return pd.DataFrame(recruited)


def plot_drug_response_heatmap(gradient_df: pd.DataFrame,
                              metabolite_order: List[str] = None,
                              cmap: str = 'RdBu_r',
                              figsize: Tuple[float, float] = (10, 8)) -> Tuple:
    """
    Create heatmap of metabolite expression vs distance from drug.

    Parameters
    ----------
    gradient_df : pd.DataFrame
        Results from analyze_drug_response_gradient
    metabolite_order : List[str], optional
        Order of metabolites (if None, clusters by pattern)
    cmap : str
        Colormap name
    figsize : tuple
        Figure size

    Returns
    -------
    tuple
        (fig, ax) objects
    """
    # Pivot data for heatmap
    pivot_df = gradient_df.pivot(
        index='metabolite',
        columns='distance_center',
        values='mean_expression'
    )

    # Order metabolites
    if metabolite_order is not None:
        pivot_df = pivot_df.loc[metabolite_order]
    else:
        # Cluster by similarity
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import pdist

        # Calculate linkage
        dist_mat = pdist(pivot_df.fillna(0), metric='correlation')
        linkage_mat = linkage(dist_mat, method='average')
        order = leaves_list(linkage_mat)
        pivot_df = pivot_df.iloc[order]

    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)

    # Normalize each row to z-scores
    pivot_norm = pivot_df.subtract(pivot_df.mean(axis=1), axis=0)
    pivot_norm = pivot_norm.divide(pivot_df.std(axis=1), axis=0)

    # Plot heatmap
    im = ax.imshow(pivot_norm, cmap=cmap, aspect='auto', vmin=-2, vmax=2)

    # Set ticks
    ax.set_xticks(range(pivot_df.shape[1]))
    ax.set_xticklabels([f'{d:.0f}' for d in pivot_df.columns], rotation=45)
    ax.set_yticks(range(pivot_df.shape[0]))
    ax.set_yticklabels(pivot_df.index, fontsize=8)

    # Labels
    ax.set_xlabel('Distance from drug (μm)', fontsize=12)
    ax.set_ylabel('Metabolite', fontsize=12)
    ax.set_title('Drug Response Gradient', fontsize=14)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Z-score', fontsize=10)

    plt.tight_layout()
    return fig, ax


def compare_drug_responses(adata, config_df: pd.DataFrame,
                          metabolite: str, drugs: List[str],
                          n_bins: int = 10) -> pd.DataFrame:
    """
    Compare response gradients for a metabolite across different drugs.

    Parameters
    ----------
    adata : AnnData
        Full dataset
    config_df : pd.DataFrame
        Experiment configuration
    metabolite : str
        Metabolite to analyze
    drugs : List[str]
        Drugs to compare
    n_bins : int
        Number of distance bins

    Returns
    -------
    pd.DataFrame
        Comparison results
    """
    results = []

    for drug in drugs:
        drug_configs = config_df[config_df['drug'] == drug]

        for _, config in drug_configs.iterrows():
            # Get section data
            mask = (adata.obs['Experiment'] == str(config['experiment'])) & \
                   (adata.obs['Section'] == str(config['section_num']))

            if not mask.any():
                continue

            ad_section = adata[mask]

            # Apply theta sector filter
            sector_mask = filter_by_theta_sector(
                ad_section,
                config['x_ref'], config['y_ref'],
                config['theta'], theta_range=120
            )

            ad_drug = ad_section[sector_mask]

            # Calculate gradient
            gradient = analyze_drug_response_gradient(
                ad_drug,
                config['x_ref'], config['y_ref'],
                n_bins=n_bins,
                metabolite_subset=[metabolite]
            )

            # Add drug and section info
            gradient['drug'] = drug
            gradient['section'] = config['section']
            gradient['experiment'] = config['experiment']

            results.append(gradient)

    if results:
        return pd.concat(results, ignore_index=True)
    else:
        return pd.DataFrame()


def calculate_drug_synergy(adata, drug1_coords: Tuple[float, float],
                          drug2_coords: Tuple[float, float],
                          metabolite: str, threshold_distance: float = 50) -> Dict:
    """
    Calculate potential drug synergy based on spatial metabolite patterns.

    Parameters
    ----------
    adata : AnnData
        Annotated data object
    drug1_coords, drug2_coords : Tuple[float, float]
        Coordinates of two drug locations
    metabolite : str
        Metabolite to analyze
    threshold_distance : float
        Distance threshold for "near drug" classification

    Returns
    -------
    dict
        Synergy metrics
    """
    # Calculate distances to each drug
    dist1 = calculate_drug_distances(adata, drug1_coords[0], drug1_coords[1], add_to_obs=False)
    dist2 = calculate_drug_distances(adata, drug2_coords[0], drug2_coords[1], add_to_obs=False)

    # Classify regions
    near_drug1_only = (dist1 < threshold_distance) & (dist2 >= threshold_distance)
    near_drug2_only = (dist2 < threshold_distance) & (dist1 >= threshold_distance)
    near_both = (dist1 < threshold_distance) & (dist2 < threshold_distance)
    near_neither = (dist1 >= threshold_distance) & (dist2 >= threshold_distance)

    # Get metabolite index
    met_idx = list(adata.var_names).index(metabolite)

    # Extract expression values
    if hasattr(adata, 'layers') and 'log(CPM)' in adata.layers:
        expr = adata.layers['log(CPM)'][:, met_idx]
    else:
        expr = adata.X[:, met_idx]

    # Calculate mean expression in each region
    results = {
        'metabolite': metabolite,
        'mean_drug1_only': np.mean(expr[near_drug1_only]) if near_drug1_only.any() else np.nan,
        'mean_drug2_only': np.mean(expr[near_drug2_only]) if near_drug2_only.any() else np.nan,
        'mean_both_drugs': np.mean(expr[near_both]) if near_both.any() else np.nan,
        'mean_neither': np.mean(expr[near_neither]) if near_neither.any() else np.nan,
        'n_drug1_only': near_drug1_only.sum(),
        'n_drug2_only': near_drug2_only.sum(),
        'n_both_drugs': near_both.sum(),
        'n_neither': near_neither.sum()
    }

    # Calculate synergy score (Bliss independence)
    if not np.isnan(results['mean_drug1_only']) and not np.isnan(results['mean_drug2_only']):
        expected_combined = results['mean_drug1_only'] + results['mean_drug2_only'] - \
                          (results['mean_drug1_only'] * results['mean_drug2_only'])
        if not np.isnan(results['mean_both_drugs']):
            results['synergy_score'] = results['mean_both_drugs'] - expected_combined
            results['synergy_type'] = 'synergistic' if results['synergy_score'] > 0 else 'antagonistic'
        else:
            results['synergy_score'] = np.nan
            results['synergy_type'] = 'undefined'
    else:
        results['synergy_score'] = np.nan
        results['synergy_type'] = 'undefined'

    return results


def visualize_drug_sectors_overview(adata, config_df: pd.DataFrame,
                                   figsize: Tuple[float, float] = (15, 10)) -> plt.Figure:
    """
    Create overview visualization of all drug sectors.

    Parameters
    ----------
    adata : AnnData
        Full dataset
    config_df : pd.DataFrame
        Experiment configuration
    figsize : tuple
        Figure size

    Returns
    -------
    plt.Figure
        Figure object
    """
    # Get unique sections
    sections = config_df['section'].unique()
    n_sections = len(sections)

    # Calculate subplot grid
    n_cols = int(np.ceil(np.sqrt(n_sections)))
    n_rows = int(np.ceil(n_sections / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_sections > 1 else [axes]

    for idx, section in enumerate(sorted(sections)):
        ax = axes[idx]
        section_configs = config_df[config_df['section'] == section]

        # Get section data
        exp_val = str(section_configs['experiment'].iloc[0])
        sec_val = str(section_configs['section_num'].iloc[0])
        mask = (adata.obs['Experiment'] == exp_val) & (adata.obs['Section'] == sec_val)

        if not mask.any():
            ax.set_visible(False)
            continue

        ad_section = adata[mask]

        # Plot all spots
        ax.scatter(ad_section.obs.x, ad_section.obs.y, s=1, alpha=0.3, c='gray')

        # Color code for each drug
        colors = plt.cm.tab10(np.linspace(0, 1, len(section_configs)))

        for i, (_, config) in enumerate(section_configs.iterrows()):
            # Add drug location
            ax.scatter(config['x_ref'], config['y_ref'], c=[colors[i]], s=100,
                      marker='*', label=config['drug'], edgecolor='black', linewidth=1)

            # Add sector wedge
            wedge = Wedge(
                (config['x_ref'], config['y_ref']), 75,
                config['theta'], config['theta'] + 120,
                facecolor=colors[i], alpha=0.2
            )
            ax.add_patch(wedge)

        ax.set_title(f"Section {section}", fontsize=10)
        ax.set_aspect('equal')
        ax.legend(loc='best', fontsize=6)
        ax.set_xlabel('X', fontsize=8)
        ax.set_ylabel('Y', fontsize=8)

    # Hide unused subplots
    for idx in range(n_sections, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Drug Sector Overview', fontsize=14, fontweight='bold')
    plt.tight_layout()

    return fig