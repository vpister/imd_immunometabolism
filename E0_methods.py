"""
E0_methods.py - Shared functions for E0* notebooks (GMM/LMM concordance analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for Gaussian Mixture Model (GMM)
pseudobulking analysis, Linear Mixed Model (LMM) coefficient analysis,
and concordance validation that are used across multiple E0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, ttest_ind
from matplotlib_venn import venn2, venn2_circles
from typing import Dict, List, Tuple, Optional, Union, Set
import warnings
warnings.filterwarnings('ignore')


def clean_metabolite_name(name: str) -> str:
    """
    Clean and standardize metabolite names for matching between datasets.

    Parameters
    ----------
    name : str
        Original metabolite name

    Returns
    -------
    str
        Cleaned metabolite name
    """
    # Handle special cases and standardize naming
    replacements = {
        'elcosapentaenoic acid': 'elcosapentaenoic acid',
        'glucose-1-phosphate': 'glucose-1-phosphate',
        'N-Acetyl-cysteine': 'N-Acetyl-cysteine',
        'Uric acid': 'Uric acid',
        'Urocanic acid': 'Urocanic acid',
        'Mandelic acid': 'Mandelic acid',
        'Docosahexaenoic acid(DHA)': 'Docosahexaenoic acid(DHA)',
        'N-acetyl-L-ornithine': 'N-acetyl-L-ornithine',
        'N-Acetyl-L-alanine': 'N-Acetyl-L-alanine'
    }
    return replacements.get(name, name)


def define_lmm_signatures(lmm_df: pd.DataFrame, protein: str,
                         quantile_high: float = 0.9,
                         quantile_low: float = 0.1) -> Dict[str, Set[str]]:
    """
    Define metabolite signatures based on LMM coefficient quantiles.

    Parameters
    ----------
    lmm_df : pd.DataFrame
        DataFrame with LMM results containing 'Protein', 'metabolite', and 'LMM_coef' columns
    protein : str
        Protein marker name (e.g., 'CSF1R', 'MPO')
    quantile_high : float
        Upper quantile threshold for enriched metabolites
    quantile_low : float
        Lower quantile threshold for depleted metabolites

    Returns
    -------
    dict
        Dictionary with 'enriched' and 'depleted' metabolite sets
    """
    # Filter for specific protein
    protein_df = lmm_df[lmm_df['Protein'] == protein].copy()

    # Calculate quantile cutoffs
    top_cutoff = protein_df['LMM_coef'].quantile(quantile_high)
    bottom_cutoff = protein_df['LMM_coef'].quantile(quantile_low)

    # Define signatures
    enriched = set(protein_df[protein_df['LMM_coef'] > top_cutoff]['metabolite'])
    depleted = set(protein_df[protein_df['LMM_coef'] < bottom_cutoff]['metabolite'])

    return {
        'enriched': enriched,
        'depleted': depleted,
        'top_cutoff': top_cutoff,
        'bottom_cutoff': bottom_cutoff
    }


def define_gmm_signatures(gmm_df: pd.DataFrame, marker: str,
                         p_threshold: float = 0.05) -> Dict[str, Set[str]]:
    """
    Define metabolite signatures from GMM pseudobulking results.

    Parameters
    ----------
    gmm_df : pd.DataFrame
        DataFrame with GMM results containing 'Marker', 'Metabolite', 'P_Value', and 'Fold_Change'
    marker : str
        Marker name (e.g., 'CSF1R', 'MPO')
    p_threshold : float
        P-value threshold for significance

    Returns
    -------
    dict
        Dictionary with 'enriched' and 'depleted' metabolite sets
    """
    # Filter for marker and significant results
    marker_df = gmm_df[(gmm_df['Marker'] == marker) & (gmm_df['P_Value'] < p_threshold)].copy()

    # Clean metabolite names
    marker_df['Metabolite_clean'] = marker_df['Metabolite'].apply(clean_metabolite_name)

    # Define signatures based on fold change
    enriched = set(marker_df[marker_df['Fold_Change'] > 1]['Metabolite_clean'])
    depleted = set(marker_df[marker_df['Fold_Change'] < 1]['Metabolite_clean'])

    return {
        'enriched': enriched,
        'depleted': depleted,
        'n_significant': len(marker_df)
    }


def define_combined_signatures(csf1r_lmm: pd.DataFrame, mpo_lmm: pd.DataFrame,
                              quantile: float = 0.1) -> Dict[str, Set[str]]:
    """
    Define combined signatures based on opposing patterns in two markers.

    Parameters
    ----------
    csf1r_lmm : pd.DataFrame
        LMM results for CSF1R
    mpo_lmm : pd.DataFrame
        LMM results for MPO
    quantile : float
        Quantile threshold (e.g., 0.1 for top/bottom decile)

    Returns
    -------
    dict
        Dictionary with 'csf1r_signature' and 'mpo_signature' sets
    """
    # Get top/bottom quantiles for each marker
    csf1r_top = set(csf1r_lmm[csf1r_lmm['LMM_coef'] > csf1r_lmm['LMM_coef'].quantile(1-quantile)]['metabolite'])
    csf1r_bottom = set(csf1r_lmm[csf1r_lmm['LMM_coef'] < csf1r_lmm['LMM_coef'].quantile(quantile)]['metabolite'])
    mpo_top = set(mpo_lmm[mpo_lmm['LMM_coef'] > mpo_lmm['LMM_coef'].quantile(1-quantile)]['metabolite'])
    mpo_bottom = set(mpo_lmm[mpo_lmm['LMM_coef'] < mpo_lmm['LMM_coef'].quantile(quantile)]['metabolite'])

    # Define combined signatures (opposing patterns)
    csf1r_signature = csf1r_top & mpo_bottom  # High in CSF1R, Low in MPO
    mpo_signature = mpo_top & csf1r_bottom    # High in MPO, Low in CSF1R

    return {
        'csf1r_signature': csf1r_signature,
        'mpo_signature': mpo_signature,
        'csf1r_top': csf1r_top,
        'csf1r_bottom': csf1r_bottom,
        'mpo_top': mpo_top,
        'mpo_bottom': mpo_bottom
    }


def calculate_concordance(set1: Set, set2: Set,
                         name1: str = "Set1", name2: str = "Set2") -> Tuple[Dict, Set]:
    """
    Calculate concordance statistics between two sets.

    Parameters
    ----------
    set1, set2 : Set
        Sets to compare
    name1, name2 : str
        Names for the sets

    Returns
    -------
    tuple
        (statistics_dict, overlap_set)
    """
    overlap = set1 & set2
    union = set1 | set2

    stats = {
        f'{name1}_size': len(set1),
        f'{name2}_size': len(set2),
        'overlap': len(overlap),
        'union': len(union),
        f'{name2}_coverage': len(overlap) / max(len(set2), 1) if len(set2) > 0 else 0,
        f'{name1}_coverage': len(overlap) / max(len(set1), 1) if len(set1) > 0 else 0,
        'jaccard_index': len(overlap) / len(union) if len(union) > 0 else 0
    }

    return stats, overlap


def calculate_signature_validation(signature: Set, gmm_data: pd.DataFrame,
                                  expected_direction: str) -> Tuple[float, List, List]:
    """
    Calculate percentage of signature metabolites that validate in GMM.

    Parameters
    ----------
    signature : Set
        Set of metabolite names
    gmm_data : pd.DataFrame
        GMM results dataframe
    expected_direction : str
        'enriched' or 'depleted'

    Returns
    -------
    tuple
        (percentage_validated, tested_metabolites, significant_metabolites)
    """
    if len(signature) == 0:
        return 0, [], []

    # Clean metabolite names in GMM data if not already done
    if 'Metabolite_clean' not in gmm_data.columns:
        gmm_data['Metabolite_clean'] = gmm_data['Metabolite'].apply(clean_metabolite_name)

    tested = []
    significant_correct_direction = []

    for metabolite in signature:
        # Check if metabolite was tested in GMM
        gmm_match = gmm_data[gmm_data['Metabolite_clean'] == metabolite]
        if len(gmm_match) > 0:
            tested.append(metabolite)
            p_val = gmm_match['P_Value'].values[0]
            fc = gmm_match['Fold_Change'].values[0]

            # Check if significant and in expected direction
            if p_val < 0.05:
                if expected_direction == 'enriched' and fc > 1:
                    significant_correct_direction.append(metabolite)
                elif expected_direction == 'depleted' and fc < 1:
                    significant_correct_direction.append(metabolite)

    percentage = 100 * len(significant_correct_direction) / len(signature)
    return percentage, tested, significant_correct_direction


def plot_concordance_venn(lmm_signatures: Dict, gmm_signatures: Dict,
                         title: str = 'Concordance Analysis',
                         save_path: str = None) -> Tuple:
    """
    Create Venn diagrams showing concordance between LMM and GMM signatures.

    Parameters
    ----------
    lmm_signatures : Dict
        Dictionary with 'enriched' and 'depleted' sets from LMM
    gmm_signatures : Dict
        Dictionary with 'enriched' and 'depleted' sets from GMM
    title : str
        Main title for the plot
    save_path : str, optional
        Path to save the figure

    Returns
    -------
    tuple
        (fig, axes) objects
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Colors
    lmm_color = '#FFB6C1'  # Light pink for LMM
    gmm_color = '#87CEEB'  # Sky blue for GMM

    # Enriched concordance
    ax = axes[0]
    venn = venn2([lmm_signatures['enriched'], gmm_signatures['enriched']],
                 set_labels=('LMM\nTop Decile', 'GMM\nHigh>Low'),
                 set_colors=(lmm_color, gmm_color),
                 alpha=0.7,
                 ax=ax)
    venn2_circles([lmm_signatures['enriched'], gmm_signatures['enriched']],
                  linewidth=1.5, color='gray', ax=ax)
    ax.set_title('Enriched Metabolites', fontsize=12, fontweight='bold')

    # Calculate overlap statistics
    overlap = len(lmm_signatures['enriched'] & gmm_signatures['enriched'])
    if len(gmm_signatures['enriched']) > 0:
        pct = 100 * overlap / len(gmm_signatures['enriched'])
        ax.text(0.5, -0.15, f'GMM coverage: {overlap}/{len(gmm_signatures["enriched"])} ({pct:.0f}%)',
                transform=ax.transAxes, ha='center', fontsize=9)

    # Depleted concordance
    ax = axes[1]
    venn = venn2([lmm_signatures['depleted'], gmm_signatures['depleted']],
                 set_labels=('LMM\nBottom Decile', 'GMM\nLow>High'),
                 set_colors=(lmm_color, gmm_color),
                 alpha=0.7,
                 ax=ax)
    venn2_circles([lmm_signatures['depleted'], gmm_signatures['depleted']],
                  linewidth=1.5, color='gray', ax=ax)
    ax.set_title('Depleted Metabolites', fontsize=12, fontweight='bold')

    overlap = len(lmm_signatures['depleted'] & gmm_signatures['depleted'])
    if len(gmm_signatures['depleted']) > 0:
        pct = 100 * overlap / len(gmm_signatures['depleted'])
        ax.text(0.5, -0.15, f'GMM coverage: {overlap}/{len(gmm_signatures["depleted"])} ({pct:.0f}%)',
                transform=ax.transAxes, ha='center', fontsize=9)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, axes


def plot_lmm_gmm_correlation(lmm_df: pd.DataFrame, gmm_df: pd.DataFrame,
                            marker: str, save_path: str = None) -> Tuple:
    """
    Plot correlation between LMM coefficients and GMM fold changes.

    Parameters
    ----------
    lmm_df : pd.DataFrame
        LMM results with 'metabolite' and 'LMM_coef' columns
    gmm_df : pd.DataFrame
        GMM results with 'Metabolite', 'Log2FC', and 'P_Value' columns
    marker : str
        Marker name for title
    save_path : str, optional
        Path to save the figure

    Returns
    -------
    tuple
        (fig, ax, correlation_stats)
    """
    # Clean metabolite names
    gmm_df = gmm_df.copy()
    gmm_df['Metabolite_clean'] = gmm_df['Metabolite'].apply(clean_metabolite_name)

    # Merge data
    merged = pd.merge(
        lmm_df[['metabolite', 'LMM_coef']],
        gmm_df[['Metabolite_clean', 'Log2FC', 'P_Value']],
        left_on='metabolite',
        right_on='Metabolite_clean',
        how='inner'
    )

    fig, ax = plt.subplots(figsize=(6, 6))

    if len(merged) > 0:
        # Color by significance
        colors = ['red' if p < 0.05 else 'gray' for p in merged['P_Value']]
        ax.scatter(merged['LMM_coef'], merged['Log2FC'],
                  alpha=0.6, s=50, c=colors)

        # Calculate correlation
        if len(merged) > 2:
            corr, pval = pearsonr(merged['LMM_coef'], merged['Log2FC'])
            ax.text(0.05, 0.95, f'Pearson r = {corr:.3f}\np = {pval:.3e}',
                   transform=ax.transAxes, fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            correlation_stats = {'pearson_r': corr, 'p_value': pval, 'n_metabolites': len(merged)}
        else:
            correlation_stats = {'pearson_r': np.nan, 'p_value': np.nan, 'n_metabolites': len(merged)}

        # Add reference lines
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(0, color='gray', linestyle='--', alpha=0.5)

        ax.set_xlabel('LMM Coefficient', fontsize=11)
        ax.set_ylabel('GMM Log2 Fold Change', fontsize=11)
        ax.set_title(f'{marker}: LMM vs GMM Agreement', fontsize=12, fontweight='bold')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.6, label='Significant (p<0.05)'),
            Patch(facecolor='gray', alpha=0.6, label='Not significant')
        ]
        ax.legend(handles=legend_elements, loc='lower right')
    else:
        correlation_stats = {'pearson_r': np.nan, 'p_value': np.nan, 'n_metabolites': 0}

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, ax, correlation_stats


def analyze_lmm_signature_in_gmm(lmm_signature: Set, gmm_data: pd.DataFrame,
                                marker: str, signature_type: str) -> Dict:
    """
    Analyze which LMM signature metabolites are tested and significant in GMM.

    Parameters
    ----------
    lmm_signature : Set
        Set of metabolites from LMM analysis
    gmm_data : pd.DataFrame
        GMM results dataframe
    marker : str
        Marker name
    signature_type : str
        Type of signature ('Enriched' or 'Depleted')

    Returns
    -------
    dict
        Analysis results including tested and significant metabolites
    """
    # Clean metabolite names if needed
    if 'Metabolite_clean' not in gmm_data.columns:
        gmm_data['Metabolite_clean'] = gmm_data['Metabolite'].apply(clean_metabolite_name)

    tested_in_gmm = []
    significant_in_gmm = []
    p_values = []
    fold_changes = []

    for metabolite in lmm_signature:
        # Check if metabolite was tested in GMM
        gmm_match = gmm_data[gmm_data['Metabolite_clean'] == metabolite]
        if len(gmm_match) > 0:
            tested_in_gmm.append(metabolite)
            p_val = gmm_match['P_Value'].values[0]
            fc = gmm_match['Fold_Change'].values[0]
            p_values.append(p_val)
            fold_changes.append(fc)
            if p_val < 0.05:
                significant_in_gmm.append(metabolite)

    results = {
        'marker': marker,
        'signature_type': signature_type,
        'lmm_signature_size': len(lmm_signature),
        'tested_in_gmm': tested_in_gmm,
        'n_tested': len(tested_in_gmm),
        'significant_in_gmm': significant_in_gmm,
        'n_significant': len(significant_in_gmm),
        'pct_tested': 100 * len(tested_in_gmm) / max(len(lmm_signature), 1),
        'pct_significant': 100 * len(significant_in_gmm) / max(len(lmm_signature), 1),
        'p_values': p_values,
        'fold_changes': fold_changes
    }

    return results


def get_gmm_stats(metabolite: str, gmm_data: pd.DataFrame) -> Optional[Dict]:
    """
    Get GMM statistics for a specific metabolite.

    Parameters
    ----------
    metabolite : str
        Metabolite name
    gmm_data : pd.DataFrame
        GMM results dataframe

    Returns
    -------
    dict or None
        Statistics dictionary or None if not found
    """
    if 'Metabolite_clean' not in gmm_data.columns:
        gmm_data['Metabolite_clean'] = gmm_data['Metabolite'].apply(clean_metabolite_name)

    match = gmm_data[gmm_data['Metabolite_clean'] == metabolite]
    if len(match) > 0:
        return {
            'p_value': match['P_Value'].values[0],
            'fold_change': match['Fold_Change'].values[0],
            'log2fc': match['Log2FC'].values[0] if 'Log2FC' in match.columns else np.log2(match['Fold_Change'].values[0])
        }
    return None


def perform_gmm_pseudobulking(adata, marker_col: str, threshold_method: str = 'gmm',
                             n_components: int = 2, random_state: int = 42) -> pd.DataFrame:
    """
    Perform GMM-based pseudobulking for metabolite analysis.

    Parameters
    ----------
    adata : AnnData
        Annotated data object with metabolite data
    marker_col : str
        Column name containing marker expression values
    threshold_method : str
        Method for thresholding ('gmm', 'median', 'quantile')
    n_components : int
        Number of GMM components
    random_state : int
        Random state for reproducibility

    Returns
    -------
    pd.DataFrame
        Results dataframe with fold changes and p-values
    """
    from sklearn.mixture import GaussianMixture

    # Get marker expression
    marker_expr = adata.obs[marker_col].values

    # Determine threshold
    if threshold_method == 'gmm':
        gmm = GaussianMixture(n_components=n_components, random_state=random_state)
        gmm.fit(marker_expr.reshape(-1, 1))
        labels = gmm.predict(marker_expr.reshape(-1, 1))

        # Identify high/low groups (higher mean = high group)
        means = [marker_expr[labels == i].mean() for i in range(n_components)]
        high_label = np.argmax(means)
        low_label = np.argmin(means)

        high_mask = labels == high_label
        low_mask = labels == low_label

    elif threshold_method == 'median':
        threshold = np.median(marker_expr)
        high_mask = marker_expr > threshold
        low_mask = marker_expr <= threshold

    elif threshold_method == 'quantile':
        high_mask = marker_expr > np.quantile(marker_expr, 0.75)
        low_mask = marker_expr < np.quantile(marker_expr, 0.25)

    else:
        raise ValueError(f"Unknown threshold method: {threshold_method}")

    # Calculate statistics for each metabolite
    results = []
    for i in range(adata.n_vars):
        metabolite = adata.var_names[i]

        # Get values for high and low groups
        if hasattr(adata, 'layers') and 'log(CPM)' in adata.layers:
            high_values = adata.layers['log(CPM)'][high_mask, i]
            low_values = adata.layers['log(CPM)'][low_mask, i]
        else:
            high_values = adata.X[high_mask, i]
            low_values = adata.X[low_mask, i]

        # Calculate statistics
        mean_high = np.mean(high_values)
        mean_low = np.mean(low_values)
        fold_change = (mean_high + 1e-10) / (mean_low + 1e-10)
        log2fc = np.log2(fold_change)

        # Perform t-test
        t_stat, p_value = ttest_ind(high_values, low_values)

        results.append({
            'Metabolite': metabolite,
            'Marker': marker_col,
            'Mean_High': mean_high,
            'Mean_Low': mean_low,
            'Fold_Change': fold_change,
            'Log2FC': log2fc,
            'T_Statistic': t_stat,
            'P_Value': p_value,
            'N_High': len(high_values),
            'N_Low': len(low_values)
        })

    results_df = pd.DataFrame(results)

    # Add multiple testing correction
    from statsmodels.stats.multitest import multipletests
    _, results_df['P_Adjusted'], _, _ = multipletests(results_df['P_Value'], method='fdr_bh')

    return results_df.sort_values('P_Value')