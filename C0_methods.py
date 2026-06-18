"""
C0_methods.py - Shared functions for C0* notebooks (Registration/Classification analysis)

Author: Veronika Pister
MIT Biological Engineering
Date: December 2024

This module contains shared utility functions for cross-modal classification,
LOSO (Leave-One-Section-Out) cross-validation, and ROC visualization
that are used across multiple C0* notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
                           roc_curve, auc, precision_recall_curve,
                           average_precision_score, f1_score,
                           matthews_corrcoef, balanced_accuracy_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils import resample
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Union
import anndata as ad


def leave_one_section_out_classifier(histology_of_interest, ad_prot_removed,
                                    target_size=10_000, balance_classes=True,
                                    verbose=True):
    """
    Train a logistic regression classifier using Leave-One-Section-Out cross-validation
    for histology classification.

    Parameters
    ----------
    histology_of_interest : str
        The histology region to classify (e.g., 'Vessel', 'Tumor')
    ad_prot_removed : AnnData
        The AnnData object with metabolite data and histology annotations
    target_size : int
        Target size for subsampling per section (if needed to balance computational load)
    balance_classes : bool
        Whether to balance classes within each training fold
    verbose : bool
        Whether to print progress and results

    Returns
    -------
    dict
        Dictionary containing:
        - 'predictions': All predictions across folds
        - 'probabilities': Prediction probabilities
        - 'true_labels': True labels
        - 'sections': Section IDs
        - 'section_scores': Per-section performance metrics
        - 'feature_importances_mean': Average feature importances across folds
        - 'feature_importances_std': Std of feature importances
        - 'overall_metrics': Overall performance metrics
    """
    # Prepare data
    if verbose:
        print(f"\n{'='*60}")
        print(f"LOSO Classification for: {histology_of_interest}")
        print(f"{'='*60}")

    # Extract features and labels
    if 'scaled_normalized' in ad_prot_removed.layers:
        X = ad_prot_removed.layers['scaled_normalized']
    else:
        X = ad_prot_removed.layers['log(CPM)']  # Fallback to log(CPM)

    y = (ad_prot_removed.obs['Histology'] == histology_of_interest).astype(int).values
    sections = ad_prot_removed.obs['Section'].values

    # Get unique sections
    unique_sections = np.unique(sections)
    n_sections = len(unique_sections)

    if verbose:
        print(f"Total samples: {len(y)}")
        print(f"Positive samples: {np.sum(y)} ({100*np.mean(y):.1f}%)")
        print(f"Number of sections: {n_sections}")
        print(f"Sections: {unique_sections}")

    # Initialize storage for results
    all_predictions = []
    all_probabilities = []
    all_true_labels = []
    all_sections = []
    section_scores = {}
    feature_importances = []

    # Setup LOSO cross-validation
    logo = LeaveOneGroupOut()

    # Progress bar
    pbar = tqdm(logo.split(X, y, sections), total=n_sections, desc="LOSO Cross-Validation")

    for fold_idx, (train_idx, test_idx) in enumerate(pbar):
        # Get train/test data
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        test_section = sections[test_idx[0]]

        # Update progress bar
        pbar.set_description(f"LOSO CV - Testing on section {test_section}")

        # Skip if test section has only one class
        if len(np.unique(y_test)) < 2:
            if verbose:
                print(f"\nWarning: Section {test_section} has only one class, skipping...")
            continue

        # Balance training classes if requested
        if balance_classes:
            # Find minority class size in training data
            n_pos = np.sum(y_train == 1)
            n_neg = np.sum(y_train == 0)
            min_class_size = min(n_pos, n_neg)

            if min_class_size > 0:  # Only if both classes exist
                # Subsample to balance classes
                pos_indices = np.where(y_train == 1)[0]
                neg_indices = np.where(y_train == 0)[0]

                # Sample from each class
                if n_pos > min_class_size:
                    pos_indices = resample(pos_indices, n_samples=min_class_size, random_state=42)
                if n_neg > min_class_size:
                    neg_indices = resample(neg_indices, n_samples=min_class_size, random_state=42)

                # Combine balanced indices
                balanced_idx = np.concatenate([pos_indices, neg_indices])
                X_train = X_train[balanced_idx]
                y_train = y_train[balanced_idx]

        # Standardize features
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Train logistic regression
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        # Store results
        all_predictions.extend(y_pred)
        all_probabilities.extend(y_proba)
        all_true_labels.extend(y_test)
        all_sections.extend([test_section] * len(y_test))

        # Calculate section-specific metrics
        section_acc = accuracy_score(y_test, y_pred)
        if len(np.unique(y_test)) > 1:  # Only calculate AUC if both classes present
            section_auc = roc_auc_score(y_test, y_proba)
        else:
            section_auc = np.nan

        section_scores[test_section] = {
            'accuracy': section_acc,
            'auc': section_auc,
            'n_samples': len(y_test),
            'n_positive': np.sum(y_test),
            'precision_positive': np.sum((y_pred == 1) & (y_test == 1)) / max(np.sum(y_pred == 1), 1),
            'recall_positive': np.sum((y_pred == 1) & (y_test == 1)) / max(np.sum(y_test == 1), 1)
        }

        # Store feature importances (coefficients)
        feature_importances.append(model.coef_[0])

    # Convert to arrays
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_true_labels = np.array(all_true_labels)
    all_sections = np.array(all_sections)

    # Calculate overall metrics
    overall_accuracy = accuracy_score(all_true_labels, all_predictions)
    overall_auc = roc_auc_score(all_true_labels, all_probabilities)

    # Get confusion matrix
    cm = confusion_matrix(all_true_labels, all_predictions)

    # Average feature importances
    avg_feature_importance = np.mean(feature_importances, axis=0)
    std_feature_importance = np.std(feature_importances, axis=0)

    # Create results dictionary
    results = {
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'true_labels': all_true_labels,
        'sections': all_sections,
        'section_scores': section_scores,
        'feature_importances_mean': avg_feature_importance,
        'feature_importances_std': std_feature_importance,
        'overall_metrics': {
            'accuracy': overall_accuracy,
            'auc': overall_auc,
            'confusion_matrix': cm,
            'n_total': len(all_true_labels),
            'n_positive': np.sum(all_true_labels),
            'n_sections_used': len(section_scores)
        }
    }

    # Print summary if verbose
    if verbose:
        print(f"\n{'='*40}")
        print(f"Overall Results for {histology_of_interest}:")
        print(f"{'='*40}")
        print(f"Overall Accuracy: {overall_accuracy:.3f}")
        print(f"Overall AUC: {overall_auc:.3f}")
        print(f"Confusion Matrix:")
        print(cm)
        print(f"\nPer-Section Performance:")
        print(f"{'Section':<10} {'Accuracy':<10} {'AUC':<10} {'N_samples':<10}")
        print("-"*40)
        for section, scores in section_scores.items():
            auc_str = f"{scores['auc']:.3f}" if not np.isnan(scores['auc']) else "N/A"
            print(f"{section:<10} {scores['accuracy']:.3f}      {auc_str:<10} {scores['n_samples']:<10}")

    return results


def plot_stylized_loso_roc(loso_results_dict, title='H&E Region ROC', save_path=None):
    """
    Plot stylized ROC curves from LOSO classifier results.

    Parameters
    ----------
    loso_results_dict : dict
        Dictionary with keys as class names and values as LOSO result dictionaries
        Example: {'Muscle': vessel_results, 'Tumor': tumor_results, ...}
    title : str
        Title for the plot
    save_path : str
        Optional path to save the figure

    Returns
    -------
    None
        Displays the plot and optionally saves it
    """
    # Set figure size and create figure
    plt.figure(figsize=(7, 7))

    # Define colors matching the reference image style
    colors = {
        'Muscle': '#4472C4',      # Blue
        'Vessel': '#4472C4',       # Blue (alias for Muscle)
        'Stroma': '#ED7D31',       # Orange
        'Cell Death': '#70AD47',   # Green
        'Tumor': '#9A6DD7'         # Purple
    }

    # Plot each ROC curve
    for class_name, results in loso_results_dict.items():
        # Extract true labels and probabilities from LOSO results
        y_true = results['true_labels']
        y_proba = results['probabilities']

        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        # Get color for this class
        color = colors.get(class_name, '#808080')  # Default to gray

        # Plot with style matching reference
        plt.plot(fpr, tpr, linewidth=2.5,
                label=f'{class_name} (AUC: {roc_auc:.2f})',
                color=color, alpha=0.9)

    # Plot random chance line (diagonal)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5,
            label='Random Chance', alpha=0.5,
            dashes=[5, 5])

    # Styling to match reference
    plt.xlabel('False Positive Rate', fontsize=20, fontfamily='sans-serif')
    plt.ylabel('True Positive Rate', fontsize=20, fontfamily='sans-serif')
    plt.title(title, fontsize=22, fontweight='normal', fontfamily='sans-serif')

    # Set axis limits
    plt.xlim([0, 1])
    plt.ylim([0, 1.0])

    # Grid off
    plt.grid(False)

    # Tick styling
    plt.gca().tick_params(axis='both', which='major', labelsize=14)
    plt.xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Legend styling - matching the box style in reference
    legend = plt.legend(loc='lower right', fontsize=14, frameon=True,
                      fancybox=False, shadow=False,
                      edgecolor='black', facecolor='white',
                      borderpad=1, columnspacing=1, handlelength=2)
    legend.get_frame().set_linewidth(1.5)
    legend.get_frame().set_alpha(0.95)

    # Aspect ratio
    plt.gca().set_aspect('equal')

    # Spines
    for spine in plt.gca().spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_stylized_cn_roc(cn_results_dict, title='Proteomic Region ROC', save_path=None):
    """
    Plot stylized ROC curves for dominant CN classifiers.

    Parameters
    ----------
    cn_results_dict : dict
        Dictionary with CN names as keys and LOSO result dictionaries as values
    title : str
        Title for the plot
    save_path : str
        Optional path to save the figure

    Returns
    -------
    tuple
        Figure and axes objects
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(6, 6))

    # Define colors for CNs
    cn_colors = {
        'CN0': '#FFB000',  # Orange/Gold - Tumor
        'CN1': '#9467BD',  # Purple - Tumor (Immune-Rich)
        'CN2': '#FF69B4',  # Pink - Immune (Pan-Myeloid)
        'CN3': '#90EE90',  # Light Green - Immune (Non-Macrophage)
        'CN4': '#FF8C00',  # Dark Orange - Tumor (Stroma-rich)
        'CN5': '#DC143C',  # Red - Cell Death
        'CN6': '#4682B4',  # Blue - Immune (Macrophage)
        'CN7': '#8A2BE2',  # Blue Violet - Immune (T cell)
        'CN8': '#20B2AA',  # Teal - Tumor (Proliferative)
    }

    # Map CN names to descriptive labels
    cn_labels = {
        'CN0': 'Tumor',
        'CN1': 'Tumor (Immune-Rich)',
        'CN2': 'Immune (Pan-Myeloid)',
        'CN3': 'Immune (Non-Macrophage)',
        'CN4': 'Tumor (Stroma-rich)',
        'CN5': 'Cell Death',
        'CN6': 'Immune (Macrophage)',
        'CN7': 'Immune (T cell)',
        'CN8': 'Tumor (Proliferative)',
    }

    # Sort CNs for consistent ordering
    sorted_cns = sorted(cn_results_dict.keys(), key=lambda x: int(x.replace('CN', '')))

    # Plot each ROC curve
    for cn_name in sorted_cns:
        results = cn_results_dict[cn_name]

        # Extract true labels and probabilities
        y_true = results['true_labels']
        y_proba = results['probabilities']

        # Skip if no valid data
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            continue

        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        # Get color and label for this CN
        color = cn_colors.get(cn_name, '#808080')
        label = cn_labels.get(cn_name, cn_name)

        # Plot with style matching reference
        ax.plot(fpr, tpr, linewidth=2.5,
                label=f'{label} (AUC = {roc_auc:.3f})',
                color=color, alpha=0.9)

    # Plot random chance line
    ax.plot([0, 1], [0, 1], '--', linewidth=2,
            label='Random chance', color='gray', alpha=0.6)

    # Styling
    ax.set_xlabel('False Positive Rate', fontsize=14, fontfamily='sans-serif')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontfamily='sans-serif')
    ax.set_title(title, fontsize=16, fontweight='normal', fontfamily='sans-serif')

    # Set axis limits
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])

    # Grid off
    ax.grid(False)

    # Tick styling
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Legend outside plot area
    legend = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5),
                      fontsize=11, frameon=False)

    # Aspect ratio
    ax.set_aspect('equal')

    # Spines
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_edgecolor('black')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

    return fig, ax


def calculate_classification_metrics(y_true, y_pred, y_proba=None, class_name=""):
    """
    Calculate comprehensive classification metrics, especially for imbalanced datasets.

    Parameters
    ----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_proba : array-like, optional
        Predicted probabilities
    class_name : str
        Name of the class for display

    Returns
    -------
    dict
        Dictionary containing various classification metrics
    """
    metrics = {}

    # Basic metrics
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='binary')
    metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred)

    # If probabilities are provided
    if y_proba is not None:
        metrics['auc'] = roc_auc_score(y_true, y_proba)
        metrics['avg_precision'] = average_precision_score(y_true, y_proba)

        # Find optimal threshold based on F1 score
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
        if len(f1_scores) > 0:
            optimal_threshold_idx = np.argmax(f1_scores)
            metrics['optimal_threshold'] = thresholds[optimal_threshold_idx]
            metrics['optimal_f1'] = f1_scores[optimal_threshold_idx]

    # Get confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm

    # Calculate precision, recall, specificity
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['recall'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0

    if class_name:
        print(f"\nMetrics for {class_name}:")
        print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.3f}")
        print(f"  F1 Score: {metrics['f1_score']:.3f}")
        print(f"  MCC: {metrics['matthews_corrcoef']:.3f}")
        if 'auc' in metrics:
            print(f"  AUC: {metrics['auc']:.3f}")
            print(f"  Average Precision: {metrics['avg_precision']:.3f}")

    return metrics