import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                           average_precision_score, f1_score, matthews_corrcoef,
                           balanced_accuracy_score, classification_report)
import seaborn as sns

def plot_roc_curve_styled(y_true_dict, y_proba_dict, save_path='histology_ROC_styled.svg'):
    """
    Plot ROC curves with style matching the reference image

    Parameters:
    y_true_dict: Dictionary with keys as class names and values as true labels
    y_proba_dict: Dictionary with keys as class names and values as predicted probabilities
    """

    # Set the style
    plt.style.use('default')
    sns.set_palette("husl")

    fig, ax = plt.subplots(figsize=(7, 7))

    # Define colors matching the reference image
    colors = {
        'Muscle': '#4472C4',      # Blue
        'Stroma': '#ED7D31',      # Orange
        'Cell Death': '#70AD47',  # Green
        'Tumor': '#9A6DD7'        # Purple
    }

    # If these are the keys used in your dict, map them
    color_map = {
        'Vessel': colors.get('Muscle', '#4472C4'),
        'Stroma': colors.get('Stroma', '#ED7D31'),
        'Cell Death': colors.get('Cell Death', '#70AD47'),
        'Tumor': colors.get('Tumor', '#9A6DD7')
    }

    # Plot each ROC curve
    for idx, (class_name, y_true) in enumerate(y_true_dict.items()):
        y_proba = y_proba_dict[class_name]
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        # Use color from map or cycle through colors
        color = color_map.get(class_name, list(colors.values())[idx % len(colors)])

        ax.plot(fpr, tpr, linewidth=2.5,
                label=f'{class_name} (AUC: {roc_auc:.2f})',
                color=color, alpha=0.9)

    # Plot random chance line (diagonal)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5,
            label='Random Chance', alpha=0.5,
            dashes=[5, 5])  # Dotted style matching reference

    # Styling to match reference
    ax.set_xlabel('False Positive Rate', fontsize=20, fontfamily='sans-serif')
    ax.set_ylabel('True Positive Rate', fontsize=20, fontfamily='sans-serif')
    ax.set_title('H&E Region ROC', fontsize=22, fontweight='normal', fontfamily='sans-serif')

    # Set axis limits
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.0])

    # Grid styling
    ax.grid(False)

    # Tick styling
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])

    # Legend styling - matching the box style in reference
    legend = ax.legend(loc='lower right', fontsize=14, frameon=True,
                      fancybox=False, shadow=False,
                      edgecolor='black', facecolor='white',
                      borderpad=1, columnspacing=1, handlelength=2)
    legend.get_frame().set_linewidth(1.5)
    legend.get_frame().set_alpha(0.95)

    # Aspect ratio
    ax.set_aspect('equal')

    # Spines
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    return fig, ax


def plot_precision_recall_curves(y_true_dict, y_proba_dict, save_path='histology_PR_curves.svg'):
    """
    Plot Precision-Recall curves for imbalanced data

    Parameters:
    y_true_dict: Dictionary with keys as class names and values as true labels
    y_proba_dict: Dictionary with keys as class names and values as predicted probabilities
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Define colors
    colors = {
        'Muscle': '#4472C4',
        'Stroma': '#ED7D31',
        'Cell Death': '#70AD47',
        'Tumor': '#9A6DD7'
    }

    # Precision-Recall Curve
    for idx, (class_name, y_true) in enumerate(y_true_dict.items()):
        y_proba = y_proba_dict[class_name]
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        avg_precision = average_precision_score(y_true, y_proba)

        color = colors.get(class_name, list(colors.values())[idx % len(colors)])

        ax1.plot(recall, precision, linewidth=2.5,
                label=f'{class_name} (AP: {avg_precision:.2f})',
                color=color, alpha=0.9)

    # Calculate baseline (proportion of positive class)
    for class_name, y_true in y_true_dict.items():
        baseline = np.sum(y_true) / len(y_true)
        ax1.axhline(y=baseline, linestyle=':', alpha=0.3, color='gray')

    ax1.set_xlabel('Recall', fontsize=16)
    ax1.set_ylabel('Precision', fontsize=16)
    ax1.set_title('Precision-Recall Curves', fontsize=18)
    ax1.legend(loc='lower left', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])

    # F1 Score vs Threshold
    for idx, (class_name, y_true) in enumerate(y_true_dict.items()):
        y_proba = y_proba_dict[class_name]
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

        # Calculate F1 scores for each threshold
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)

        color = colors.get(class_name, list(colors.values())[idx % len(colors)])

        ax2.plot(thresholds, f1_scores, linewidth=2.5,
                label=f'{class_name} (Max F1: {np.max(f1_scores):.2f})',
                color=color, alpha=0.9)

    ax2.set_xlabel('Threshold', fontsize=16)
    ax2.set_ylabel('F1 Score', fontsize=16)
    ax2.set_title('F1 Score vs Decision Threshold', fontsize=18)
    ax2.legend(loc='lower right', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    return fig, (ax1, ax2)


def calculate_imbalanced_metrics(y_true, y_pred, y_proba=None, class_name=""):
    """
    Calculate metrics that are more suitable for imbalanced datasets

    Parameters:
    y_true: True labels
    y_pred: Predicted labels
    y_proba: Predicted probabilities (optional)
    class_name: Name of the class for display
    """

    metrics = {}

    # Basic metrics
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['f1_score'] = f1_score(y_true, y_pred, average='binary')
    metrics['matthews_corrcoef'] = matthews_corrcoef(y_true, y_pred)

    # If probabilities are provided
    if y_proba is not None:
        metrics['avg_precision'] = average_precision_score(y_true, y_proba)

        # Find optimal threshold based on F1 score
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-10)
        optimal_threshold_idx = np.argmax(f1_scores)
        metrics['optimal_threshold'] = thresholds[optimal_threshold_idx]
        metrics['optimal_f1'] = f1_scores[optimal_threshold_idx]

    # Get classification report
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics['precision'] = report['1']['precision'] if '1' in report else report['1.0']['precision']
    metrics['recall'] = report['1']['recall'] if '1' in report else report['1.0']['recall']
    metrics['specificity'] = report['0']['recall'] if '0' in report else report['0.0']['recall']

    # Print formatted results
    print(f"\n{'='*50}")
    print(f"Imbalanced Metrics for {class_name}")
    print(f"{'='*50}")
    print(f"Balanced Accuracy:     {metrics['balanced_accuracy']:.3f}")
    print(f"F1 Score:             {metrics['f1_score']:.3f}")
    print(f"Matthews Corr Coef:   {metrics['matthews_corrcoef']:.3f}")
    print(f"Precision:            {metrics['precision']:.3f}")
    print(f"Recall (Sensitivity): {metrics['recall']:.3f}")
    print(f"Specificity:          {metrics['specificity']:.3f}")

    if y_proba is not None:
        print(f"Average Precision:    {metrics['avg_precision']:.3f}")
        print(f"Optimal Threshold:    {metrics['optimal_threshold']:.3f}")
        print(f"Optimal F1 Score:     {metrics['optimal_f1']:.3f}")

    return metrics


def plot_metrics_comparison(metrics_dict, save_path='metrics_comparison.svg'):
    """
    Create a bar plot comparing different metrics across classes
    """

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    metrics_to_plot = ['balanced_accuracy', 'f1_score', 'matthews_corrcoef',
                      'precision', 'recall', 'avg_precision']
    titles = ['Balanced Accuracy', 'F1 Score', 'Matthews Correlation',
             'Precision', 'Recall', 'Average Precision']

    colors = {
        'Muscle': '#4472C4',
        'Stroma': '#ED7D31',
        'Cell Death': '#70AD47',
        'Tumor': '#9A6DD7'
    }

    for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
        ax = axes[idx]

        classes = list(metrics_dict.keys())
        values = [metrics_dict[cls].get(metric, 0) for cls in classes]
        bars = ax.bar(classes, values, color=[colors.get(cls, 'gray') for cls in classes])

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}', ha='center', va='bottom', fontsize=10)

        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.set_ylabel('Score', fontsize=12)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    return fig


# Example usage
if __name__ == "__main__":
    # This is example code - replace with your actual data
    print("Example usage:")
    print("="*50)
    print("""
    # Load your data
    y_true_dict = {
        'Muscle': y_test_v,
        'Stroma': y_test_s,
        'Cell Death': y_test_d,
        'Tumor': y_test_t
    }

    y_proba_dict = {
        'Muscle': y_proba_v,
        'Stroma': y_proba_s,
        'Cell Death': y_proba_d,
        'Tumor': y_proba_t
    }

    # Plot styled ROC curves
    plot_roc_curve_styled(y_true_dict, y_proba_dict)

    # Plot Precision-Recall curves
    plot_precision_recall_curves(y_true_dict, y_proba_dict)

    # Calculate imbalanced metrics for each class
    metrics_dict = {}
    for class_name in y_true_dict.keys():
        y_pred = (y_proba_dict[class_name] > 0.5).astype(int)
        metrics_dict[class_name] = calculate_imbalanced_metrics(
            y_true_dict[class_name],
            y_pred,
            y_proba_dict[class_name],
            class_name
        )

    # Plot comparison
    plot_metrics_comparison(metrics_dict)
    """)