# Export all pseudobulk data to CSV
# Run this after the GMM cutoff analysis notebook

import pandas as pd
import numpy as np
from scipy import stats

def process_pseudobulk_for_export(paired_df, unpaired_df, metabolite_list, marker_name, metabolite_group):
    """Process paired and unpaired data into long format for CSV export"""
    export_data = []

    # Process paired data
    for _, row in paired_df.iterrows():
        mouse_section = row['Mouse_Section']
        mouse = mouse_section.split('_')[0] if '_' in mouse_section else mouse_section
        section = mouse_section

        for metab_col in metabolite_list:
            metab_name = metab_col.replace('metabolite_', '')

            # Low category data point
            if not pd.isna(row[f'{metab_col}_low']):
                export_data.append({
                    'Mouse': mouse,
                    'Section': section,
                    'Mouse_Section': mouse_section,
                    'Metabolite': metab_name,
                    'Metabolite_Group': metabolite_group,
                    'Marker': marker_name,
                    'Category': 'Low',
                    'Value': row[f'{metab_col}_low'],
                    'N_Cells': row['n_cells_low'],
                    'Data_Type': 'Paired'
                })

            # High category data point
            if not pd.isna(row[f'{metab_col}_high']):
                export_data.append({
                    'Mouse': mouse,
                    'Section': section,
                    'Mouse_Section': mouse_section,
                    'Metabolite': metab_name,
                    'Metabolite_Group': metabolite_group,
                    'Marker': marker_name,
                    'Category': 'High',
                    'Value': row[f'{metab_col}_high'],
                    'N_Cells': row['n_cells_high'],
                    'Data_Type': 'Paired'
                })

    # Process unpaired data
    for _, row in unpaired_df.iterrows():
        mouse_section = row['Mouse_Section']
        mouse = mouse_section.split('_')[0] if '_' in mouse_section else mouse_section
        section = mouse_section

        for metab_col in metabolite_list:
            metab_name = metab_col.replace('metabolite_', '')

            # Low category data point (if exists)
            if not pd.isna(row[f'{metab_col}_low']):
                export_data.append({
                    'Mouse': mouse,
                    'Section': section,
                    'Mouse_Section': mouse_section,
                    'Metabolite': metab_name,
                    'Metabolite_Group': metabolite_group,
                    'Marker': marker_name,
                    'Category': 'Low',
                    'Value': row[f'{metab_col}_low'],
                    'N_Cells': row['n_cells_low'],
                    'Data_Type': 'Unpaired'
                })

            # High category data point (if exists)
            if not pd.isna(row[f'{metab_col}_high']):
                export_data.append({
                    'Mouse': mouse,
                    'Section': section,
                    'Mouse_Section': mouse_section,
                    'Metabolite': metab_name,
                    'Metabolite_Group': metabolite_group,
                    'Marker': marker_name,
                    'Category': 'High',
                    'Value': row[f'{metab_col}_high'],
                    'N_Cells': row['n_cells_high'],
                    'Data_Type': 'Unpaired'
                })

    return export_data

def run_paired_t_tests(df):
    """
    Run paired t-tests for all metabolites and markers
    Only uses paired data where both Low and High categories are available
    """
    print("\n" + "="*60)
    print("RUNNING PAIRED T-TESTS")
    print("="*60)

    stats_results = []

    # Get only paired data
    paired_df = df[df['Data_Type'] == 'Paired'].copy()

    if len(paired_df) == 0:
        print("No paired data available for statistical testing")
        return pd.DataFrame()

    # Group by marker and metabolite group for organized testing
    for marker in paired_df['Marker'].unique():
        for metabolite_group in paired_df['Metabolite_Group'].unique():
            marker_group_data = paired_df[
                (paired_df['Marker'] == marker) &
                (paired_df['Metabolite_Group'] == metabolite_group)
            ]

            if len(marker_group_data) == 0:
                continue

            print(f"\n--- {marker} - {metabolite_group} ---")

            for metabolite in marker_group_data['Metabolite'].unique():
                metab_data = marker_group_data[marker_group_data['Metabolite'] == metabolite]

                # Get Low and High values for this metabolite
                low_data = metab_data[metab_data['Category'] == 'Low']
                high_data = metab_data[metab_data['Category'] == 'High']

                # Should have same number of paired observations
                if len(low_data) != len(high_data):
                    print(f"  {metabolite:25s}: Unequal pairs (Low: {len(low_data)}, High: {len(high_data)}) - SKIPPED")
                    continue

                if len(low_data) < 3:  # Need at least 3 pairs for meaningful t-test
                    print(f"  {metabolite:25s}: Too few pairs ({len(low_data)}) - SKIPPED")
                    continue

                # Sort by Pair_ID to ensure proper pairing
                low_sorted = low_data.sort_values('Pair_ID')
                high_sorted = high_data.sort_values('Pair_ID')

                # Verify pairing
                if not (low_sorted['Pair_ID'].values == high_sorted['Pair_ID'].values).all():
                    print(f"  {metabolite:25s}: Pair ID mismatch - SKIPPED")
                    continue

                # Get values for testing
                low_values = low_sorted['Value'].values
                high_values = high_sorted['Value'].values
                low_values_norm = low_sorted['Value_Normalized'].values
                high_values_norm = high_sorted['Value_Normalized'].values

                # Run paired t-tests (raw and normalized values)
                try:
                    # Raw values
                    t_stat_raw, p_val_raw = stats.ttest_rel(high_values, low_values)

                    # Normalized values
                    t_stat_norm, p_val_norm = stats.ttest_rel(high_values_norm, low_values_norm)

                    # Calculate effect size (Cohen's d for paired data)
                    differences_raw = high_values - low_values
                    cohens_d_raw = np.mean(differences_raw) / np.std(differences_raw, ddof=1)

                    differences_norm = high_values_norm - low_values_norm
                    cohens_d_norm = np.mean(differences_norm) / np.std(differences_norm, ddof=1)

                    # Calculate descriptive statistics
                    mean_low = np.mean(low_values)
                    mean_high = np.mean(high_values)
                    fold_change = mean_high / mean_low if mean_low != 0 else np.inf
                    mean_difference = mean_high - mean_low

                    # Significance indicators
                    sig_raw = '***' if p_val_raw < 0.001 else ('**' if p_val_raw < 0.01 else ('*' if p_val_raw < 0.05 else 'ns'))
                    sig_norm = '***' if p_val_norm < 0.001 else ('**' if p_val_norm < 0.01 else ('*' if p_val_norm < 0.05 else 'ns'))

                    print(f"  {metabolite:25s}: p={p_val_raw:.3e} {sig_raw:3s}, FC={fold_change:.2f}, n={len(low_values)}")

                    # Store results
                    stats_results.append({
                        'Marker': marker,
                        'Metabolite_Group': metabolite_group,
                        'Metabolite': metabolite,
                        'N_Pairs': len(low_values),
                        'Mean_Low': mean_low,
                        'Mean_High': mean_high,
                        'Mean_Difference': mean_difference,
                        'Fold_Change': fold_change,
                        'T_Statistic_Raw': t_stat_raw,
                        'P_Value_Raw': p_val_raw,
                        'Cohens_D_Raw': cohens_d_raw,
                        'Significance_Raw': sig_raw,
                        'T_Statistic_Norm': t_stat_norm,
                        'P_Value_Norm': p_val_norm,
                        'Cohens_D_Norm': cohens_d_norm,
                        'Significance_Norm': sig_norm
                    })

                except Exception as e:
                    print(f"  {metabolite:25s}: Error in t-test - {str(e)}")
                    continue

    results_df = pd.DataFrame(stats_results)

    if len(results_df) > 0:
        # Sort by p-value for easier interpretation
        results_df = results_df.sort_values('P_Value_Raw').reset_index(drop=True)

        # Add multiple testing correction (Benjamini-Hochberg)
        from scipy.stats import false_discovery_control
        if len(results_df) > 1:
            results_df['P_Value_Raw_FDR'] = false_discovery_control(results_df['P_Value_Raw'])
            results_df['P_Value_Norm_FDR'] = false_discovery_control(results_df['P_Value_Norm'])
            results_df['Significant_FDR_Raw'] = results_df['P_Value_Raw_FDR'] < 0.05
            results_df['Significant_FDR_Norm'] = results_df['P_Value_Norm_FDR'] < 0.05
        else:
            results_df['P_Value_Raw_FDR'] = results_df['P_Value_Raw']
            results_df['P_Value_Norm_FDR'] = results_df['P_Value_Norm']
            results_df['Significant_FDR_Raw'] = results_df['P_Value_Raw'] < 0.05
            results_df['Significant_FDR_Norm'] = results_df['P_Value_Norm'] < 0.05

        print(f"\n" + "="*60)
        print("STATISTICAL SUMMARY")
        print(f"Total tests performed: {len(results_df)}")
        print(f"Significant (raw p<0.05): {(results_df['P_Value_Raw'] < 0.05).sum()}")
        print(f"Significant (FDR<0.05): {results_df['Significant_FDR_Raw'].sum()}")
        print("="*60)

        # Show top significant results
        significant_results = results_df[results_df['P_Value_Raw'] < 0.05]
        if len(significant_results) > 0:
            print(f"\nTop significant results (p<0.05):")
            for _, row in significant_results.head(10).iterrows():
                print(f"  {row['Marker']:6s} {row['Metabolite']:20s}: p={row['P_Value_Raw']:.3e}, FC={row['Fold_Change']:.2f} {row['Significance_Raw']}")

    return results_df

def export_all_pseudobulk_data():
    """Main function to export all pseudobulk data"""

    print("Processing all pseudobulk datasets for export...")

    all_pseudobulk_data = []

    # Process all datasets (these variables should exist from the notebook)
    datasets_to_process = [
        (paired_mpo_enr, unpaired_mpo_enr, mpo_enriched_metabolites, 'MPO', 'MPO_Enriched'),
        (paired_mpo_depl, unpaired_mpo_depl, csf1r_depleted_metabolites, 'MPO', 'MPO_Depleted'),
        (paired_csf_enr, unpaired_csf_enr, mpo_enriched_metabolites, 'CSF1R', 'CSF1R_with_MPO_Enriched'),
        (paired_csf_depl, unpaired_csf_depl, csf1r_depleted_metabolites, 'CSF1R', 'CSF1R_Depleted')
    ]

    for paired_df, unpaired_df, metabolite_list, marker_name, metabolite_group in datasets_to_process:
        data = process_pseudobulk_for_export(paired_df, unpaired_df, metabolite_list, marker_name, metabolite_group)
        all_pseudobulk_data.extend(data)
        print(f"Processed {marker_name} {metabolite_group}: {len(data)} data points")

    # Create final DataFrame
    final_df = pd.DataFrame(all_pseudobulk_data)

    print(f"\nTotal data points: {len(final_df)}")
    print(f"Unique mice: {final_df['Mouse'].nunique()}")
    print(f"Unique sections: {final_df['Section'].nunique()}")
    print(f"Unique metabolites: {final_df['Metabolite'].nunique()}")

    # Add normalized values (0-1 scale per metabolite)
    print("Adding normalized values...")
    final_df['Value_Normalized'] = np.nan

    for metabolite in final_df['Metabolite'].unique():
        mask = final_df['Metabolite'] == metabolite
        values = final_df.loc[mask, 'Value']

        if len(values) > 0:
            min_val = values.min()
            max_val = values.max()

            if max_val > min_val:
                normalized = (values - min_val) / (max_val - min_val)
            else:
                normalized = pd.Series([0.5] * len(values), index=values.index)

            final_df.loc[mask, 'Value_Normalized'] = normalized

    # Add metadata columns
    print("Adding metadata columns...")

    # Add experiment info based on section naming
    final_df['Experiment'] = final_df['Section'].apply(
        lambda x: 'orig' if x.startswith('20220415')
        else ('rrdev1' if x.startswith(('slide2', 'slide3'))
        else ('rrdev2' if x.startswith(('slide1', 'slide4'))
        else 'unknown'))
    )

    # Add a unique pair ID for paired data
    final_df['Pair_ID'] = final_df.apply(
        lambda row: f"{row['Mouse_Section']}_{row['Metabolite']}_{row['Marker']}"
        if row['Data_Type'] == 'Paired' else np.nan, axis=1
    )

    # Add GMM threshold information (these variables should exist from notebook)
    final_df['GMM_Lower_Mean'] = final_df['Marker'].map({
        'MPO': mpo_lower_mean,
        'CSF1R': csf_lower_mean
    })

    final_df['GMM_Higher_Mean'] = final_df['Marker'].map({
        'MPO': mpo_higher_mean,
        'CSF1R': csf_higher_mean
    })

    # Sort the dataframe
    final_df_sorted = final_df.sort_values([
        'Marker', 'Metabolite_Group', 'Mouse_Section', 'Metabolite', 'Category'
    ]).reset_index(drop=True)

    # Export to CSV
    output_filename = 'claude_pseudobulk_figure_data.csv'
    print(f"\nExporting to {output_filename}...")
    final_df_sorted.to_csv(output_filename, index=False)

    print(f"✓ Successfully exported {len(final_df_sorted):,} rows to {output_filename}")

    # Display summary
    print(f"\nDataset Overview:")
    print(f"  Total data points: {len(final_df_sorted):,}")
    print(f"  Unique mice: {final_df_sorted['Mouse'].nunique()}")
    print(f"  Unique sections: {final_df_sorted['Section'].nunique()}")
    print(f"  Unique metabolites: {final_df_sorted['Metabolite'].nunique()}")

    print(f"\nColumns in export:")
    for i, col in enumerate(final_df_sorted.columns, 1):
        print(f"  {i:2d}. {col}")

    # Run statistical tests
    stats_results = run_paired_t_tests(final_df_sorted)

    # Export statistics results to separate CSV
    stats_filename = 'claude_pseudobulk_statistics.csv'
    stats_results.to_csv(stats_filename, index=False)
    print(f"✓ Statistical results exported to {stats_filename}")

    return final_df_sorted, stats_results

# Run the export if this script is executed directly
if __name__ == "__main__":
    # This would need to be run from within the notebook environment
    # where all the variables are defined
    print("This script should be run from within the notebook environment")
    print("Copy and paste the export_all_pseudobulk_data() function into your notebook")