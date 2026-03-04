"""
Plot interpolation results between pretrained and CPT models.

For each CPT learning rate, creates a Pareto curve showing the tradeoff between
pretrain and CPT performance across different theta values.
"""

import matplotlib.pyplot as plt
import os
import json
import numpy as np
import argparse
from collections import defaultdict

from utils.config_globals import SIZE, CPT_DATASET, RESULTS_DIR
from utils.plotting_globals import FONTSIZE, FIG_WIDTH, COLOR_MAP, CPT_DATASET_MAP


def get_interpolation_results(results):
    """Extract interpolation results from preprocessed results."""
    interpolation_results = []
    
    for result in results:
        # Check if this is an interpolation result (has theta in the name)
        if result.get('run_type') == 'interpolation':
            interpolation_results.append(result)
    
    return interpolation_results


def plot_interpolation_pareto(results, size, cpt_dataset, output_dir):
    """
    Plot Pareto curves for each CPT learning rate.
    Each curve shows pretrain vs CPT loss across different theta values.
    """
    # Filter interpolation results for this size and dataset
    interpolation_results = [r for r in results 
                            if r.get('run_type') == 'interpolation' 
                            and r.get('size') == size 
                            and r.get('cpt_dataset') == cpt_dataset]
    
    if not interpolation_results:
        print(f"No interpolation results found for OLMo {size}M on {cpt_dataset}")
        return
    
    # Group by (token, cpt_lr)
    token_lr_groups = defaultdict(lambda: defaultdict(list))
    for r in interpolation_results:
        token = r.get('token')
        cpt_lr = r.get('cpt_lr')
        if token and cpt_lr:
            token_lr_groups[token][cpt_lr].append(r)
    
    if not token_lr_groups:
        print(f"No valid interpolation data for OLMo {size}M on {cpt_dataset}")
        return
    
    # Get all unique tokens and create subplots
    tokens_list = sorted(token_lr_groups.keys())
    n_tokens = len(tokens_list)
    
    fig, axs = plt.subplots(1, n_tokens, figsize=(n_tokens * FIG_WIDTH, 4), 
                           sharey=True, sharex=True)
    
    # Ensure axs is iterable
    if n_tokens == 1:
        axs = [axs]
    
    # Get unique CPT LRs for color mapping
    all_lrs = sorted(set(cpt_lr for lr_dict in token_lr_groups.values() 
                        for cpt_lr in lr_dict.keys()))
    colors = plt.cm.viridis(np.linspace(0, 1, len(all_lrs)))
    lr_color_map = {lr: colors[i] for i, lr in enumerate(all_lrs)}
    
    # Plot each token's data
    for col, token in enumerate(tokens_list):
        ax = axs[col]
        lr_dict = token_lr_groups[token]
        
        # Plot each CPT LR as a separate curve
        for cpt_lr, points in sorted(lr_dict.items()):
            # Sort by theta
            points = sorted(points, key=lambda x: x.get('theta', 0))
            
            thetas = [p.get('theta', 0) for p in points]
            pretrain_losses = [p.get('dclm_val') for p in points]
            cpt_losses = [p.get(f'{cpt_dataset}_val') for p in points]
            
            # Skip if missing data
            if None in pretrain_losses or None in cpt_losses:
                continue
            
            # Plot the curve
            label = f"LR={cpt_lr:.1e}"
            ax.plot(pretrain_losses, cpt_losses, 'o-', 
                   color=lr_color_map[cpt_lr], label=label, 
                   linewidth=2, markersize=6, alpha=0.7)
            
            # Annotate theta=0 and theta=1
            for i, (pretrain, cpt, theta) in enumerate(zip(pretrain_losses, cpt_losses, thetas)):
                if theta == 0.0 or theta == 1.0:
                    ax.annotate(f'θ={theta:.1f}', (pretrain, cpt), 
                              textcoords="offset points", xytext=(5,5), 
                              ha='left', fontsize=FONTSIZE["TICKS"]-2, alpha=0.7)
        
        # Labels and formatting
        ax.set_xlabel("Pretrain Loss", fontsize=FONTSIZE["AXIS"])
        if col == 0:
            ax.set_ylabel(f"{CPT_DATASET_MAP.get(cpt_dataset, cpt_dataset.capitalize())} Loss", 
                         fontsize=FONTSIZE["AXIS"])
        ax.set_title(f"Tokens / Param = {int(token * 1000 / size)}", fontsize=FONTSIZE["TITLE"])
        ax.legend(fontsize=FONTSIZE["LEGEND"], loc='best')
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both', which='major', labelsize=FONTSIZE["TICKS"])
        ax.tick_params(axis='both', which='minor', labelsize=FONTSIZE["TICKS"])
    
    fig.suptitle(f"Interpolation: {CPT_DATASET_MAP.get(cpt_dataset, cpt_dataset.capitalize())}", 
                fontsize=FONTSIZE["SUP_TITLE"])
    plt.tight_layout()
    
    # Save figure
    os.makedirs(os.path.join(output_dir, f"{size}m"), exist_ok=True)
    output_path = os.path.join(output_dir, f"{size}m", f"interpolation_{cpt_dataset}.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    print(f"Saved: {output_path}")
    plt.close()


def plot_all_interpolations(results):
    """Plot interpolation Pareto curves for all sizes and datasets."""
    print("Filtering interpolation results...")
    interpolation_results = get_interpolation_results(results)
    print(f"Found {len(interpolation_results)} interpolation evaluation results")
    
    if not interpolation_results:
        print("No interpolation results found!")
        return
    
    # Print summary
    sizes = sorted(set(r['size'] for r in interpolation_results if 'size' in r))
    datasets = sorted(set(r['cpt_dataset'] for r in interpolation_results if 'cpt_dataset' in r))
    print(f"Sizes: {sizes}")
    print(f"CPT Datasets: {datasets}")
    
    # Output directory
    output_dir = os.path.join(RESULTS_DIR, "plots", "interpolation")
    
    # Plot for each combination
    for size in sizes:
        for cpt_dataset in datasets:
            print(f"\nPlotting OLMo {size}M on {cpt_dataset}...")
            plot_interpolation_pareto(results, size, cpt_dataset, output_dir)


def main():
    # Load preprocessed results
    results_file = os.path.join(RESULTS_DIR, "final_results.json")
    
    if not os.path.exists(results_file):
        print(f"Error: {results_file} not found!")
        print("Please run preprocess_results.py first to generate final_results.json")
        return
    
    with open(results_file, "r") as f:
        results = json.load(f)
    
    plot_all_interpolations(results)


if __name__ == '__main__':
    main()

