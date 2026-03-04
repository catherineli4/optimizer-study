#!/usr/bin/env python3
"""
Plot weighted mean normalized L2 distance vs pretrain loss.
Shows AdamW and Muon optimizers in separate subplots with shared y-axis.
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

#Pretrain losses corresponding to token budgets [4B, 8B, 16B, 32B, 64B]
# MUON_PRETRAIN_LOSS = [3.886793433480618, 3.8561400868700004, 3.8377321593553266, 
#                       3.828509278446287, 3.790681800908897]
# ADAMW_PRETRAIN_LOSS = [4.000377142594772, 3.9031119175576814, 3.8357799059005737, 
#                        3.78500879656051, 3.7489913079760804]

# ADAMW_PRETRAIN_LOSS = [3.6771898276170534, 3.592522527019827, 3.5363631794307273, 3.4936686277148055, 3.4688549796716486, 3.4469374189168493]


# MUON_PRETRAIN_LOSS = [3.6143675802846897, 3.5439227805060693, 3.5145233782971594, 3.497074566100397, 3.4904130816307597, 3.4748496719452944]

# TOKEN_BUDGETS = [1, 2, 4, 8, 16]  # Token budgets in billions

# # Pretrain losses (using first 5 values for muon to match token budgets)
# MUON_PRETRAIN_LOSS = [3.9023157111853646, 3.8344346719814486, 3.7925861878347957, 
#                       3.76866445480595, 3.7529594312256553]  # First 5 values
# # Note: Original muon had 6th value: 3.7814407689510294
# # If you have a 6th token budget (e.g., 128), add it to token_budgets and use all 6 muon values

# ADAMW_PRETRAIN_LOSS = [3.954,3.888 , 3.840, 
#                        3.80247, 3.779]

#TOKEN_BUDGETS = [4, 8, 16, 32, 64, 128]


MUON_PRETRAIN_LOSS = [3.577510022075361, 3.484690251639783, 3.400681450039192, 
                      3.329430983608479, 3.2706872913365167]
ADAMW_PRETRAIN_LOSS = [3.6448381544717527, 3.5188259041025405, 3.4351424379539797, 
                       3.3841493971520054,3.3210996010891427]
TOKEN_BUDGETS = [2.6, 5.2, 10.4, 20.8, 41.6]

# Map token budgets to pretrain losses
PRETRAIN_LOSS_MAP = {
    'muon': dict(zip(TOKEN_BUDGETS, MUON_PRETRAIN_LOSS)),
    'adamw': dict(zip(TOKEN_BUDGETS, ADAMW_PRETRAIN_LOSS))
}


def load_data(csv_path, dataset, min_lr=None, max_lr=None):
    """Load and filter CSV data."""
    df = pd.read_csv(csv_path)
    
    # Filter by dataset
    #df = df[df['cpt_dataset'] == dataset].copy()
    
    # Convert learning rate to float for filtering
    df['lr_float'] = df['learning_rate'].astype(float)
    
    # Apply learning rate filters
    if min_lr is not None:
        df = df[df['lr_float'] >= min_lr]
    if max_lr is not None:
        df = df[df['lr_float'] <= max_lr]
    
    return df


def plot_optimizer_data(ax, df, optimizer_name, pretrain_loss_map, color_map):
    """Plot data for one optimizer."""
    # Group by learning rate
    lr_groups = df.groupby('learning_rate')
    
    for lr, group in lr_groups:
        # Prepare data for this learning rate
        x_vals = []
        y_vals = []
        
        for _, row in group.iterrows():
            token_budget = row["token_budget"]
            try:
                token_budget = float(token_budget)
            except (TypeError, ValueError):
                continue
            if token_budget in pretrain_loss_map:
                x_vals.append(pretrain_loss_map[token_budget])
                y_vals.append(row["weighted_mean_normalized_l2"])
        
        if x_vals:
            # Sort by x values for proper line plotting
            sorted_indices = np.argsort(x_vals)
            x_vals = [x_vals[i] for i in sorted_indices]
            y_vals = [y_vals[i] for i in sorted_indices]
            
            # Plot line
            ax.plot(x_vals, y_vals, marker='o', label=f'LR={lr}', linewidth=2, markersize=6)
    
    ax.set_xlabel('Pretrain Loss', fontsize=12)
    ax.set_ylabel('Weighted Normalized L2 Distance', fontsize=12)
    ax.set_title(f'{optimizer_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')


def main():
    parser = argparse.ArgumentParser(description='Plot weight differences vs pretrain loss')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset to plot (e.g., alpaca, tulu, gsm8k)')
    parser.add_argument('--muon-csv', type=str, 
                        default='results/muon_distances_kaiyue_02-11.csv',
                        help='Path to Muon CSV file (use {dataset} as placeholder)')
    parser.add_argument('--adamw-csv', type=str,
                        default='results/adamw_distances_kaiyue_02-11.csv',
                        help='Path to AdamW CSV file (use {dataset} as placeholder)')
    parser.add_argument('--min-lr', type=float, default=None,
                        help='Minimum learning rate to plot')
    parser.add_argument('--max-lr', type=float, default=None,
                        help='Maximum learning rate to plot')
    parser.add_argument('--output', type=str, default=None,
                        help='Output figure path (default: show plot)')
    parser.add_argument('--figsize', type=int, nargs=2, default=[14, 6],
                        help='Figure size in inches (width height)')
    
    args = parser.parse_args()
    
    # Format paths with dataset name
    muon_csv = args.muon_csv.replace('{dataset}', args.dataset)
    adamw_csv = args.adamw_csv.replace('{dataset}', args.dataset)
    
    # Check if files exist
    if not Path(muon_csv).exists():
        print(f"Error: Muon CSV file not found: {muon_csv}")
        return
    if not Path(adamw_csv).exists():
        print(f"Error: AdamW CSV file not found: {adamw_csv}")
        return
    
    # Load data
    print(f"Loading Muon data from {muon_csv}...")
    muon_df = load_data(muon_csv, args.dataset, args.min_lr, args.max_lr)
    print(f"  Found {len(muon_df)} entries")
    
    print(f"Loading AdamW data from {adamw_csv}...")
    adamw_df = load_data(adamw_csv, args.dataset, args.min_lr, args.max_lr)
    print(f"  Found {len(adamw_df)} entries")
    
    if len(muon_df) == 0 and len(adamw_df) == 0:
        print("Error: No data found for the specified dataset and filters")
        return
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=args.figsize, sharey=True, sharex=True)
    
    # Plot AdamW on left
    if len(adamw_df) > 0:
        plot_optimizer_data(ax1, adamw_df, 'AdamW', PRETRAIN_LOSS_MAP['adamw'], 'Blues')
    else:
        ax1.text(0.5, 0.5, 'No AdamW data', ha='center', va='center', transform=ax1.transAxes)
    
    # Plot Muon on right
    if len(muon_df) > 0:
        plot_optimizer_data(ax2, muon_df, 'Muon', PRETRAIN_LOSS_MAP['muon'], 'Oranges')
    else:
        ax2.text(0.5, 0.5, 'No Muon data', ha='center', va='center', transform=ax2.transAxes)
    
    # Set x-axis limits/ticks based on pretrain losses across both optimizers
    all_pretrain_losses = sorted(set(MUON_PRETRAIN_LOSS + ADAMW_PRETRAIN_LOSS))
    if all_pretrain_losses:
        xmin = min(all_pretrain_losses)
        xmax = max(all_pretrain_losses)
        margin = (xmax - xmin) * 0.05 if xmax > xmin else 0.05
        ax1.set_xlim(xmin - margin, xmax + margin)
        ax2.set_xlim(xmin - margin, xmax + margin)
        # Reduce tick density to avoid overlapping labels.
        step = max(1, int(np.ceil(len(all_pretrain_losses) / 6)))
        tick_vals = all_pretrain_losses[::step]
        if tick_vals[-1] != all_pretrain_losses[-1]:
            tick_vals.append(all_pretrain_losses[-1])
        tick_labels = [f"{x:.3f}" for x in tick_vals]
        ax1.set_xticks(tick_vals)
        ax2.set_xticks(tick_vals)
        ax1.set_xticklabels(tick_labels, rotation=30, ha="right")
        ax2.set_xticklabels(tick_labels, rotation=30, ha="right")
        ax1.tick_params(axis="x", labelsize=9)
        ax2.tick_params(axis="x", labelsize=9)
    
    # Add overall title
    title = f'Distance Moved During CPT: Muon vs AdamW Pretrain - {args.dataset.upper()}'
    if args.min_lr or args.max_lr:
        lr_range = []
        if args.min_lr:
            lr_range.append(f'{args.min_lr:.0e}')
        if args.max_lr:
            lr_range.append(f'{args.max_lr:.0e}')
        if args.min_lr and args.max_lr:
            title += f' (LR: {lr_range[0]} - {lr_range[1]})'
        elif args.min_lr:
            title += f' (LR ≥ {lr_range[0]})'
        else:
            title += f' (LR ≤ {lr_range[0]})'
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    # Save or show
    if args.output:
        # Create output directory if it doesn't exist
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        plt.savefig(args.output, dpi=300, bbox_inches='tight')
        print(f"Saved figure to {args.output}")
    else:
        plt.show()


if __name__ == '__main__':
    main()
