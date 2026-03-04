#!/bin/bash
#SBATCH --job-name=weight_diff
#SBATCH --output=logs/weight_diff_%j.out
#SBATCH --error=logs/weight_diff_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=cpu

# Exit on error
set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Starting time: $(date)"
echo ""

# Set environment variables
export PYTHONUNBUFFERED=1

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv313

# Configuration
GS_PATH="gs://cmu-gpucloud-catheri4/outputs/muon"
CPT_DATASET="tulu"  # Change this to: tulu, alpaca, gsm8k, siqa, etc.
OUTPUT_CSV="results/weight_diff_muon_adamw_${CPT_DATASET}_$(date +%Y%m%d).csv"

# Base models to compare (full GCS paths or model names)
# Example 1: Using full GCS paths
# BASE_MODELS=(
#     "gs://cmu-gpucloud-catheri4/outputs/tk4B/PretrainedModel/muon_60m_seed_1/final-unsharded"
#     "gs://cmu-gpucloud-catheri4/outputs/tk4B/PretrainedModel/muon_60m_seed_2/final-unsharded"
# )

# Example 2: Using model names (will be prefixed with PretrainedModel)
BASE_MODELS=(
    "
)

# Optional filters
OPTIMIZER=""  # e.g., "muon", "adamw", "sam" - leave empty for all
LEARNING_RATE=""  # e.g., "1.00e-04" - leave empty for all

echo "Configuration:"
echo "  GCS Path: $GS_PATH"
echo "  CPT Dataset: $CPT_DATASET"
echo "  Output CSV: $OUTPUT_CSV"
echo "  Base Models: ${BASE_MODELS[@]}"
echo "  Optimizer filter: ${OPTIMIZER:-none}"
echo "  Learning rate filter: ${LEARNING_RATE:-none}"
echo ""

# Create output directory
mkdir -p $(dirname $OUTPUT_CSV)
mkdir -p logs

# Build command
CMD="python new_utils/compute_weight_differences.py \
    --cpt-dataset $CPT_DATASET \
    --base-models ${BASE_MODELS[@]} \
    --gs-path $GS_PATH \
    --output-csv $OUTPUT_CSV"

# Add optional filters
if [ -n "$OPTIMIZER" ]; then
    CMD="$CMD --optimizer $OPTIMIZER"
fi

if [ -n "$LEARNING_RATE" ]; then
    CMD="$CMD --learning-rate $LEARNING_RATE"
fi

echo "Running command:"
echo "$CMD"
echo ""

# Run the script
$CMD

echo ""
echo "Job finished at: $(date)"
echo "Results saved to: $OUTPUT_CSV"

