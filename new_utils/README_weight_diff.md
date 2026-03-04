# Weight Difference Computation

Scripts to compute **per-layer normalized L2 weight differences** between CPT and base models.

## Primary Metric: Weighted Mean Normalized L2 (Per-Layer Normalization)

**Method:**
1. For each layer `l`: `D_l = ||θ_cpt^(l) - θ_base^(l)||_2 / ||θ_base^(l)||_2`
2. Aggregate with weighted mean: `Σ(n_l * D_l) / Σ n_l` (weighted by parameter count)

This gives **one scalar per model** that represents the average fractional change per layer.

**Why this works:**
- ✓ **Respects model structure** - treats each layer independently
- ✓ **Prevents domination** - embeddings/LayerNorm don't overwhelm other layers
- ✓ **Stable across seeds** - more reliable metric
- ✓ **Interpretable** - "fractional change per layer"
- ✓ **Trusted internally** - this is what researchers actually use

**Also provides:**
- `mean_normalized_l2` - unweighted mean across layers
- Layer count and total parameter count for reference

## Files

- `compute_weight_differences.py` - Main Python script
- `run_weight_diff.sh` - SLURM script to run for a single dataset
- `submit_all_weight_diffs.sh` - Batch submission script for multiple datasets

## Usage

### Option 1: Run for a single dataset

Edit `run_weight_diff.sh` to configure:
- `GS_PATH` - GCS path to your models
- `CPT_DATASET` - Dataset name (tulu, alpaca, gsm8k, siqa, etc.)
- `BASE_MODELS` - Array of base model names or full GCS paths
- `OPTIMIZER` - Optional filter (muon, adamw, sam, etc.)
- `LEARNING_RATE` - Optional filter (e.g., 1.00e-04)

Then submit:
```bash
sbatch new_utils/run_weight_diff.sh
```

### Option 2: Run for multiple datasets

Edit `submit_all_weight_diffs.sh` to configure the datasets and models, then:
```bash
bash new_utils/submit_all_weight_diffs.sh
```

This will submit separate SLURM jobs for each dataset.

### Option 3: Run directly (no SLURM)

```bash
python new_utils/compute_weight_differences.py \
    --cpt-dataset tulu \
    --base-models muon_60m_seed_1 muon_60m_seed_2 \
    --gs-path gs://cmu-gpucloud-catheri4/outputs/muon \
    --output-csv results/weight_diff_tulu.csv
```

## Output

The script generates **one CSV file** with summary metrics:

### Main CSV (`*_weight_diff_*.csv`) - ONE ROW PER MODEL
Contains **one row per CPT model** with aggregated metrics:

**Metadata:**
- `cpt_dataset` - CPT dataset name
- `base_model_name` - Base model name
- `base_token_budget` - Token budget in billions (e.g., "4", "16")
- `run_name` - Full CPT run name
- `train_tokens` - CPT training tokens
- `optimizer` - Optimizer used
- `learning_rate` - CPT learning rate
- `weight_decay` - Weight decay value
- `batch_size` - Batch size

**Metrics:**
- **`weighted_mean_normalized_l2`** - **PRIMARY METRIC**: Parameter-count weighted mean ← **USE THIS**
- `mean_normalized_l2` - Unweighted mean across layers
- `num_layers` - Number of layers/parameters
- `total_params` - Total parameter count
- `cpt_path` - Full GCS path to CPT model

**This CSV gives you one number per model** - use `weighted_mean_normalized_l2` to compare models.

## How it works

1. **Parses paths** to extract token budgets from both base and CPT models
2. **Matches models** by token budget - only computes differences between models with the same token budget
3. **Downloads checkpoints** from GCS temporarily
4. **Computes per-layer normalized L2 distances**:
   - For each layer: `D_l = ||θ_cpt^(l) - θ_base^(l)||_2 / ||θ_base^(l)||_2`
   - Aggregates with weighted mean by parameter count: `Σ(n_l * D_l) / Σ n_l`
   - Also computes unweighted mean for comparison
5. **Writes results** to one CSV with one row per model

## Token Budget Matching

The script automatically extracts token budgets from paths like:
- `gs://path/tk4B/PretrainedModel/model_name` → "4"
- `gs://path/tk16B/CPTModel/dataset/run_name` → "16"
- Model paths containing `4B`, `16B`, `4000M` patterns

CPT models are only compared with base models that have the same token budget.

## Monitoring

Check job status:
```bash
squeue -u $USER
```

View logs:
```bash
tail -f logs/weight_diff_*.out
```

## Why Per-Layer Normalization with Weighted Mean?

This metric provides the best single-number summary:

**Primary Metric: `weighted_mean_normalized_l2`**
- **One scalar per model** - easy to compare across runs
- **Respects model structure** - normalizes each layer independently
- **Prevents domination** - embeddings/LayerNorm don't overwhelm the metric
- **Stable across seeds** - more reliable than global normalization
- **Interpretable** - "average fractional change per layer"
- **Comparable** - can directly compare across:
  - Different optimizers (muon vs adamw)
  - Different learning rates
  - Different datasets
  - Different model sizes

**Use this metric** as your default comparison metric. The weighted mean by parameter count is better than the unweighted mean because it properly accounts for layer sizes.

## Notes

- Requires ~64GB memory and 8 CPUs
- Can take several hours depending on number of models
- Creates temporary downloads that are cleaned up automatically
- Outputs one CSV with one row per model
- Use `weighted_mean_normalized_l2` as your primary comparison metric

