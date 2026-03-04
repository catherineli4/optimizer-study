"""Muon vs AdamW pretraining comparison on the 0.06B model."""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from experiments import ArtifactSet

from launch_jolmo.data import Chunk
from launch_jolmo.training import JolmoModel


# ---------------------------------------------------------------------------
# GCS paths
# ---------------------------------------------------------------------------

DIVERSITY_V2_GS = "gs://cmu-gpucloud-jspringe/outputs/diversity.pretraining.v2"
DCLM_NPY_GS = "gs://cmu-gpucloud-jspringe/shared/datasets/OLMo/dclm/train/preprocessed_dclm_text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_allenai_dolma2-tokenizer_part-000"


# ---------------------------------------------------------------------------
# Model & schedule
# ---------------------------------------------------------------------------

TOKENIZER = "allenai/OLMo-2-0425-1B-Instruct"
MODEL_TYPE = "0.06B"
SCHEDULER = "cosine"
NUM_PROCESSES = 1
CHINCHILLA = 1

N_TOKENS = 1_200_619_520 * CHINCHILLA
GLOBAL_BATCH_SIZE = 1_048_576
RANK_MICROBATCH_SIZE = GLOBAL_BATCH_SIZE // NUM_PROCESSES // 8
# Eval logits are (batch, seq_len, vocab_size) — keep small to avoid OOM.
# 4 seqs * 4096 tokens * 100352 vocab * 2 bytes ≈ 3.2 GiB, safely within the ~22 GiB free.
EVAL_RANK_MICROBATCH_SIZE = GLOBAL_BATCH_SIZE // NUM_PROCESSES // 64
TOTAL_STEPS = N_TOKENS // GLOBAL_BATCH_SIZE
WARMUP_STEPS = TOTAL_STEPS // 10
VALIDATION_EVAL_INTERVAL = 95

ADAMW_LEARNING_RATES = [1e-2, 2e-2]
MUON_LEARNING_RATES = []
# ADAMW_LEARNING_RATES = [2.3e-3, 5.1e-3, 1.2e-2, 2.6e-2]
# MUON_LEARNING_RATES  = [2.3e-3, 5.1e-3, 1.2e-2, 2.6e-2]


# ---------------------------------------------------------------------------
# Training data  (toggle between Option A / B)
# ---------------------------------------------------------------------------

# Option A — Preprocessed DCLM .npy shards (active)
DCLM_NPY_COUNT = 5
all_chunks = tuple(
    Chunk(uri=f"{DCLM_NPY_GS}/{i:05d}.npy")
    for i in range(DCLM_NPY_COUNT)
)

# Option B — Original diversity-v2 .bin shards
# (Comment out Option A and uncomment below to switch back.)
# CHUNK_COUNTS = {"DCLM": 128}
# chunks_by_dataset = {
#     name: tuple(
#         Chunk(uri=f"{DIVERSITY_V2_GS}/PretrainingDataset/Tokenized/Vanilla/{name}/{name}-{i:04d}.bin")
#         for i in range(count)
#     )
#     for name, count in CHUNK_COUNTS.items()
# }
# all_chunks = tuple(c for chunks in chunks_by_dataset.values() for c in chunks)


# ---------------------------------------------------------------------------
# Validation data
# ---------------------------------------------------------------------------

diversity_val_chunks = tuple(
    (n, Chunk(uri=f"{DIVERSITY_V2_GS}/ValidationDataset/Tokenized/{n}.bin"))
    for n in ("C4_val", "Reddit_val", "Wiki_val", "Books_val")
)


# ---------------------------------------------------------------------------
# Shared model parameters
# ---------------------------------------------------------------------------

SHARED_MODEL_PARAMS = {
    "model_type": MODEL_TYPE,
    "tokenizer": TOKENIZER,
    "sequence_length": 4096,
    # Optimizer
    "weight_decay": 0.1,
    "betas": (0.9, 0.98),
    "max_grad_norm": 1.0,
    # Schedule
    "scheduler": SCHEDULER,
    "warmup_steps": WARMUP_STEPS,
    "n_tokens": N_TOKENS,
    "global_batch_size": GLOBAL_BATCH_SIZE,
    "rank_microbatch_size": RANK_MICROBATCH_SIZE,
    "eval_rank_microbatch_size": EVAL_RANK_MICROBATCH_SIZE,
    "validation_eval_interval": VALIDATION_EVAL_INTERVAL,
    # Parallelism & compilation
    "compile_model": True,
    "parallelism": "ddp",
    "num_processes": NUM_PROCESSES,
    "dp_param_dtype": "bfloat16",
    "dp_reduce_dtype": "float32",
    # Data
    "train_chunks": all_chunks,
    "validation_chunks": diversity_val_chunks,
    # Checkpointing & export
    "save_interval": 5000,
    "ephemeral_save_interval": 500,
    "unshard_checkpoint": True,
    "convert_to_hf": False,
    "upload": True,
    # Experiment
    "experiment_name": "60m-muonxadamw",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lr_tag(lr):
    return f"{lr:.1e}".replace("e-0", "e-")


# ---------------------------------------------------------------------------
# AdamW models — learning rate sweep
# ---------------------------------------------------------------------------

adamw_models = ArtifactSet([
    JolmoModel(
        model_name=f"MuonExpt3-{MODEL_TYPE}-chinchilla-{CHINCHILLA}-adamw-lr{_lr_tag(lr)}-{SCHEDULER}",
        **SHARED_MODEL_PARAMS,
        optimizer="adamw",
        learning_rate=lr,
    )
    for lr in ADAMW_LEARNING_RATES
])


# ---------------------------------------------------------------------------
# Muon models — learning rate sweep (AdamW component = Muon component)
# ---------------------------------------------------------------------------

muon_models = ArtifactSet([
    JolmoModel(
        model_name=f"MuonExpt3-{MODEL_TYPE}-chinchilla-{CHINCHILLA}-muon-muonlr{_lr_tag(1.2e-2)}-adamwlr{_lr_tag(lr)}-{SCHEDULER}",
        **SHARED_MODEL_PARAMS,
        optimizer="muon",
        muon_lr=lr,
        learning_rate=lr,
    )
    for lr in MUON_LEARNING_RATES
])


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

pretrain_adamw_models = adamw_models
pretrain_muon_models = muon_models
