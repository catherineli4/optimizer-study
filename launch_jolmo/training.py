import os
from dataclasses import dataclass
from typing import Optional, Dict, Any, Literal, Tuple, List

from experiments import Project, Artifact, Task
from olmo_core.data import TokenizerConfig

from launch_jolmo.data import Chunk
from launch_jolmo.utils import (
    check_exists_remote,
    local_path,
    local_cache_path,
    remote_path,
)


# ---------------------------------------------------------------------------
# Model architecture registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ModelConfig:
    d_model: int
    n_layers: int
    n_heads: int
    hidden_size: int


MODEL_ARCHS: Dict[str, _ModelConfig] = {
    # Approximate parameter scales for small-model sweeps.
    "0.03B":  _ModelConfig(d_model=128 * 1, n_layers=3 * 1, n_heads=2 * 1, hidden_size=512 * 1),
    "0.06B": _ModelConfig(d_model=128 * 2, n_layers=3 * 2, n_heads=2 * 2, hidden_size=512 * 2),
    "0.1B": _ModelConfig(d_model=128 * 3, n_layers=3 * 3, n_heads=2 * 3, hidden_size=512 * 3),
    "0.3B": _ModelConfig(d_model=128 * 6, n_layers=3 * 6, n_heads=2 * 6, hidden_size=512 * 6),
    "0.6B": _ModelConfig(d_model=128 * 8, n_layers=3 * 8, n_heads=2 * 8, hidden_size=512 * 8),
    "1B":   _ModelConfig(d_model=128 * 10, n_layers=3 * 10, n_heads=2 * 10, hidden_size=512 * 10),
    "2.5B": _ModelConfig(d_model=128 * 14, n_layers=3 * 14, n_heads=2 * 14, hidden_size=512 * 14),
}


# ---------------------------------------------------------------------------
# Module-level helpers for YAML config generation
# ---------------------------------------------------------------------------

def _tokenizer_config(tokenizer_id: str) -> TokenizerConfig:
    """Resolve a tokenizer identifier into a fully populated TokenizerConfig."""
    try:
        cfg = TokenizerConfig(identifier=tokenizer_id)
    except TypeError:
        cfg = TokenizerConfig.from_hf(tokenizer_id)
    else:
        if cfg.vocab_size is None or cfg.eos_token_id is None or cfg.pad_token_id is None:
            cfg = TokenizerConfig.from_hf(tokenizer_id)
    return cfg


def _build_tokenizer_yaml(tokenizer_id: str) -> Dict[str, Any]:
    cfg = _tokenizer_config(tokenizer_id)
    d: Dict[str, Any] = {
        "_CLASS_": "olmo_core.data.TokenizerConfig",
        "identifier": tokenizer_id,
        "vocab_size": cfg.vocab_size,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
    }
    if cfg.bos_token_id is not None:
        d["bos_token_id"] = cfg.bos_token_id
    return d


def _build_model_spec(model_type: str, vocab_size: int) -> Dict[str, Any]:
    arch = MODEL_ARCHS[model_type]
    return {
        "_CLASS_": "olmo_core.nn.transformer.config.TransformerConfig",
        "d_model": arch.d_model,
        "vocab_size": vocab_size,
        "n_layers": arch.n_layers,
        "block": {
            "_CLASS_": "olmo_core.nn.transformer.config.TransformerBlockConfig",
            "name": "reordered_norm",
            "attention": {
                "_CLASS_": "olmo_core.nn.attention.AttentionConfig",
                "n_heads": arch.n_heads,
                "n_kv_heads": None,
                "bias": False,
                "qk_norm": {
                    "_CLASS_": "olmo_core.nn.layer_norm.LayerNormConfig",
                    "name": "rms",
                    "eps": 1.0e-06,
                    "bias": False,
                },
                "rope": {
                    "_CLASS_": "olmo_core.nn.rope.RoPEConfig",
                    "name": "default",
                    "theta": 500_000,
                },
                "backend": "flash_2",
                "dtype": "float32",
            },
            "feed_forward": {
                "_CLASS_": "olmo_core.nn.feed_forward.FeedForwardConfig",
                "hidden_size": arch.hidden_size,
                "bias": False,
                "dtype": "float32",
            },
            "layer_norm": {
                "_CLASS_": "olmo_core.nn.layer_norm.LayerNormConfig",
                "name": "rms",
                "eps": 1.0e-06,
                "bias": False,
            },
        },
        "lm_head": {
            "_CLASS_": "olmo_core.nn.lm_head.LMHeadConfig",
            "name": "default",
            "layer_norm": {
                "_CLASS_": "olmo_core.nn.layer_norm.LayerNormConfig",
                "name": "rms",
                "eps": 1.0e-06,
                "bias": False,
            },
            "bias": False,
            "dtype": "float32",
        },
        "dtype": "float32",
    }


def _optimizer_class_name(optimizer: str) -> str:
    name = optimizer.lower()
    if name == "adamw":
        return "olmo_core.optim.AdamWConfig"
    if name == "adam":
        return "olmo_core.optim.AdamConfig"
    if name == "muon":
        return "olmo_core.optim.MuonConfig"
    raise ValueError(f"Unsupported optimizer '{optimizer}'. Supported: ['adamw', 'adam', 'muon']")


def _build_optimizer_spec(
    optimizer: str,
    lr: float,
    betas: Tuple[float, float],
    weight_decay: float,
    *,
    muon_lr: float = 0.02,
    muon_weight_decay: float = 0.0,
) -> Dict[str, Any]:
    cls = _optimizer_class_name(optimizer)

    embedding_override = {
        "_CLASS_": "olmo_core.optim.OptimGroupOverride",
        "params": ["embeddings.weight"],
        "opts": {"weight_decay": 0.0},
    }

    if cls == "olmo_core.optim.MuonConfig":
        return {
            "_CLASS_": cls,
            "lr": muon_lr,
            "weight_decay": muon_weight_decay,
            "adamw_lr": lr,
            "adamw_betas": list(betas),
            "adamw_weight_decay": weight_decay,
            "group_overrides": [embedding_override],
        }

    spec: Dict[str, Any] = {
        "_CLASS_": cls,
        "lr": lr,
        "betas": list(betas),
        "weight_decay": weight_decay,
        "group_overrides": [embedding_override],
    }
    if cls in {"olmo_core.optim.AdamWConfig", "olmo_core.optim.AdamConfig"}:
        spec["fused"] = True
    return spec


def _build_scheduler_spec(scheduler: str, warmup_steps: int) -> Dict[str, Any]:
    name = scheduler.lower()
    if name == "cosine":
        return {"_CLASS_": "olmo_core.optim.CosWithWarmup", "warmup_steps": warmup_steps}
    if name == "constant":
        return {"_CLASS_": "olmo_core.optim.ConstantScheduler"}
    if name in {"inv_sqrt", "inverse_sqrt", "invsqrt"}:
        return {
            "_CLASS_": "olmo_core.optim.InvSqrtWithWarmup",
            "warmup": warmup_steps,
            "alpha_f": 0.1,
        }
    if name == "wsd":
        return {
            "_CLASS_": "olmo_core.optim.WSD",
            "warmup": warmup_steps,
            "decay_min_lr": 0.0,
        }
    raise ValueError(
        "Unsupported scheduler "
        f"'{scheduler}'. Supported: ['cosine', 'constant', 'inv_sqrt', 'wsd']"
    )


def _gs_parent(uri: str) -> str:
    """Return the parent directory of a URI (everything before the last '/')."""
    return uri.rsplit("/", 1)[0]


def _resolve_chunk_path(chunk: Chunk, dataset_cache_dir: str) -> str:
    """Return the local path where a Chunk's data will be cached."""
    if chunk.is_global:
        # Preserve directory structure: parent dir name becomes a subdirectory
        parent_name = _gs_parent(chunk.uri).rsplit("/", 1)[-1]
        return os.path.join(dataset_cache_dir, parent_name, os.path.basename(chunk.uri))
    return os.path.join(dataset_cache_dir, chunk.uri)


def _download_chunk_dirs(
    builder: Task,
    chunks: List[Chunk],
    dataset_cache_dir: str,
) -> None:
    """Download unique GCS parent directories for all chunks, and symlink local paths."""
    gs_dirs: Dict[str, str] = {}  # gs_dir -> local_dir
    for chunk in chunks:
        if chunk.uri.startswith("gs://"):
            gs_dir = _gs_parent(chunk.uri)
        elif chunk.uri.startswith("/"):
            continue  # local paths handled below
        else:
            gs_dir = _gs_parent(remote_path(chunk.uri))
        if gs_dir not in gs_dirs:
            dir_name = gs_dir.rsplit("/", 1)[-1]
            gs_dirs[gs_dir] = os.path.join(dataset_cache_dir, dir_name)

    for gs_dir, local_dir in gs_dirs.items():
        builder.download_from_gs(gs_dir, local_dir, directory=True)

    # Handle local absolute paths via symlink
    for chunk in chunks:
        if chunk.uri.startswith("/"):
            local = _resolve_chunk_path(chunk, dataset_cache_dir)
            builder.run_command(f'[ -e "{local}" ] || ln -s "{chunk.uri}" "{local}"')


# ---------------------------------------------------------------------------
# JolmoModel — unified pre-training / finetuning artifact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JolmoModel(Artifact):
    """A model trained (or continued-trained) with JOLMo.

    If ``base_model`` is None, this is a from-scratch pre-training run.
    If ``base_model`` is set, model weights are loaded from that model's
    checkpoint before training begins (continued training / finetuning).
    """

    # --- Identity ---
    model_name: str = ""
    model_type: str = ""

    # --- Base model (None = train from scratch) ---
    base_model: Optional["JolmoModel"] = None
    base_model_checkpoint: str = "final"
    reload_optimizer: bool = False
    reload_trainer_state: bool = False

    # --- Data ---
    train_chunks: Tuple[Chunk, ...] = ()
    validation_chunks: Tuple[Tuple[str, Chunk], ...] = ()
    validation_eval_interval: int = 1000

    # --- Tokenizer ---
    tokenizer: str = "allenai/OLMo-2-0425-1B-Instruct"

    # --- Training hyperparameters ---
    sequence_length: int = 2048
    global_batch_size: int = 524_288
    rank_microbatch_size: int = 524_288 // 8
    eval_rank_microbatch_size: Optional[int] = None

    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 2000
    optimizer: Literal["adamw", "adam", "muon"] = "adamw"
    muon_lr: float = 0.02
    muon_weight_decay: float = 0.0
    scheduler: Literal["cosine", "constant", "inv_sqrt", "wsd"] = "cosine"
    compile_model: bool = True
    max_grad_norm: float = 1.0
    parallelism: Literal["ddp", "fsdp"] = "fsdp"

    n_tokens: Optional[int] = None

    # --- Infrastructure ---
    num_processes: int = 8
    dp_param_dtype: str = "bfloat16"
    dp_reduce_dtype: str = "float32"

    save_overwrite: bool = True
    metrics_collect_interval: int = 10
    cancel_check_interval: int = 5
    save_interval: Optional[int] = 10_000
    ephemeral_save_interval: Optional[int] = 1_000

    experiment_name: Optional[str] = None
    init_seed: int = 12536

    # --- Post-processing flags ---
    unshard_checkpoint: bool = True
    convert_to_hf: bool = True
    upload: bool = True

    # Artifacts that must complete before training (for dependency tracking)
    data_dependencies: Tuple = ()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self):
        if self.model_type not in MODEL_ARCHS:
            raise ValueError(
                f"Unsupported model_type '{self.model_type}'. "
                f"Supported: {sorted(MODEL_ARCHS)}"
            )
        if not self.train_chunks:
            raise ValueError("train_chunks must be a non-empty tuple of Chunk")
        if self.reload_optimizer and self.base_model is None:
            raise ValueError("reload_optimizer requires base_model to be set")
        if self.reload_trainer_state and self.base_model is None:
            raise ValueError("reload_trainer_state requires base_model to be set")

    # ------------------------------------------------------------------
    # Naming & paths
    # ------------------------------------------------------------------

    @property
    def run_name(self) -> str:
        return self.model_name

    @property
    def relpath(self) -> str:
        return f"JolmoModel/{self.run_name}"

    @property
    def olmo_model_relpath(self) -> str:
        return os.path.join(self.relpath, "final-unsharded")

    @property
    def hf_model_relpath(self) -> str:
        return os.path.join(self.relpath, "final-hf")

    @property
    def exists(self) -> bool:
        return check_exists_remote(remote_path(self.hf_model_relpath, "config.json"))

    # ------------------------------------------------------------------
    # Slurm requirements
    # ------------------------------------------------------------------

    def get_requirements(self):
        return {
            "gres": f"gpu:{self.num_processes}",
            "gpus": self.num_processes,
            "cpus": self.num_processes + 2,
            "mem": "256G",
        }

    # ------------------------------------------------------------------
    # YAML config generation
    # ------------------------------------------------------------------

    def _vocab_size(self) -> int:
        return _tokenizer_config(self.tokenizer).padded_vocab_size()

    def _build_yaml_config(
        self,
        save_folder: str,
        train_paths: List[str],
        val_datasets: Dict[str, List[str]],
        work_dir: str,
    ) -> Dict[str, Any]:
        vocab_size = self._vocab_size()

        cfg: Dict[str, Any] = {
            "model": _build_model_spec(self.model_type, vocab_size),
            "dataset": {
                "_CLASS_": "olmo_core.data.NumpyFSLDatasetConfig",
                "tokenizer": _build_tokenizer_yaml(self.tokenizer),
                "paths": train_paths,
                "sequence_length": self.sequence_length,
                "work_dir": work_dir,
            },
            "data_loader": {
                "_CLASS_": "olmo_core.data.NumpyDataLoaderConfig",
                "global_batch_size": self.global_batch_size,
                "seed": 0,
                "num_workers": 4,
            },
            "train_module_type": "normal",
            "train_module": {
                "_CLASS_": "olmo_core.train.train_module.transformer.config.TransformerTrainModuleConfig",
                "rank_microbatch_size": self.rank_microbatch_size,
                **({"eval_rank_microbatch_size": self.eval_rank_microbatch_size} if self.eval_rank_microbatch_size is not None else {}),
                "max_sequence_length": self.sequence_length,
                "optim": _build_optimizer_spec(
                    self.optimizer, self.learning_rate, self.betas, self.weight_decay,
                    muon_lr=self.muon_lr, muon_weight_decay=self.muon_weight_decay,
                ),
                "scheduler": _build_scheduler_spec(self.scheduler, self.warmup_steps),
                "compile_model": self.compile_model,
                "dp_config": {
                    "_CLASS_": "olmo_core.train.train_module.transformer.config.TransformerDataParallelConfig",
                    "name": self.parallelism,
                    "param_dtype": self.dp_param_dtype,
                    "reduce_dtype": self.dp_reduce_dtype,
                },
                "autocast_precision": self.dp_param_dtype,
                "max_grad_norm": self.max_grad_norm,
            },
            "trainer": {
                "_CLASS_": "olmo_core.train.config.TrainerConfig",
                "save_folder": save_folder,
                "save_overwrite": self.save_overwrite,
                "metrics_collect_interval": self.metrics_collect_interval,
                "cancel_check_interval": self.cancel_check_interval,
                "callbacks": {
                    "config_saver": {
                        "_CLASS_": "olmo_core.train.callbacks.config_saver.ConfigSaverCallback",
                    },
                },
            },
            "init_seed": self.init_seed,
        }

        # Checkpointer (omit entirely when save_interval is None → no checkpoints)
        if self.save_interval is not None:
            checkpointer = {
                "_CLASS_": "olmo_core.train.callbacks.checkpointer.CheckpointerCallback",
                "save_interval": self.save_interval,
                "save_async": True,
            }
            if self.ephemeral_save_interval is not None:
                checkpointer["ephemeral_save_interval"] = self.ephemeral_save_interval
            cfg["trainer"]["callbacks"]["checkpointer"] = checkpointer

        # W&B
        wandb_project = Project.config.name
        if self.experiment_name:
            wandb_project = f"{wandb_project}.{self.experiment_name}"
        cfg["wandb"] = {
            "enabled": True,
            "project": wandb_project,
            "entity": "catheri4-carnegie-mellon-university",
            "name": self.run_name,
            "resume": "allow",
            "id": f"{self.run_name}-1",
            "config": {
                "model_type": self.model_type,
                "optimizer": self.optimizer,
                "scheduler": self.scheduler,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "betas": list(self.betas),
                "warmup_steps": self.warmup_steps,
                "max_grad_norm": self.max_grad_norm,
                "sequence_length": self.sequence_length,
                "global_batch_size": self.global_batch_size,
                "n_tokens": self.n_tokens,
                "parallelism": self.parallelism,
                "dp_param_dtype": self.dp_param_dtype,
                "dp_reduce_dtype": self.dp_reduce_dtype,
                "compile_model": self.compile_model,
                "num_processes": self.num_processes,
                "tokenizer": self.tokenizer,
                "init_seed": self.init_seed,
                "muon_lr": self.muon_lr,
                "muon_weight_decay": self.muon_weight_decay,
                "base_model": self.base_model.model_name if self.base_model else None,
            },
        }

        # Token budget
        if self.n_tokens is not None:
            cfg["n_tokens"] = self.n_tokens

        # Validation datasets
        if val_datasets:
            cfg["validation_datasets"] = val_datasets
            cfg["validation_eval_interval"] = self.validation_eval_interval

        # Base model loading
        if self.base_model is not None:
            cfg["load_path"] = os.path.join(
                remote_path(self.base_model.relpath),
                self.base_model_checkpoint,
            )
            if self.reload_optimizer:
                cfg["load_optim_state"] = True
            if self.reload_trainer_state:
                cfg["load_trainer_state"] = True
                cfg["load_data_loader_state"] = False
        else:
            cfg["load_path"] = None

        return cfg

    # ------------------------------------------------------------------
    # construct()
    # ------------------------------------------------------------------

    def construct(self, builder: Task):
        builder.set_env("WANDB_API_KEY", Project.config.wandb_api_key)
        # Prevent OOM from memory fragmentation during torch.compile() dry-run.
        # Reserved-but-unallocated memory can exceed free memory; expandable
        # segments let the allocator grow into new non-contiguous regions instead.
        builder.set_env("PYTORCH_ALLOC_CONF", "expandable_segments:True")

        data_dir = local_path()
        cache_dir = local_cache_path()

        save_folder = remote_path(self.relpath)
        output_dir = os.path.join(data_dir, self.relpath)
        dataset_cache_dir = os.path.join(cache_dir, "datasets")
        work_dir = os.path.join(cache_dir, "training", self.run_name)

        builder.ensure_directory(output_dir)
        builder.ensure_directory(dataset_cache_dir)

        # Download all unique GCS directories at once
        all_chunks = list(self.train_chunks) + [c for _, c in self.validation_chunks]
        _download_chunk_dirs(builder, all_chunks, dataset_cache_dir)

        # Resolve training data paths
        train_paths: List[str] = [
            _resolve_chunk_path(c, dataset_cache_dir) for c in self.train_chunks
        ]

        # Resolve validation data paths
        val_datasets: Dict[str, List[str]] = {
            label: [_resolve_chunk_path(c, dataset_cache_dir)]
            for label, c in self.validation_chunks
        }

        # Generate and write YAML config
        yaml_config = self._build_yaml_config(save_folder, train_paths, val_datasets, work_dir)
        config_path = os.path.join(output_dir, "config.yaml")
        builder.create_yaml_file(config_path, yaml_config)

        # Launch training (rdzv-endpoint=localhost:0 picks a free port, avoids shell quoting issues)
        launch_script = os.path.join(
            Project.config.jolmo_path, "src", "scripts", "launch_from_yaml.py",
        )
        builder.run_command(
            f"torchrun --rdzv-endpoint=localhost:0 --rdzv-backend=c10d "
            f"--nproc_per_node={self.num_processes} {launch_script} {config_path}"
        )

        # Post-training: unshard, convert to HF, upload
        self._postprocess(builder, save_folder, output_dir)

    def _postprocess(self, builder: Task, save_folder: str, output_dir: str):
        """Unshard the final checkpoint, convert to HF format, and upload."""
        jolmo_path = Project.config.jolmo_path

        final_checkpoint_dir = os.path.join(save_folder, "final")
        unsharded_dir = os.path.join(output_dir, "final-unsharded")
        hf_dir = os.path.join(output_dir, "final-hf")

        # Unshard
        if self.unshard_checkpoint:
            unshard_script = os.path.join(jolmo_path, "src", "scripts", "unshard.py")
            builder.run_command(
                f'python3 {unshard_script} "{final_checkpoint_dir}" "{unsharded_dir}" '
                f'--overwrite --pre-download --work-dir "{output_dir}/cache"'
            )

        # Convert to HuggingFace format
        if self.convert_to_hf:
            convert_script = os.path.join(
                jolmo_path, "src", "examples", "huggingface", "convert_checkpoint_to_hf.py",
            )
            builder.run_command(
                f'python3 {convert_script} -i "{final_checkpoint_dir}" -o "{hf_dir}" '
                f"--skip-validation --device cpu"
            )

        if self.upload:
            # Upload unsharded OLMo checkpoint
            builder.upload_to_gs(
                unsharded_dir,
                remote_path(self.olmo_model_relpath),
                contents=True,
                directory=True,
            )
            # Upload the original config.json alongside the unsharded weights
            builder.upload_to_gs(
                os.path.join(final_checkpoint_dir, "config.json"),
                remote_path(self.olmo_model_relpath, "config.json"),
            )
            # Upload HuggingFace checkpoint
            builder.upload_to_gs(
                hf_dir,
                remote_path(self.hf_model_relpath),
                contents=True,
                directory=True,
            )
