"""
JOLMo Artifacts - Complete standalone system for JOLMo-based training.

This module defines artifacts for JOLMo-based training experiments compatible with
the experiments framework while using JOLMo's launch_from_yaml.py infrastructure.
"""

import os
import logging
import math
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple, cast
from experiments import Artifact, Task, Project
from launch_jolmo import globals as G

log = logging.getLogger(__name__)

BILLION = 10**9
MILLION = 10**6

# --- Data Configuration Maps (copied from launch/artifacts.py) ---

LIST_OF_PRETRAIN_FILES = {
    "c4": {
        "data_paths": [f'c4/train/preprocessed_c4_v1_7-dd_ngram_dp_030-qc_cc_en_bin_001-fix_gpt-neox-olmo-dolma-v1_5_part-{i:03d}-00000.npy' for i in range(151)],
        "anneal_data_paths": [f'c4/train/preprocessed_c4_v1_7-dd_ngram_dp_030-qc_cc_en_bin_001-fix_gpt-neox-olmo-dolma-v1_5_part-{i:03d}-00000.npy' for i in range(151, 171)],
        "tokens_per_file": 750 * MILLION,
        "val": {
            "c4-validation": ['c4/val/eval-data_perplexity_v3_small_gptneox20b_c4_en_val_part-0-00000.npy'],
        }
    },
    "dclm": {
        "data_paths": [
            f'dclm/train/preprocessed_dclm_text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_allenai_dolma2-tokenizer_part-{i:03d}/{j:05d}.npy'
            for i in range(50) for j in range(5)
        ],
        "anneal_data_paths": [
            f'dclm/train/preprocessed_dclm_text_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_allenai_dolma2-tokenizer_part-{i:03d}/{j:05d}.npy'
            for i in range(50, 60) for j in range(5)
        ],
        "tokens_per_file": 3 * BILLION,
        "val": {
            "dclm-validation": ['dclm/val/dclm-20m.npy']
        }
    }
}

LIST_OF_CPT_FILES = {
    "c4": {
        "starcoder": {
            "data_paths": ["starcoder/train/preprocessed_starcoder_v0_decontaminated_doc_only_gpt-neox-olmo-dolma-v1_5_part-00-00000.npy"],
            "mask_paths": [],
            "val": {"starcoder-validation": ['starcoder/val/preprocessed_starcoder_v0_decontaminated_doc_only_gpt-neox-olmo-dolma-v1_5_part-00-00001.npy']}
        },
        "tulu": {
            "data_paths": ["allenai_tulu-3-sft-mixture/train/input_ids.npy"],
            "mask_paths": ["allenai_tulu-3-sft-mixture/train/label_mask.npy"],
            "val": {"tulu-validation": {"data": ['allenai_tulu-3-sft-mixture/val/input_ids_tulu.npy'], "masks": ['allenai_tulu-3-sft-mixture/val/label_mask.npy']}}
        },
        "alpaca": {
            "data_paths": ["tatsu-lab_alpaca/train/input_ids.npy"],
            "mask_paths": ["tatsu-lab_alpaca/train/label_mask.npy"],
            "val": {"alpaca-validation": {"data": ['tatsu-lab_alpaca/val/input_ids_alpaca.npy'], "masks": ['tatsu-lab_alpaca/val/label_mask.npy']}}
        },
        "gsm8k": {
            "data_paths": ["openai_gsm8k_main/train/input_ids.npy"],
            "mask_paths": ["openai_gsm8k_main/train/label_mask.npy"],
            "val": {"gsm8k-validation": {"data": ['openai_gsm8k_main/val/input_ids_gsm8k.npy'], "masks": ['openai_gsm8k_main/val/label_mask.npy']}}
        },
        "siqa": {
            "data_paths": ["social_i_qa/train/input_ids.npy"],
            "mask_paths": ["social_i_qa/train/label_mask.npy"],
            "val": {"siqa-validation": {"data": ['social_i_qa/val/input_ids.npy'], "masks": ['social_i_qa/val/label_mask.npy']}}
        },
        "rte": {
            "data_paths": ["SetFit_rte/train/input_ids.npy"],
            "mask_paths": ["SetFit_rte/train/label_mask.npy"],
            "val": {"rte-validation": {"data": ['SetFit_rte/val/input_ids.npy'], "masks": ['SetFit_rte/val/label_mask.npy']}}
        },
        "tinygsm": {
            "data_paths": ["TinyGSM_TinyGSM/train/input_ids.npy"],
            "mask_paths": ["TinyGSM_TinyGSM/train/label_mask.npy"],
            "val": {"tinygsm-validation": {"data": ['TinyGSM_TinyGSM/val/input_ids.npy'], "masks": ['TinyGSM_TinyGSM/val/label_mask.npy']}}
        },
        "hotpotqa": {
            "data_paths": ["hotpotqa_hotpot_qa_fullwiki/train/input_ids.npy"],
            "mask_paths": ["hotpotqa_hotpot_qa_fullwiki/train/label_mask.npy"],
            "val": {
                "hotpotqa-validation": {
                    "data": ['hotpotqa_hotpot_qa_fullwiki/val/input_ids.npy'],
                    "masks": ['hotpotqa_hotpot_qa_fullwiki/val/label_mask.npy']
                }
            }
        },
        "musicpile": {
            "data_paths": ["m-a-p_MusicPile-sft/train/input_ids.npy"],
            "mask_paths": ["m-a-p_MusicPile-sft/train/label_mask.npy"],
            "val": {
                "musicpile-validation": {
                    "data": ['m-a-p_MusicPile-sft/val/input_ids.npy'],
                    "masks": ['m-a-p_MusicPile-sft/val/label_mask.npy']
                }
            }
        },
        "stackmathqa": {
            "data_paths": ["math-ai_StackMathQA_stackmathqa1600k/train/input_ids.npy"],
            "mask_paths": ["math-ai_StackMathQA_stackmathqa1600k/train/label_mask.npy"],
            "val": {
                "stackmathqa-validation": {
                    "data": ['math-ai_StackMathQA_stackmathqa1600k/val/input_ids.npy'],
                    "masks": ['math-ai_StackMathQA_stackmathqa1600k/val/label_mask.npy']
                }
            }
        },
    },
    "dclm": {
        "tulu": {
            "data_paths": ["allenai_tulu-3-sft-mixture/train/input_ids.npy"],
            "mask_paths": ["allenai_tulu-3-sft-mixture/train/label_mask.npy"],
            "val": {"tulu-validation": {"data": ['allenai_tulu-3-sft-mixture/val/input_ids-tulu.npy'], "masks": ['allenai_tulu-3-sft-mixture/val/label_mask.npy']}}
        },
        "starcoder": {
            "data_paths": ["bigcode_starcoderdata/train/input_ids.npy"],
            "mask_paths": ["bigcode_starcoderdata/train/label_mask.npy"],
            "val": {"starcoder-validation": {"data": ['bigcode_starcoderdata/val/input_ids-starcoder.npy'], "masks": ['bigcode_starcoderdata/val/label_mask.npy']}}
        },
        "musicpile": {
            "data_paths": ["musicpile/train/input_ids.npy"],
            "mask_paths": ["musicpile/train/label_mask.npy"],
            "val": {"musicpile-validation": {"data": ['musicpile/val/input_ids-musicpile.npy'], "masks": ['musicpile/val/label_mask.npy']}}
        },
        "alpaca": {
            "data_paths": ["tatsu-lab_alpaca/train/input_ids.npy"],
            "mask_paths": ["tatsu-lab_alpaca/train/label_mask.npy"],
            "val": {"alpaca-validation": {"data": ['tatsu-lab_alpaca/val/input_ids-alpaca.npy'], "masks": ['tatsu-lab_alpaca/val/label_mask.npy']}},
            "train_tokens": 3.6,
        },
        "gsm8k": {
            "data_paths": ["openai_gsm8k/train/input_ids.npy"],
            "mask_paths": ["openai_gsm8k/train/label_mask.npy"],
            "val": {"gsm8k-validation": {"data": ['openai_gsm8k/val/input_ids-gsm8k.npy'], "masks": ['openai_gsm8k/val/label_mask.npy']}},
            "train_tokens": 1.2,
        },
        "siqa": {
            "data_paths": ["allenai_social_i_qa/train/input_ids.npy"],
            "mask_paths": ["allenai_social_i_qa/train/label_mask.npy"],
            "val": {"siqa-validation": {"data": ['allenai_social_i_qa/val/input_ids-siqa.npy'], "masks": ['allenai_social_i_qa/val/label_mask.npy']}},
            "train_tokens": 1.18,
        },
        "open-platypus": {
            "data_paths": ["garage-bAInd_Open-Platypus/train/input_ids.npy"],
            "mask_paths": ["garage-bAInd_Open-Platypus/train/label_mask.npy"],
            "val": {"open-platypus-validation": {"data": ['garage-bAInd_Open-Platypus/val/input_ids-open-platypus.npy'], "masks": ['garage-bAInd_Open-Platypus/val/label_mask.npy']}},
            "train_tokens": 7,
        },
        "stackmathqa": {
            "data_paths": ["math-ai_StackMathQA/train/input_ids.npy"],
            "mask_paths": ["math-ai_StackMathQA/train/label_mask.npy"],
            "val": {"stackmathqa-validation": {"data": ['math-ai_StackMathQA/val/input_ids-stackmathqa.npy'], "masks": ['math-ai_StackMathQA/val/label_mask.npy']}},
        },
        "helpsteer": {
            "data_paths": ["nvidia_HelpSteer/train/input_ids.npy"],
            "mask_paths": ["nvidia_HelpSteer/train/label_mask.npy"],
            "val": {"helpsteer-validation": {"data": ['nvidia_HelpSteer/val/input_ids-helpsteer.npy'], "masks": ['nvidia_HelpSteer/val/label_mask.npy']}},
        },
    }
}

PT_LR = {
    20: {
        4: 3e-3,
        8: 3e-3,
        16: 3e-3,
        32: 1e-3,
        64: 1e-3,
    },
    60: {
        12: 1e-3,
        24: 1e-3,
        48: 6e-4,
        96: 6e-4,
        192: 3e-4,
    },
    150: {
        15: 1e-3,
        30: 1e-3,
        60: 6e-4,
        120: 3e-4,
    },
}

WARMUP_STEPS = {
    20: 1000,
    30: 1200,
    60: 2000,
    150: 3000,
}

# Merge pretrain validation sets into CPT dictionaries
for base in LIST_OF_PRETRAIN_FILES:
    base_val = LIST_OF_PRETRAIN_FILES[base]["val"]
    for cpt in LIST_OF_CPT_FILES.get(base, {}):
        LIST_OF_CPT_FILES[base][cpt]["val"].update(base_val)


# --- Helper Functions ---


def _optimizer_class_name(optimizer: str) -> str:
    """Map optimizer name to JOLMo/olmo_core config class."""
    name = optimizer.lower()
    if name == "adamw":
        return "olmo_core.optim.AdamWConfig"
    if name == "adam":
        return "olmo_core.optim.AdamConfig"
    if name == "muon":
        return "olmo_core.optim.MuonConfig"
    if name == "sam":
        return "olmo_core.optim.AdamWConfig"  # SAM wraps AdamW
    raise ValueError(f"Unsupported optimizer '{optimizer}'. Supported: ['adamw', 'adam', 'muon', 'sam']")


def _build_optimizer_spec(
    optimizer: str,
    lr: float,
    betas: Tuple[float, float],
    weight_decay: float,
    *,
    muon_lr: float = 0.02,
    muon_weight_decay: float = 0.0,
) -> Dict[str, Any]:
    """Build optimizer config dict for JOLMo YAML."""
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


def get_train_files(dataset_name: str, n_tokens_billion: int, train_stage: str = 'stable') -> List[str]:
    """Get training file paths based on dataset and token count."""
    info = LIST_OF_PRETRAIN_FILES[dataset_name]
    data_source = info["data_paths"] if train_stage == 'stable' else info["anneal_data_paths"]
    
    n_files = min(math.ceil(n_tokens_billion * BILLION / info["tokens_per_file"]) + 1, len(data_source))
    log.info(f"Downloading {n_files} files from {dataset_name.upper()}")
    return data_source[:n_files]


def create_jolmo_yaml_config(
    run_name: str,
    save_folder: str,
    model_size: str,
    train_data_paths: List[str],
    val_datasets: Dict[str, List[str]],
    optimizer: str,
    learning_rate: float,
    weight_decay: float,
    sam_rho: float = None,
    muon_lr: float = 0.02,
    muon_weight_decay: float = 0.0,
    max_sequence_length: int = 1024,
    global_batch_size: int = 256,
    train_tokens: int = None,  # In millions or billions
    scheduler_name: str = 'cosine_with_warmup',
    scheduler_alpha_f: float = 0.1,
    scheduler_t_warmup: int = 1000,
    wandb_project: str = None,
    wandb_entity: str = None,
    load_path: str = None,
    load_optim_state: bool = False,
    load_trainer_state: bool = False,
    tokenizer_identifier: str = 'gpt2',
    pretrain_dataset: str = 'c4',
) -> Dict[str, Any]:
    """
    Create a YAML config dict compatible with JOLMo's launch_from_yaml.py
    """
    
    # Map model sizes to JOLMo factory names
    model_factories = {
        '20m': 'llama2_20M',
        '30m': 'olmo2_30M',  # Need to create this factory
        '60m': 'llama2_60M',
        '150m': 'llama2_150M',
        '271m': 'llama2_271M',
        '1b': 'llama_1B',
        '7b': 'llama_7B',
    }
    
    model_factory = model_factories.get(model_size.lower(), 'llama2_271M')
    
    # Determine vocab size based on dataset
    if pretrain_dataset == "dclm":
        vocab_size = 100278
    else:
        vocab_size = 50304  # GPT-2 tokenizer
    
    # Calculate tokens for training duration
    if train_tokens is not None:
        if train_tokens < 1000:  # Assume billions
            n_tokens = int(train_tokens * BILLION)
        else:  # Assume already in absolute tokens
            n_tokens = train_tokens
    else:
        n_tokens = 100 * MILLION  # Default
    
    # Determine train_module_type based on optimizer
    train_module_type = "sam" if optimizer == "sam" else "normal"
    
    # Base config
    config = {
        'model_factory': model_factory,
        'model_factory_args': {
            'vocab_size': vocab_size,
        },
        'train_module_type': train_module_type,
        'train_module': {
            '_CLASS_': 'olmo_core.train.train_module.transformer.config.TransformerTrainModuleConfig',
            'rank_microbatch_size': 32768,  # 32K tokens per GPU
            'max_sequence_length': max_sequence_length,
            'optim': _build_optimizer_spec(
                optimizer, learning_rate, (0.9, 0.95), weight_decay,
                muon_lr=muon_lr, muon_weight_decay=muon_weight_decay,
            ),
            'scheduler': {
                '_CLASS_': 'olmo_core.optim.CosWithWarmup',
                'warmup_steps': scheduler_t_warmup,
                'alpha_f': scheduler_alpha_f,
            },
            'dp_config': {
                '_CLASS_': 'olmo_core.train.train_module.transformer.config.TransformerDataParallelConfig',
                'name': 'fsdp',
                'param_dtype': 'bfloat16',
                'reduce_dtype': 'float32',
            },
            'max_grad_norm': 1.0,
            'compile_model': True,
        },
        'dataset': {
            '_CLASS_': 'olmo_core.data.NumpyFSLDatasetConfig',
            'paths': train_data_paths,
            'sequence_length': max_sequence_length,
            'tokenizer': {
                '_CLASS_': 'olmo_core.data.TokenizerConfig',
                'identifier': tokenizer_identifier,
            },
            'work_dir': '/tmp/dataset-cache',
        },
        'data_loader': {
            '_CLASS_': 'olmo_core.data.NumpyDataLoaderConfig',
            'global_batch_size': global_batch_size * max_sequence_length,  # Convert to tokens
            'seed': 6198,
            'num_workers': 4,
        },
        'trainer': {
            '_CLASS_': 'olmo_core.train.config.TrainerConfig',
            'save_folder': save_folder,
            'save_overwrite': False,
            'metrics_collect_interval': 10,
            'cancel_check_interval': 10,
            'callbacks': {
                'checkpointer': {
                    '_CLASS_': 'olmo_core.train.callbacks.checkpointer.CheckpointerCallback',
                    'save_interval': 1000,
                    'ephemeral_save_interval': 100,
                    'save_async': True,
                },
                'config_saver': {
                    '_CLASS_': 'olmo_core.train.callbacks.config_saver.ConfigSaverCallback',
                },
            },
        },
        'init_seed': 6198,
        'n_tokens': n_tokens,
    }

    if pretrain_dataset == "dclm":
        config['dataset']['dtype'] = 'uint16'
    
    # Add SAM config if using SAM
    if train_module_type == "sam":
        config['sam'] = {
            '_CLASS_': 'olmo_core.train.train_module.transformer.config.TransformerSAMConfig',
            'rho': sam_rho or 0.05,
            'adaptive': False,
        }
    
    # Add WandB config if provided
    if wandb_project:
        config['wandb'] = {
            'enabled': True,
            'name': run_name,
            'project': wandb_project,
            'entity': wandb_entity,
            'group': 'optimizer-experiments',
            'tags': [optimizer],
            'id': run_name,
            'resume': 'allow',
        }
    else:
        config['wandb'] = {'enabled': False}
    
    # Add validation datasets
    if val_datasets:
        config['validation_datasets'] = val_datasets
        config['validation_eval_interval'] = 250
        config['validation_eval_on_finish'] = True
    
    # Add checkpoint loading if provided
    if load_path:
        config['load_path'] = load_path
        config['load_optim_state'] = load_optim_state
        config['load_trainer_state'] = load_trainer_state
        config['load_data_loader_state'] = True
    
    return config


@dataclass(frozen=True)
class PretrainedModel(Artifact):
    """Pretrained model artifact using JOLMo infrastructure."""
    train_tokens: int  # In billions
    model_size: str = '20m'
    optimizer: str = 'adamw'
    pt_lr: float = 6e-4
    weight_decay: float = 0.1
    sam_rho: float = 0.05
    muon_lr: float = 0.02
    muon_weight_decay: float = 0.0
    batch_size: int = 256
    scheduler_name: str = 'cosine_with_warmup'
    scheduler_alpha_f: float = 0.1
    pretrain_gpus: int = 8
    pretrain_dataset: str = "dclm"
    max_sequence_length: int = 1024
    partition: str = 'preempt'

    @property
    def learning_rate(self) -> float:
        if self.pt_lr == -1:
            return PT_LR[int(self.model_size[:-1])][self.train_tokens]
        return self.pt_lr

    @property
    def scheduler_t_warmup(self) -> int:
        return WARMUP_STEPS[int(self.model_size[:-1])]

    @property
    def relpath(self) -> str:
        return f'PretrainedModel/{self.run_name}'

    @property
    def checkpoint_relpath(self) -> str:
        return f'{self.relpath}/final-unsharded'

    @property
    def run_name(self) -> str:
        lr_str = f'{self.learning_rate:.1e}'.replace('e-0', 'e-')
        wd_str = f'{self.weight_decay:.0e}'.replace('e-0', 'e-') if self.weight_decay > 0 else '0'
        tk_str = f'{self.train_tokens}B'
        
        name = f'OLMo2-{self.model_size}-tk{tk_str}-{self.optimizer}-lr{lr_str}-wd{wd_str}-bs{self.batch_size}'
        
        if self.optimizer == 'sam':
            name = f'OLMo2-{self.model_size}-tk{tk_str}-sam-lr{lr_str}-wd{wd_str}-bs{self.batch_size}'
            name += f'-rho{self.sam_rho:.0e}'.replace('e-0', 'e-')
        elif self.optimizer == 'muon':
            name = f'llama2-{self.model_size}-tk{tk_str}-muon-lr{lr_str}-wd{wd_str}-bs{self.batch_size}'
            name += f'-muonlr{self.muon_lr:.0e}'.replace('e-0', 'e-')
            if self.muon_weight_decay > 0:
                name += f'-muonwd{self.muon_weight_decay:.0e}'.replace('e-0', 'e-')
            
        return name

    @property
    def exists(self) -> bool:
        if not Project.config.CHECK_EXISTS_REMOTE:
            return False
            
        remote_path = os.path.join(cast(str, Project.config.GS_PATH), self.checkpoint_relpath)
        remote_files = G.get_remote_files(subfolder='PretrainedModel')
        
        found = any(f.startswith(remote_path) for f in remote_files)
        status = "✓ EXISTS" if found else "❌ NOT found"
        log.info(f"[PretrainedModel] {status}: {self.run_name}")
        return found

    def get_requirements(self) -> Dict[str, Any]:
        return {
            "gpus": f"{self.pretrain_gpus}",
            "nodes": 1,
            "cpus": max(1, self.pretrain_gpus * 2),
            "mem": '64GB',
            "requeue": True,
            "partition": self.partition,
            "time": "2-00:00:00",
            "exclude": "babel-x9-16",
        }

    def construct(self, builder: Task):
        local_output_path = G.get_random_local_path()
        local_data_path = local_output_path if G.DOWNLOAD_DATA else G.LOCAL_DATA_PATH
        
        save_folder = os.path.join(local_output_path, self.relpath)
        remote_folder = os.path.join(cast(str, G.GS_PATH), self.relpath)
        
        # Prepare data paths
        train_data_paths = [
            os.path.join(local_data_path, p) 
            for p in get_train_files(self.pretrain_dataset, self.train_tokens)
        ]
        
        # Validation datasets
        val_info = LIST_OF_PRETRAIN_FILES[self.pretrain_dataset]["val"]
        val_datasets = {
            k: [os.path.join(local_data_path, p) for p in v]
            for k, v in val_info.items()
            if isinstance(v, list)
        }
        
        # Tokenizer
        tokenizer_id = "allenai/dolma2-tokenizer" if self.pretrain_dataset == "dclm" else "gpt2"
        
        # Create YAML config
        config = create_jolmo_yaml_config(
            run_name=self.run_name,
            save_folder=save_folder,
            model_size=self.model_size,
            train_data_paths=train_data_paths,
            val_datasets=val_datasets,
            optimizer=self.optimizer,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            sam_rho=self.sam_rho if self.optimizer == 'sam' else None,
            muon_lr=self.muon_lr,
            muon_weight_decay=self.muon_weight_decay,
            max_sequence_length=self.max_sequence_length,
            global_batch_size=self.batch_size,
            train_tokens=self.train_tokens * BILLION,
            scheduler_name=self.scheduler_name,
            scheduler_alpha_f=self.scheduler_alpha_f,
            scheduler_t_warmup=self.scheduler_t_warmup,
            wandb_project=cast(str, G.PROJECT_NAME),
            wandb_entity=cast(str, G.WANDB_ENTITY),
            tokenizer_identifier=tokenizer_id,
            pretrain_dataset=self.pretrain_dataset,
        )
        
        # Setup and sync
        builder.set_env("WANDB_API_KEY", cast(str, Project.config.wandb_api_key))
        builder.set_env("SYNC_CMD", f"gsutil -m rsync -r {save_folder}/ {remote_folder}/")
        builder.ensure_directory(save_folder)
        
        # Try to resume if checkpoint exists
        builder.rsync_from_gs(
            remote_folder, save_folder, 
            delete=True, checksum=False, skip_existing=False, 
            check_exists=True, contents=True
        )
        
        # Save config
        config_path = os.path.join(save_folder, 'jolmo_config.yaml')
        builder.create_yaml_file(config_path, config)
        
        # Download data if needed
        if G.DOWNLOAD_DATA:
            all_paths = train_data_paths + [p for v in val_datasets.values() for p in v]
            unique_dirs = {os.path.dirname(p) for p in all_paths}
            gs_data_path = cast(str, G.GS_DATA_PATH)
            for local_dir in unique_dirs:
                gs_dir = local_dir.replace(local_data_path, gs_data_path)
                builder.download_from_gs(gs_dir, local_dir, directory=True)
        
        # Run JOLMo training
        jolmo_path = os.path.join(cast(str, Project.config.OLMO_PATH), 'JOLMo')
        launch_script = os.path.join(jolmo_path, 'src', 'scripts', 'launch_from_yaml.py')
        builder.run_command(
            f'cd {jolmo_path} && '
            f'torchrun --rdzv-endpoint=localhost:0 --rdzv-backend=c10d '
            f'--nproc_per_node={self.pretrain_gpus} {launch_script} {config_path}'
        )
        
        builder.rsync_to_gs(save_folder, remote_folder, delete=True, checksum=False, contents=True)


@dataclass(frozen=True)
class CPTModel(Artifact):
    """Continual pre-training model artifact using JOLMo infrastructure."""
    train_tokens: int  # In millions
    pretrained_model: PretrainedModel
    cpt_dataset: str
    optimizer: str = 'adamw'
    learning_rate: float = 6e-4
    weight_decay: float = 0.1
    muon_lr: float = 0.02
    muon_weight_decay: float = 0.0
    batch_size: int = 64
    scheduler_name: str = 'cosine_with_warmup'
    scheduler_alpha_f: float = 0.1
    cpt_gpus: int = 2
    partition: str = 'preempt'

    @property
    def relpath(self) -> str:
        return f'CPTModel/{self.cpt_dataset}/{self.run_name}'

    @property
    def checkpoint_relpath(self) -> str:
        return f'{self.relpath}/final-unsharded'

    @property
    def pretrain_dataset(self) -> str:
        return self.pretrained_model.pretrain_dataset

    @property
    def run_name(self) -> str:
        pre_name = self.pretrained_model.run_name
        lr_str = f'{self.learning_rate:.2e}'.replace('e-0', 'e-')
        wd_str = f'{self.weight_decay:.0e}'.replace('e-0', 'e-') if self.weight_decay > 0 else '0'
        
        name = f'{pre_name}-CPT-{self.cpt_dataset}-tk{self.train_tokens}M-{self.optimizer}-lr{lr_str}-wd{wd_str}-bs{self.batch_size}'
        if self.optimizer == 'muon':
            name += f'-muonlr{self.muon_lr:.0e}'.replace('e-0', 'e-')
            if self.muon_weight_decay > 0:
                name += f'-muonwd{self.muon_weight_decay:.0e}'.replace('e-0', 'e-')
        return name

    @property
    def exists(self) -> bool:
        if not Project.config.CHECK_EXISTS_REMOTE:
            return False
        remote_path = os.path.join(cast(str, Project.config.GS_PATH), self.checkpoint_relpath)
        remote_files = G.get_remote_files(subfolder=f'CPTModel/{self.cpt_dataset}')
        found = any(f.startswith(remote_path) for f in remote_files)
        log.info(f"[CPTModel] {'✓ EXISTS' if found else '❌ NOT found'}: {self.cpt_dataset}")
        return found

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'gpus': f'{self.cpt_gpus}',
            'nodes': 1,
            'cpus-per-task': self.cpt_gpus * 2,
            'mem': '64GB',
            'requeue': True,
            'partition': self.partition,
        }

    def construct(self, builder: Task):
        local_root = G.get_random_local_path()
        save_folder = os.path.join(local_root, self.relpath)
        gs_root = cast(str, Project.config.GS_PATH)
        remote_folder = os.path.join(gs_root, self.relpath)

        # Load pretrained checkpoint
        pre_ckpt_rel = self.pretrained_model.checkpoint_relpath
        local_pre_path = os.path.join(local_root, pre_ckpt_rel)
        builder.rsync_from_gs(
            os.path.join(gs_root, pre_ckpt_rel), 
            local_pre_path, 
            delete=True, checksum=True, skip_existing=True, 
            check_exists=True, contents=True
        )

        # Get CPT data paths
        dataset_info = LIST_OF_CPT_FILES[self.pretrain_dataset][self.cpt_dataset]
        train_paths = [os.path.join(local_root, p) for p in dataset_info["data_paths"]]
        
        # Validation datasets
        val_datasets = {}
        for k, v in dataset_info["val"].items():
            paths = v.get("data", []) if isinstance(v, dict) else v
            val_datasets[k] = [os.path.join(local_root, p) for p in paths]

        # Tokenizer
        tokenizer_id = "allenai/dolma2-tokenizer" if self.pretrain_dataset == "dclm" else "gpt2"
        
        # Calculate warmup steps
        total_steps = max(1, (self.train_tokens * MILLION) // (self.batch_size * 1024))
        warmup_steps = max(1, int(total_steps * 0.1))

        # Create YAML config for CPT
        config = create_jolmo_yaml_config(
            run_name=self.run_name,
            save_folder=save_folder,
            model_size=self.pretrained_model.model_size,
            train_data_paths=train_paths,
            val_datasets=val_datasets,
            optimizer=self.optimizer,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            muon_lr=self.muon_lr,
            muon_weight_decay=self.muon_weight_decay,
            max_sequence_length=self.pretrained_model.max_sequence_length,
            global_batch_size=self.batch_size,
            train_tokens=self.train_tokens * MILLION,
            scheduler_name=self.scheduler_name,
            scheduler_alpha_f=self.scheduler_alpha_f,
            scheduler_t_warmup=warmup_steps,
            wandb_project=cast(str, G.PROJECT_NAME),
            wandb_entity=cast(str, G.WANDB_ENTITY),
            load_path=local_pre_path,
            load_optim_state=False,  # Reset optimizer for CPT
            load_trainer_state=False,  # Reset trainer state for CPT
            tokenizer_identifier=tokenizer_id,
            pretrain_dataset=self.pretrain_dataset,
        )

        # Setup
        builder.set_env("WANDB_API_KEY", cast(str, Project.config.wandb_api_key))
        builder.ensure_directory(save_folder)
        config_path = os.path.join(save_folder, 'jolmo_config.yaml')
        builder.create_yaml_file(config_path, config)

        # Download data
        gs_data_path = cast(str, Project.config.GS_DATA_PATH)
        all_paths = train_paths + [p for v in val_datasets.values() for p in v]
        for p in all_paths:
            builder.download_from_gs(p.replace(local_root, gs_data_path), p, directory=False)

        # Run JOLMo training
        jolmo_path = os.path.join(cast(str, Project.config.OLMO_PATH), 'JOLMo')
        launch_script = os.path.join(jolmo_path, 'src', 'scripts', 'launch_from_yaml.py')
        builder.run_command(
            f'cd {jolmo_path} && '
            f'torchrun --rdzv-endpoint=localhost:0 --rdzv-backend=c10d '
            f'--nproc_per_node={self.cpt_gpus} {launch_script} {config_path}'
        )
        
        builder.upload_to_gs(save_folder, remote_folder, directory=True)




@dataclass(frozen=True)
class ModelEvaluation(Artifact):
    """Language modeling evaluation (loss) for JOLMo models using evaluate.py."""
    model: "PretrainedModel | CPTModel"
    device: str = 'cuda'
    chunk_size: int = 1024
    batch_size: int = 8
    partition: str = 'preempt'

    @property
    def relpath(self) -> str:
        return f'ModelEvaluation/{self.model.run_name}-eval.json'

    @property
    def exists(self) -> bool:
        if not Project.config.CHECK_EXISTS_REMOTE:
            return False
        remote_path = os.path.join(cast(str, Project.config.GS_PATH), self.relpath)
        remote_files = G.get_remote_files(subfolder='ModelEvaluation')
        found = any(f.startswith(remote_path) for f in remote_files)
        log.info(f"[ModelEvaluation] {'✓ EXISTS' if found else '❌ NOT found'}: {self.model.run_name}")
        return found

    def get_requirements(self) -> Dict[str, Any]:
        return {
            'gpus': 1,
            'nodes': 1,
            'cpus-per-task': 4,
            'mem': '64GB',
            'partition': self.partition,
            'time': "1-00:00:00"
        }

    def construct(self, builder: Task):
        local_root = G.get_random_local_path()
        local_output = os.path.join(local_root, self.relpath)
        builder.ensure_directory(os.path.dirname(local_output))

        # 1. Fetch model checkpoint
        local_model = os.path.join(local_root, self.model.checkpoint_relpath)
        builder.rsync_from_gs(
            os.path.join(cast(str, Project.config.GS_PATH), self.model.checkpoint_relpath),
            local_model,
            delete=False,
            checksum=False,
            skip_existing=False,
            check_exists=True,
            contents=True
        )

        # 2. Gather eval data (same logic as original ModelEvaluation)
        eval_meta = (
            LIST_OF_CPT_FILES[self.model.pretrain_dataset][self.model.cpt_dataset]["val"]
            if isinstance(self.model, CPTModel)
            else LIST_OF_PRETRAIN_FILES[self.model.pretrain_dataset]["val"]
        )

        # Collect all validation datasets
        validation_datasets = []
        gs_data_path = cast(str, Project.config.GS_DATA_PATH)

        for name, meta in eval_meta.items():
            paths = meta.get("data", []) if isinstance(meta, dict) else meta
            
            local_paths = []
            for p in paths:
                local_path = os.path.join(local_root, p)
                builder.download_from_gs(
                    os.path.join(gs_data_path, p),
                    local_path,
                    directory=False
                )
                local_paths.append(local_path)
            
            if local_paths:
                validation_datasets.append({
                    'name': name,
                    'paths': local_paths
                })

        # 3. Create evaluation config YAML
        model_type = "olmo"
        
        eval_config = {
            'model': {
                'type': model_type,
                'path': local_model
            },
            'validation_datasets': validation_datasets,
            'chunk_size': self.chunk_size,
            'batch_size': self.batch_size,
            'device': self.device
        }
        
        eval_config_path = os.path.join(local_root, 'eval_config.yaml')
        builder.create_yaml_file(eval_config_path, eval_config)

        # 4. Run evaluate.py
        jolmo_path = os.path.join(cast(str, Project.config.OLMO_PATH), 'JOLMo')
        eval_script = os.path.join(jolmo_path, 'src', 'scripts', 'evaluate.py')
        
        builder.run_command(
            f'cd {jolmo_path} && python {eval_script} {eval_config_path} --output {local_output}'
        )
        
        # 5. Upload results
        builder.rsync_to_gs(
            os.path.dirname(local_output),
            os.path.join(cast(str, Project.config.GS_PATH), 'ModelEvaluation'),
            delete=False,
            checksum=False,
            contents=True
        )



