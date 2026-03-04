"""JOLMo AdamW pretraining and evaluation runner."""

# 1) Load project configuration as early as possible
from experiments import Project
Project.init('adamw-test')

# 2) Rest of imports
from experiments import SlurmExecutor, ArtifactSet
from launch_jolmo.artifacts import PretrainedModel, ModelEvaluation
from launch_jolmo.cpt import build_cpt_models, build_cpt_model_evaluations


# Slurm partition for pretrain and eval jobs
PARTITION = 'general'

# Build AdamW pretrained models with JOLMo
pretrained_models = ArtifactSet.from_product(
    cls=PretrainedModel,
    params={
        'optimizer': ['adamw'],
        'pt_lr': [2e-3, 1e-3],  # 3e-3
        'train_tokens': [2],  # In billions
        'weight_decay': [0.1],
        'batch_size': [512],
        'scheduler_name': ['cosine_with_warmup'],
        'scheduler_alpha_f': [0.1],
        'model_size': ['60m'],
        'pretrain_dataset': 'dclm',
        'max_sequence_length': [1024],
        'partition': [PARTITION],
    }
)


# Evaluations for AdamW models
model_evaluations = pretrained_models.map(lambda model: ModelEvaluation(model=model))

# # CPT stages for AdamW models
# cpt_models = build_cpt_models(pretrained_models)
# cpt_model_evaluations = build_cpt_model_evaluations(cpt_models)


# Setup command for the executor
setup_command = ' && '.join([
    'source ~/miniconda3/etc/profile.d/conda.sh',
    'conda activate myenv313'
])

# Create executor
executor = SlurmExecutor(
    setup_command=setup_command,
)


# Stage AdamW pretraining and evaluations
executor.stage('pretrain', pretrained_models)
executor.stage('pretrain_eval', model_evaluations)

# # Stage CPT and its evaluations
# executor.stage('cpt', cpt_models)
# executor.stage('cpt_eval', cpt_model_evaluations)


if __name__ == '__main__':
    executor.auto_cli()
