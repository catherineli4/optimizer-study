"""JOLMo SAM pretraining and evaluation runner."""

# 1) Load project configuration as early as possible
from experiments import Project
Project.init('jolmo-sam-150m')

# 2) Rest of imports
from experiments import SlurmExecutor, ArtifactSet
from launch_jolmo.jolmo_artifacts import JOLMoPretrainedModel, JOLMoLMEvaluation
from launch_jolmo.cpt import build_cpt_models, build_cpt_model_evaluations


# Build SAM pretrained models with JOLMo
pretrained_models = ArtifactSet.from_product(
    cls=JOLMoPretrainedModel,
    params={
        'optimizer': ['sam'],
        'pt_lr': [-1],  # Use automatic LR from lookup table
        'train_tokens': [3],  # In billions
        'weight_decay': [0.1],
        'sam_rho': [0.05],  # SAM perturbation radius
        'batch_size': [512],
        'scheduler_name': ['cosine_with_warmup'],
        'scheduler_alpha_f': [0.1],
        'model_size': ['150m'],
        'pretrain_dataset': 'dclm',
        'max_sequence_length': [2048],
        'pretrain_gpus': [8],
    }
)

# Evaluations for SAM models
model_evaluations = pretrained_models.map(lambda model: JOLMoLMEvaluation(model=model))

# CPT stages for SAM models
cpt_models = build_cpt_models(pretrained_models)
cpt_model_evaluations = build_cpt_model_evaluations(cpt_models)


# Setup command for the executor
setup_command = ' && '.join([
    'source ~/miniconda3/etc/profile.d/conda.sh',
    'conda activate myenv313'
])

# Create executor
executor = SlurmExecutor(
    setup_command=setup_command,
)


# Stage SAM pretraining and evaluations
executor.stage('pretrain', pretrained_models)
executor.stage('pretrain_eval', model_evaluations)

# Stage CPT and its evaluations
executor.stage('cpt', cpt_models)
executor.stage('cpt_eval', cpt_model_evaluations)


if __name__ == '__main__':
    executor.auto_cli()
