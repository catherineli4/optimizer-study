"""CPT artifacts for JOLMo pretraining experiments."""

from experiments import ArtifactSet
from launch.artifacts import CPTModel, ModelEvaluation


def build_cpt_models(pretrained_models: ArtifactSet) -> ArtifactSet:
    """Build CPT models from pretrained models."""
    return pretrained_models.map_flatten(
        lambda pretrained_model: ArtifactSet.from_product(
            cls=JOLMoCPTModel,
            params=dict(
                train_tokens=[10],  # in Million
                pretrained_model=pretrained_model,
                cpt_dataset=['tulu'],
                optimizer='adamw',
                learning_rate=[1e-4, 4e-4, 1e-3],
                weight_decay=[0],
                batch_size=64,
                scheduler_name='cosine_with_warmup',
                scheduler_alpha_f=0.1,
                cpt_gpus=2
            )
        )
    )


def build_cpt_model_evaluations(cpt_models: ArtifactSet) -> ArtifactSet:
    """Build evaluations for CPT models."""
    return cpt_models.map(lambda model: JOLMoLMEvaluation(model=model))

