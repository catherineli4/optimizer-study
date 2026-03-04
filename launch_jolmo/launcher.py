# ---------------------------------------------------------------------------
# Project and imports
# ---------------------------------------------------------------------------

from experiments import Project, SlurmExecutor

Project.init("60m-muonxadamw")

from launch_jolmo.pretraining_matrix import (
    pretrain_adamw_models,
    pretrain_muon_models,
)


# ---------------------------------------------------------------------------
# Cluster setup
# ---------------------------------------------------------------------------

if Project.config.cluster == "orchard":
    setup_command = "; ".join(
        [
            "source /home/jspringe/.bashrc",
            "source /home/jspringe/.secrets",
            "source /home/jspringe/env/train/bin/activate",
        ]
    )
elif Project.config.cluster == "babel":
    setup_command = "; ".join(
        [
            "source ~/miniconda3/etc/profile.d/conda.sh",
            "conda activate optim-study",
        ]
    )
else:
    raise ValueError(f"Unknown cluster: {Project.config.cluster}")


# ---------------------------------------------------------------------------
# Stage registration
# ---------------------------------------------------------------------------

executor = SlurmExecutor(setup_command=setup_command)

executor.stage("pretrain", pretrain_adamw_models + pretrain_muon_models)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    executor.auto_cli()
