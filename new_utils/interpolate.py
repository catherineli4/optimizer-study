#!/usr/bin/env python3
"""
Script to interpolate between two model weights and save to GCS.

Takes two models from GCS buckets, interpolates parameters using:
    theta * model1 + (1-theta) * model2
and saves the interpolated model back to GCS.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def download_from_gcs(gcs_path: str, local_path: str) -> None:
    """Download a file from GCS to local path."""
    subprocess.check_call(["gsutil", "-m", "cp", gcs_path, local_path])


def upload_to_gcs(local_path: str, gcs_path: str) -> None:
    """Upload a local file to GCS."""
    subprocess.check_call(["gsutil", "-m", "cp", local_path, gcs_path])


def rsync_from_gcs(gcs_source: str, local_dest: str) -> None:
    """Rsync a directory from GCS to local path."""
    subprocess.check_call(["gsutil", "-m", "rsync", "-r", gcs_source, local_dest])


def rsync_to_gcs(local_source: str, gcs_dest: str) -> None:
    """Rsync a directory from local to GCS."""
    subprocess.check_call(["gsutil", "-m", "rsync", "-r", local_source, gcs_dest])


def copy_gcs_directory(gcs_source: str, gcs_dest: str) -> None:
    """Copy a directory from one GCS location to another."""
    # Use rsync to copy directory contents
    # First ensure destination exists by creating a dummy file, then remove it
    # Actually, rsync will create the directory if needed
    subprocess.check_call(["gsutil", "-m", "rsync", "-r", gcs_source + "/", gcs_dest + "/"])


def interpolate_state_dicts(state_dict1: dict, state_dict2: dict, theta: float) -> dict:
    """
    Interpolate between two state dictionaries:
        result = theta * state_dict1 + (1 - theta) * state_dict2

    Args:
        state_dict1: First model state_dict
        state_dict2: Second model state_dict
        theta: Interpolation parameter in [0, 1]
    
    Returns:
        Interpolated state dictionary
    """
    assert 0.0 <= theta <= 1.0, f"theta must be in [0, 1], got {theta}"
    
    # Check that both state dicts have the same keys
    keys1 = set(state_dict1.keys())
    keys2 = set(state_dict2.keys())
    if keys1 != keys2:
        missing_in_2 = keys1 - keys2
        missing_in_1 = keys2 - keys1
        error_msg = "State dicts have different keys!"
        if missing_in_2:
            error_msg += f"\n  Keys in model1 but not model2: {missing_in_2}"
        if missing_in_1:
            error_msg += f"\n  Keys in model2 but not model1: {missing_in_1}"
        raise ValueError(error_msg)

    interpolated_state = {}

    for name in state_dict1.keys():
        W1 = state_dict1[name]
        W2 = state_dict2[name]
        
        # Only interpolate float parameters
        if W1.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            # For non-float tensors (e.g., int indices), use model1's values
            interpolated_state[name] = W1
            continue
        
        # Check that shapes match
        if W1.shape != W2.shape:
            raise ValueError(f"Shape mismatch for parameter {name}: {W1.shape} vs {W2.shape}")
        
        # Interpolate: theta * W1 + (1 - theta) * W2
        interpolated_state[name] = theta * W1 + (1 - theta) * W2

    return interpolated_state


def load_model_from_gcs(gcs_path: str, device: str = "cpu") -> dict:
    """
    Load a PyTorch model state_dict from GCS.
    
    Args:
        gcs_path: GCS path to the model file (e.g., gs://bucket/path/model.pt)
        device: Device to load the model on
    
    Returns:
        Model state dictionary
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp_file:
        tmp_path = tmp_file.name
    
    try:
        print(f"📥 Downloading model from {gcs_path}...")
        download_from_gcs(gcs_path, tmp_path)
        
        print(f"📂 Loading model state dict...")
        state_dict = torch.load(tmp_path, map_location=device)
        
        # Handle different formats: state_dict might be wrapped in a dict
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        
        return state_dict
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def save_model_to_gcs(state_dict: dict, gcs_path: str) -> None:
    """
    Save a PyTorch model state_dict to GCS.
    
    Args:
        state_dict: Model state dictionary
        gcs_path: GCS path to save the model (e.g., gs://bucket/path/model_interpolated.pt)
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp_file:
        tmp_path = tmp_file.name
    
    try:
        print(f"💾 Saving interpolated model locally...")
        torch.save(state_dict, tmp_path)
        
        print(f"☁️ Uploading interpolated model to {gcs_path}...")
        upload_to_gcs(tmp_path, gcs_path)
        print(f"✅ Successfully uploaded interpolated model to {gcs_path}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_interpolated_model_name(model_name1: str, model_name2: str, theta: float) -> str:
    """
    Generate interpolated model name with theta suffix.
    
    Args:
        model_name1: First model name
        model_name2: Second model name
        theta: Interpolation parameter value
    
    Returns:
        Interpolated model name (e.g., "model1__model2_theta_0_50")
    """
    # Format theta value for directory name
    theta_str = f"{theta:.2f}".replace(".", "_")
    return f"{model_name1}__{model_name2}_theta_{theta_str}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Interpolate between two model weights and save to GCS"
    )
    parser.add_argument(
        "--gcs_dir",
        type=str,
        required=False,
        default=None,
        help="GCS directory path for both models (e.g., gs://bucket/path/to/models). If specified, overrides gcs_dir1 and gcs_dir2"
    )
    parser.add_argument(
        "--gcs_dir1",
        type=str,
        required=False,
        default=None,
        help="GCS directory path for model 1 (e.g., gs://bucket/path/to/models)"
    )
    parser.add_argument(
        "--gcs_dir2",
        type=str,
        required=False,
        default=None,
        help="GCS directory path for model 2 (e.g., gs://bucket/path/to/models)"
    )
    parser.add_argument(
        "--model_name1",
        type=str,
        required=True,
        help="First model name (directory name containing final-unsharded/model.pt)"
    )
    parser.add_argument(
        "--model_name2",
        type=str,
        required=True,
        help="Second model name (directory name containing final-unsharded/model.pt)"
    )
    parser.add_argument(
        "--theta",
        type=float,
        required=True,
        help="Interpolation parameter in [0, 1]: theta * model1 + (1-theta) * model2",
    )
    parser.add_argument(
        "--output_gcs_dir",
        type=str,
        required=True,
        help="GCS directory path for storing interpolated model",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Optional: Custom output model name (default: auto-generated from inputs)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to load model on (default: cpu)",
    )
    
    args = parser.parse_args()
    
    try:
        # Validate theta
        if not (0.0 <= args.theta <= 1.0):
            raise ValueError(f"theta must be in [0, 1], got {args.theta}")
        
        # Determine GCS directories
        if args.gcs_dir:
            # If gcs_dir is specified, use it for both models
            gcs_dir1 = args.gcs_dir
            gcs_dir2 = args.gcs_dir
        else:
            # Use separate directories
            if not args.gcs_dir1 or not args.gcs_dir2:
                raise ValueError("Either --gcs_dir or both --gcs_dir1 and --gcs_dir2 must be specified")
            gcs_dir1 = args.gcs_dir1
            gcs_dir2 = args.gcs_dir2
        
        # Construct paths for input models
        model1_checkpoint_dir = f"{gcs_dir1.rstrip('/')}/{args.model_name1}"
        model1_path = f"{model1_checkpoint_dir}/final-unsharded/model.pt"
        
        model2_checkpoint_dir = f"{gcs_dir2.rstrip('/')}/{args.model_name2}"
        model2_path = f"{model2_checkpoint_dir}/final-unsharded/model.pt"
        
        # Construct output path
        if args.output_name:
            interpolated_model_name = args.output_name
        else:
            interpolated_model_name = get_interpolated_model_name(
                args.model_name1, args.model_name2, args.theta
            )
        
        interpolated_checkpoint_dir = f"{args.output_gcs_dir.rstrip('/')}/{interpolated_model_name}"
        interpolated_model_path = f"{interpolated_checkpoint_dir}/final-unsharded/model.pt"
        
        print(f"📋 Model 1 checkpoint directory: {model1_checkpoint_dir}")
        print(f"📋 Model 1 path: {model1_path}")
        print(f"📋 Model 2 checkpoint directory: {model2_checkpoint_dir}")
        print(f"📋 Model 2 path: {model2_path}")
        print(f"📋 Interpolated checkpoint directory: {interpolated_checkpoint_dir}")
        print(f"📋 Interpolated model path: {interpolated_model_path}")
        print(f"📋 Interpolation: {args.theta} * model1 + {1-args.theta} * model2")
        
        # Step 1: Copy first model's checkpoint directory to new location
        # (This preserves config files, tokenizers, etc.)
        print(f"📦 Copying checkpoint directory from {model1_checkpoint_dir} to {interpolated_checkpoint_dir}...")
        copy_gcs_directory(model1_checkpoint_dir, interpolated_checkpoint_dir)
        print(f"✅ Checkpoint directory copied")
        
        # Step 2: Load both models
        print(f"📥 Loading model 1 from {model1_path}...")
        state_dict1 = load_model_from_gcs(model1_path, device=args.device)
        
        print(f"📥 Loading model 2 from {model2_path}...")
        state_dict2 = load_model_from_gcs(model2_path, device=args.device)
        
        # Step 3: Interpolate
        print(f"🔧 Interpolating parameters with theta={args.theta}...")
        interpolated_state_dict = interpolate_state_dicts(state_dict1, state_dict2, args.theta)
        
        # Step 4: Save interpolated model
        print(f"💾 Replacing model.pt in interpolated checkpoint...")
        save_model_to_gcs(interpolated_state_dict, interpolated_model_path)
        
        print("🎉 Done! Interpolated checkpoint created successfully.")
        return 0
    
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

