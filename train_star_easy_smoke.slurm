#!/bin/bash
#SBATCH --job-name=star_easy_smoke
#SBATCH --account=pi_mccallum_umass_edu
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --qos=short
#SBATCH --gpus=1
#SBATCH --constraint=l4|l40s|a100-80g|h100|h200_nvl
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch4/workspace/rjagalamari_umass_edu-block-diffusion/Diffusion/logs/slurm-star-easy-smoke-%j.out

  set -euo pipefail

  PROJECT_DIR="/scratch4/workspace/rjagalamari_umass_edu-block-diffusion/Diffusion/bs4_eps_clipping_star_easy_wd0p10/new_one"
  ENV_DIR="/scratch4/workspace/rjagalamari_umass_edu-block-diffusion/Diffusion/.venv_diffusion"
  UNITY_ROOT="/scratch4/workspace/rjagalamari_umass_edu-block-diffusion/Diffusion"

  module load conda/latest
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV_DIR"

  cd "$PROJECT_DIR"

  export PROJECT_ROOT="$PROJECT_DIR"
  export DATA_DIR="$UNITY_ROOT/data"
  export LOG_DIR="$UNITY_ROOT/logs"
  export HYDRA_FULL_ERROR=1
  export PYTHONUNBUFFERED=1

  mkdir -p "$DATA_DIR" "$LOG_DIR"

  echo "Job ID: $SLURM_JOB_ID"
  echo "Node: $(hostname)"
  echo "Started: $(date)"

  nvidia-smi
  which python
  which xlm

  srun xlm \
    job_type=train \
    job_name=bs4_eps_clipping_star_easy_wd0p10_smoke_20260731 \
    experiment=star_easy_bd3_block_diffusion \
    monitored_metric=val/lm/accumulated_loss \
    prompt_size=28 \
    target_size=12 \
    block_size=4 \
    model.config.model.dropout=0.3 \
    model.config.algo.dropout=0.3 \
    optimizer.weight_decay=0.1 \
    model.config.sampling.confidence_decoding=true \
    resume_from_checkpoint=false \
    per_device_batch_size=2 \
    global_batch_size=2 \
    per_device_val_batch_size=2 \
    trainer.max_steps=5 \
    trainer.val_check_interval=5 \
    trainer.num_sanity_val_steps=1 \
    trainer.limit_val_batches=1 \
    trainer.limit_test_batches=1 \
    num_dataloader_workers=2 \
    num_dataset_workers=2

  echo "Smoke test completed successfully: $(date)"
