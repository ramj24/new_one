#!/bin/bash
#SBATCH --job-name=star_hard_wd0p20
#SBATCH --account=pi_mccallum_umass_edu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g|h100|h200_nvl
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch4/workspace/rjagalamari_umass_edu-block-diffusion/Diffusion/logs/slurm-star-hard-wd0p20-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80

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

  echo "========================================"
  echo "Job ID: $SLURM_JOB_ID"
  echo "Node: $(hostname)"
  echo "Project: $PROJECT_DIR"
  echo "Environment: $CONDA_PREFIX"
  echo "Started: $(date)"
  echo "========================================"

  nvidia-smi
  which python
  which xlm

  srun xlm \
    job_type=train \
    job_name=bs4_eps_clipping_star_hard_dropout_0p3_wd_0p20_unity_20260803 \
    experiment=star_hard_bd3_block_diffusion_wd0p20 \
    monitored_metric=val/lm/accumulated_loss \
    prompt_size=116 \
    target_size=24 \
    block_size=4 \
    model.config.model.dropout=0.3 \
    model.config.algo.dropout=0.3 \
    model.config.sampling.confidence_decoding=true \
    resume_from_checkpoint=false \
    num_dataloader_workers=2 \
    num_dataset_workers=2

  echo "========================================"
  echo "Training finished: $(date)"
  echo "========================================"
