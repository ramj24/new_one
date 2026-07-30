import os
import shutil
import shlex
import subprocess
from pathlib import Path

import modal


APP_NAME = "bd3-block-diffusion-xlm"
REMOTE_ROOT = Path("/root/New_block_diffusion_version")
REMOTE_DATA = Path("/root/data")
REMOTE_LOGS = Path("/root/logs")
FULL_TRAINING_JOB_NAME = "bs4_eps_clipping_star_easy_dropout_0p3_wd_0p10_fresh_20260729"

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name("bd3-block-diffusion-data", create_if_missing=True)
logs_volume = modal.Volume.from_name("bd3-block-diffusion-logs", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb-secret")

repo_root = Path(__file__).resolve().parents[1]
local_modal_cli = Path("/Users/ramcharanjagalamari/Desktop/papers/XLLM-git-repo/Block_diffusion/.venv_block_diffusion/bin/modal")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "xlm-core==0.3.1",
        "einops==0.8.2",
        "datasets==3.6.0",
        "transformers==4.57.1",
        "lightning==2.5.2",
        "torchmetrics==1.9.0",
        "torchdata==0.11.0",
        "jaxtyping==0.3.11",
        "hydra-core==1.3.3",
        "hydra-colorlog==1.2.0",
        "hydra-joblib-launcher==1.2.0",
        "hydra-submitit-launcher==1.2.0",
        "wandb==0.27.2",
    )
    .add_local_dir(
        repo_root,
        REMOTE_ROOT,
        ignore=[
            ".git",
            "logs",
            "data",
            "cache",
            "__pycache__",
            "*.pyc",
            ".DS_Store",
            "*.ckpt",
        ],
    )
)


def _run_xlm(overrides: list[str]) -> None:
    env = os.environ.copy()
    env.update(
        {
            "PROJECT_ROOT": str(REMOTE_ROOT),
            "DATA_DIR": str(REMOTE_DATA),
            "LOG_DIR": str(REMOTE_LOGS),
            "HYDRA_FULL_ERROR": "1",
        }
    )
    cmd = ["xlm", *overrides]
    print("Running:", " ".join(shlex.quote(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=REMOTE_ROOT, env=env, check=True)


def _backup_logs(job_name: str) -> None:
    source = REMOTE_ROOT / "logs" / job_name
    destination = REMOTE_LOGS / job_name
    if not source.exists():
        print(f"No logs found at {source}", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Backing up {source} to {destination}", flush=True)
    shutil.copytree(source, destination, dirs_exist_ok=True)


def _sync_logs_local(remote_rel_path: str) -> None:
    modal_cli = shutil.which("modal")
    if modal_cli is None and local_modal_cli.exists():
        modal_cli = str(local_modal_cli)
    if modal_cli is None:
        print("Could not find modal CLI for local sync", flush=True)
        return

    local_dest = repo_root / "logs" / remote_rel_path
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    if local_dest.exists():
        if local_dest.is_dir():
            shutil.rmtree(local_dest)
        else:
            local_dest.unlink()

    cmd = [
        modal_cli,
        "volume",
        "get",
        "--force",
        "bd3-block-diffusion-logs",
        remote_rel_path,
        str(local_dest),
    ]
    print("Syncing Modal volume:", " ".join(shlex.quote(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=repo_root, check=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 6,
    secrets=[wandb_secret],
    volumes={
        str(REMOTE_DATA): data_volume,
        str(REMOTE_LOGS): logs_volume,
    },
)
def train_debug() -> None:
    job_name = "bd3_bs4_epsclip_0p45_1p0_debug"
    try:
        _run_xlm(
            [
                "job_type=train",
                f"job_name={job_name}",
                "experiment=star_easy_bd3_block_diffusion",
                "monitored_metric=val/lm/accumulated_loss",
                "debug=overfit",
                "prompt_size=28",
                "target_size=12",
                "block_size=4",
                "trainer.max_steps=1000",
                "trainer.val_check_interval=100",
                "per_device_batch_size=4",
                "global_batch_size=4",
                "per_device_val_batch_size=4",
                "num_dataloader_workers=2",
                "num_dataset_workers=2",
            ]
        )
    finally:
        _backup_logs(job_name)
        logs_volume.commit()


@app.function(
    image=image,
    gpu="H100",
    timeout=60 * 60 * 24,
    secrets=[wandb_secret],
    volumes={
        str(REMOTE_DATA): data_volume,
        str(REMOTE_LOGS): logs_volume,
    },
)
def train_full() -> None:
    try:
        _run_xlm(
            [
                "job_type=train",
                f"job_name={FULL_TRAINING_JOB_NAME}",
                "experiment=star_easy_bd3_block_diffusion",
                "monitored_metric=val/lm/accumulated_loss",
                "prompt_size=28",
                "target_size=12",
                "block_size=4",
                "model.config.model.dropout=0.3",
                "optimizer.weight_decay=0.1",
                "model.config.sampling.confidence_decoding=false",
                "resume_from_checkpoint=false",
                "num_dataloader_workers=2",
                "num_dataset_workers=2",
            ]
        )
    finally:
        _backup_logs(FULL_TRAINING_JOB_NAME)
        logs_volume.commit()


@app.function(
    image=image,
    gpu="A100",
    timeout=60 * 60 * 6,
    secrets=[wandb_secret],
    volumes={
        str(REMOTE_DATA): data_volume,
        str(REMOTE_LOGS): logs_volume,
    },
)
def eval_checkpoint(ckpt_path: str, job_name: str = "bd3_bs4_epsclip_0p45_1p0_eval") -> None:
    escaped_ckpt_path = ckpt_path.replace("=", "\\=")
    try:
        _run_xlm(
            [
                "job_type=eval",
                f"job_name={job_name}",
                "experiment=star_easy_bd3_block_diffusion_inference",
                f"eval.ckpt_path={escaped_ckpt_path}",
            ]
        )
    finally:
        _backup_logs(job_name)
        logs_volume.commit()


@app.local_entrypoint()
def main(
    mode: str = "debug",
    ckpt_path: str = "",
    job_name: str = "",
) -> None:
    if mode == "debug":
        train_debug.remote()
        _sync_logs_local("bd3_bs4_epsclip_0p45_1p0_debug")
    elif mode == "full":
        function_call = train_full.spawn()
        print(
            f"Spawned detached full-training call: {function_call.object_id}",
            flush=True,
        )
        print(
            "Logs will be backed up to the Modal volume when training exits.",
            flush=True,
        )
    elif mode == "eval":
        if not ckpt_path:
            raise ValueError("ckpt_path is required when mode=eval")
        eval_checkpoint.remote(ckpt_path, job_name or "bd3_bs4_epsclip_0p45_1p0_eval")
    else:
        raise ValueError("mode must be 'debug', 'full', or 'eval'")
