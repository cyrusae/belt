"""One generic Modal app that serves an open-weight model with vLLM (OpenAI-compatible API).

One deployment per model. Settings come from environment variables, read when you
run `modal deploy` (they are also baked into the container image):

  MODEL_ID        required, e.g. Qwen/Qwen2.5-7B-Instruct
  MODEL_REVISION  required, the exact HF commit sha of the weights (never a branch name)
  GPU             optional, default L4 (fine for models up to ~8B in bf16)
  MAX_MODEL_LEN   optional, default 4096
  REASONING_PARSER optional, e.g. qwen3. Passed as `vllm serve --reasoning-parser <name>` so a
                  thinking model's reasoning comes back in message.reasoning, not inline
                  <think> tags in the answer. See docs/MODAL.md for per-model values.

Deploy:   MODEL_ID=... MODEL_REVISION=... uv run --env-file .env modal deploy modal_apps/vllm_server.py
Stop:     uv run --env-file .env modal app stop <app name>
See docs/MODAL.md.
"""

from __future__ import annotations

import os
import re
import subprocess

import modal

VLLM_VERSION = "0.33.0"  # pinned on purpose; bump deliberately and record it in STATUS.md
PORT = 8000
MODEL_ID = os.environ.get("MODEL_ID", "")
MODEL_REVISION = os.environ.get("MODEL_REVISION", "")
GPU = os.environ.get("GPU", "L4")
MAX_MODEL_LEN = os.environ.get("MAX_MODEL_LEN", "4096")
REASONING_PARSER = os.environ.get("REASONING_PARSER", "")
SCALEDOWN_S = int(os.environ.get("SCALEDOWN_S", "180"))  # idle time before the GPU is released


def app_name_for(model_id: str) -> str:
    """vllm-<model slug>, e.g. Qwen/Qwen2.5-7B-Instruct -> vllm-qwen-qwen2-5-7b-instruct."""
    slug = re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")
    return f"vllm-{slug}"[:60].rstrip("-")


if not MODEL_ID or not re.fullmatch(r"[0-9a-f]{40}", MODEL_REVISION):
    raise SystemExit(
        "Set MODEL_ID and MODEL_REVISION (a full 40-character commit sha, not a branch name)."
    )

app = modal.App(app_name_for(MODEL_ID))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env(
        {
            "HF_HOME": "/models/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",  # FlashInfer's sampler needs nvcc, absent in this image
            "MODEL_ID": MODEL_ID,
            "MODEL_REVISION": MODEL_REVISION,
            "GPU": GPU,
            "MAX_MODEL_LEN": MAX_MODEL_LEN,
            "REASONING_PARSER": REASONING_PARSER,
        }
    )
)
weights = modal.Volume.from_name("harness-hf-weights", create_if_missing=True)
secrets = [
    modal.Secret.from_name("harness-vllm-api-key"),  # holds MODAL_VLLM_API_KEY
    modal.Secret.from_name("harness-hf-token"),  # holds HF_TOKEN (gated models such as Gemma)
]


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": weights},
    secrets=secrets,
    scaledown_window=SCALEDOWN_S,
    max_containers=1,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(PORT, startup_timeout=15 * 60)
def serve() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, revision=MODEL_REVISION)  # no-op once cached in the volume
    weights.commit()
    cmd = [
        "vllm", "serve", MODEL_ID,
        "--revision", MODEL_REVISION,
        "--served-model-name", MODEL_ID,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["MODAL_VLLM_API_KEY"],
        "--dtype", "bfloat16",
        "--max-model-len", MAX_MODEL_LEN,
        "--uvicorn-log-level", "warning",
    ]  # fmt: skip
    if REASONING_PARSER:  # vLLM 0.33 needs only this flag (no separate --enable-reasoning)
        cmd += ["--reasoning-parser", REASONING_PARSER]
    subprocess.Popen(cmd)  # web_server waits for the port to open
