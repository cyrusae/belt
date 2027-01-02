"""A vLLM server for a base OLMo on Modal, for belt to send to.

belt does not start, stop or pay for this. A person deploys it, registers its address
with belt (`python -m belt.endpoints add`), and stops it when done:

    modal deploy examples/modal/olmo_3_32b_vllm.py     # prints the address
    modal app stop belt-olmo-3-32b                     # when finished

Everything that decides what answers is pinned here and has to match the belt setup:

    {"api_provider": "modal_vllm", "model": "allenai/Olmo-3-1125-32B", "precision": "bf16",
     "backend": "vllm 0.36.0", "weights_revision": "c2b61dae89a1ad10e4ad5653d0e46b590902607b"}

It is a base model: send it a bare `prompt`, not `messages`.

It sleeps after ten idle minutes and costs nothing then. Waking takes about three minutes
while the weights load (about seven the very first time, while they download). Until it
is awake Modal answers a waiting call with a redirect after 150 seconds, which belt does
not follow, and belt's own check of the server waits 20 seconds. So wake it first, and
start the lot once this answers with the model's name:

    curl -H "Authorization: Bearer $KEY" https://<address>/v1/models

First tried 2026-12-30: vLLM 0.36.0 runs this model through its Transformers path on one
H200, and the completions answers carry log probabilities and token ids as belt reads them.

Needs two things in the Modal account, made once:

    modal secret create belt-olmo-vllm-key VLLM_API_KEY=<a long random key>
    (the volume is made on first deploy)
"""

import subprocess

import modal

MODEL = "allenai/Olmo-3-1125-32B"
REVISION = "c2b61dae89a1ad10e4ad5653d0e46b590902607b"
VLLM = "0.36.0"
PORT = 8000
MINUTES = 60

image = (
    # vLLM's own image, so the version is exactly the released one. Modal needs a Python
    # of its own beside it; the server still runs on the image's.
    modal.Image.from_registry(f"vllm/vllm-openai:v{VLLM}", add_python="3.12")
    .entrypoint([])
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
weights = modal.Volume.from_name("belt-hf-cache", create_if_missing=True)
app = modal.App("belt-olmo-3-32b")


@app.function(
    image=image,
    # 64.5 GB of weights at bf16. An 80 GB card holds them with little to spare, and this
    # model runs through vLLM's general Transformers path, whose appetite nobody has
    # measured for us; the larger card is the safe first choice.
    gpu="H200",
    volumes={"/root/.cache/huggingface": weights},
    secrets=[modal.Secret.from_name("belt-olmo-vllm-key")],  # VLLM_API_KEY, read by vLLM
    max_containers=1,  # never more than one GPU, whatever arrives
    scaledown_window=10 * MINUTES,
    timeout=20 * MINUTES,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=40 * MINUTES)
def serve():
    subprocess.Popen([
        "vllm", "serve", MODEL,
        "--revision", REVISION,
        "--served-model-name", MODEL,
        "--dtype", "bfloat16",
        # The model takes 65,536 tokens; a shorter window leaves the card's memory for
        # running many requests at once. Raise it for long prompts.
        "--max-model-len", "8192",
        "--host", "0.0.0.0",
        "--port", str(PORT),
    ])  # fmt: skip
