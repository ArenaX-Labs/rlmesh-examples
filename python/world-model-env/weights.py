"""The world model's files, each at a pinned revision.

python weights.py checkpoints DIR   # the checkpoint and the VAE (16 GB), to mount at the store
python weights.py processor         # the processor files (35 MB), at image build
"""

import os
import sys
from pathlib import Path

STORE = Path(os.environ.get("WORLD_MODEL_STORE", "/rlmesh/checkpoints"))

CHECKPOINT_REPO = "jiachenjiang/uniwam-libero-checkpoints"
CHECKPOINT_REVISION = "1d073d9e6ea8728f90fa08159475067068253317"
RUN, ITERATION = "worldmodel_fd", "iter_000009000"
CHECKPOINT_FILES = [f"{RUN}/config.yaml", f"{RUN}/checkpoints/{ITERATION}/model/*"]

VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
VAE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
VAE_FILE = "Wan2.2_VAE.pth"

# The checkpoint's config names this repo at `main`; the image holds this revision instead.
PROCESSOR_REPO = "nvidia/Cosmos3-Edge"
PROCESSOR_REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"
PROCESSOR_FILES = ["*.json", "*.jinja", "merges.txt", "vocab.json"]
PROCESSOR = Path("/app/processor")

CONFIG = STORE / CHECKPOINT_REPO / RUN / "config.yaml"
CHECKPOINT = STORE / CHECKPOINT_REPO / RUN / "checkpoints" / ITERATION
VAE = STORE / VAE_REPO / VAE_FILE
REQUIRED = [
    CONFIG,
    CHECKPOINT / "model/.metadata",
    *(CHECKPOINT / f"model/__{rank}_0.distcp" for rank in range(4)),
    VAE,
    PROCESSOR / "tokenizer_config.json",
]


def check():
    missing = [str(path) for path in REQUIRED if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "world model files missing: " + ", ".join(missing) + ". RLMesh Managed downloads "
            "the checkpoint and the VAE from rlmesh.toml's inputArtifacts; for a local run, "
            "`python weights.py checkpoints DIR` downloads them and you mount DIR at "
            f"{STORE}. The processor files are baked in by the image build."
        )


def download_checkpoints(root):
    from huggingface_hub import snapshot_download

    root = Path(root).expanduser()
    snapshot_download(
        CHECKPOINT_REPO,
        revision=CHECKPOINT_REVISION,
        allow_patterns=CHECKPOINT_FILES,
        local_dir=root / CHECKPOINT_REPO,
    )
    snapshot_download(
        VAE_REPO, revision=VAE_REVISION, allow_patterns=[VAE_FILE], local_dir=root / VAE_REPO
    )


def download_processor():
    from huggingface_hub import snapshot_download

    snapshot_download(
        PROCESSOR_REPO,
        revision=PROCESSOR_REVISION,
        allow_patterns=PROCESSOR_FILES,
        local_dir=PROCESSOR,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["processor"]:
        download_processor()
    elif sys.argv[1:2] == ["checkpoints"] and len(sys.argv) == 3:
        download_checkpoints(sys.argv[2])
    else:
        sys.exit(__doc__)
