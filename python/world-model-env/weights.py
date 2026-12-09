"""Where the world model's files are, each at a pinned revision.

The checkpoint (13.5 GB) and the Wan2.2 VAE (2.8 GB) are read from the checkpoint store, mounted at
/rlmesh/checkpoints. On RLMesh Managed the platform fills it from rlmesh.toml's inputArtifacts; for
a local run, download them into a directory and mount it there:

    python weights.py checkpoints ~/rlmesh-checkpoints

The processor files (35 MB) are baked into the image when it is built:

    python weights.py processor
"""

import os
import sys
from pathlib import Path

STORE = Path(os.environ.get("WORLD_MODEL_STORE", "/rlmesh/checkpoints"))

# UniWAM's forward-dynamics run at its last iteration: a PyTorch distributed checkpoint and the
# config it was trained with.
CHECKPOINT_REPO = "jiachenjiang/uniwam-libero-checkpoints"
CHECKPOINT_REVISION = "1d073d9e6ea8728f90fa08159475067068253317"
RUN, ITERATION = "worldmodel_fd", "iter_000009000"
CHECKPOINT_FILES = [f"{RUN}/config.yaml", f"{RUN}/checkpoints/{ITERATION}/model/*"]

VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
VAE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
VAE_FILE = "Wan2.2_VAE.pth"

# The tokenizer and processor files. The checkpoint's config names this repo at `main`, which
# cosmos-framework would download when the model loads; the image holds a pinned copy instead.
PROCESSOR_REPO = "nvidia/Cosmos3-Edge"
PROCESSOR_REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"
# The files cosmos-framework takes for a processor.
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
    """Fail at start, naming every file that is not where the world model reads it."""
    missing = [str(path) for path in REQUIRED if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "world model files missing: " + ", ".join(missing) + ". RLMesh Managed downloads "
            "the checkpoint and the VAE from rlmesh.toml's inputArtifacts; for a local run, "
            "`python weights.py checkpoints DIR` downloads them and you mount DIR at "
            f"{STORE}. The processor files are baked in by the image build."
        )


def download_checkpoints(root):
    """The checkpoint and the VAE (16 GB), laid out as the store holds them."""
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
    """The processor files (35 MB), at build time."""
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
