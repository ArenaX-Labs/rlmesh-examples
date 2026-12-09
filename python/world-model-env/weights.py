"""The world model's files. The checkpoint and the VAE are rlmesh.toml's inputArtifacts.

python weights.py checkpoints DIR   # download both (16 GB), to mount at /rlmesh/checkpoints
python weights.py processor         # the processor files (35 MB), at image build
"""

import sys
import tomllib
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

STORE = Path("/rlmesh/checkpoints")
ARTIFACTS = {
    artifact["name"]: artifact
    for artifact in tomllib.loads(Path(__file__).with_name("rlmesh.toml").read_text())[
        "inputArtifacts"
    ]
}
RUN = Path(ARTIFACTS["uniwam-libero-checkpoints"]["targetPath"]) / "worldmodel_fd"
CONFIG = RUN / "config.yaml"
CHECKPOINT = RUN / "checkpoints/iter_000009000"
VAE = Path(ARTIFACTS["wan2-2-vae"]["targetPath"]) / "Wan2.2_VAE.pth"

# The checkpoint's config names this repo at `main`; the image holds this revision instead.
PROCESSOR_REPO = "nvidia/Cosmos3-Edge"
PROCESSOR_REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"
PROCESSOR_FILES = ["*.json", "*.jinja", "merges.txt", "vocab.json"]
PROCESSOR = Path("/app/processor")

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

    for artifact in ARTIFACTS.values():
        uri = urlsplit(artifact["uri"])
        snapshot_download(
            uri.path.strip("/"),
            revision=parse_qs(uri.query)["revision"][0],
            allow_patterns=artifact["include"],
            local_dir=Path(root).expanduser() / Path(artifact["targetPath"]).relative_to(STORE),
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
