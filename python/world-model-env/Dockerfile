# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04@sha256:24c8e3581ea6330038b0d374920721983312627f8adbfcf390bdb4b399d280ed
# The uv that cosmos-framework's lock file was written with.
COPY --from=ghcr.io/astral-sh/uv:0.12.2@sha256:069a51314a7bb6031777a9273205fe1b0b19e914ef418207d1338b268df641dd /uv /bin/

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates ffmpeg git \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The last cosmos-framework release that reads UniWAM's config.yaml.
ARG COSMOS_FRAMEWORK_COMMIT=96303bb0bdd14d9efa18f24d8ef98c7a0bfb8412
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/uv-python
WORKDIR /opt/cosmos-framework
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    git init -q && git remote add origin https://github.com/NVIDIA/cosmos-framework.git \
    && git fetch -q --depth 1 origin "$COSMOS_FRAMEWORK_COMMIT" && git checkout -q FETCH_HEAD \
    && uv python install \
    && uv sync --locked --no-editable --all-extras --group cu128-train
ENV PATH="/opt/cosmos-framework/.venv/bin:$PATH" \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

WORKDIR /app
ARG DATASET_REVISION=e5907374380b8f96511957e6ba5582be52a1e179
COPY extract_starts.py ./
RUN python extract_starts.py /app/starts.npz "$DATASET_REVISION" && rm -rf /root/.cache/huggingface

ARG RLMESH_VERSION=0.2.0a5
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv pip install --python /opt/cosmos-framework/.venv/bin/python "rlmesh[numpy]==${RLMESH_VERSION}"

COPY weights.py rlmesh.toml ./
RUN HF_HUB_DISABLE_PROGRESS_BARS=1 python weights.py processor && rm -rf /root/.cache/huggingface

COPY world_model_env.py cosmos_world_model.py ./
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    RLMESH_READY_FILE=/tmp/rlmesh-ready.json
# Lanes share the one loaded world model.
ENV RLMESH_LANE_MODE=thread
EXPOSE 7447
HEALTHCHECK --interval=5s --start-period=900s CMD test -f /tmp/rlmesh-ready.json
CMD ["python", "-m", "rlmesh.serve", "--env", "world_model_env:WorldModelLibero"]
