# A CUDA base marks the image as needing an NVIDIA GPU (driver for CUDA 12.8 or newer).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
# The uv the pinned cosmos-framework release builds with; others reject its lock file.
COPY --from=ghcr.io/astral-sh/uv:0.12.2 /uv /bin/

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates ffmpeg git \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# cosmos-framework at the 2026-09-20 release, the last before UniWAM's checkpoint: its config.yaml
# predates keys (radar_tokenizer) that later releases require. Installed from its lock file.
ARG COSMOS_FRAMEWORK_COMMIT=96303bb0bdd14d9efa18f24d8ef98c7a0bfb8412
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/uv-python
WORKDIR /opt/cosmos-framework
RUN git init -q && git remote add origin https://github.com/NVIDIA/cosmos-framework.git \
    && git fetch -q --depth 1 origin "$COSMOS_FRAMEWORK_COMMIT" && git checkout -q FETCH_HEAD \
    && uv python install \
    && uv sync --locked --no-editable --all-extras --group cu128-train \
    && rm -rf /root/.cache/uv
ENV PATH="/opt/cosmos-framework/.venv/bin:$PATH" \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
# Its own layer, so moving the pin does not redo the cosmos-framework install.
RUN uv pip install --python /opt/cosmos-framework/.venv/bin/python "rlmesh[numpy]==0.2.0a5" \
    && rm -rf /root/.cache/uv

WORKDIR /app
COPY extract_starts.py ./
RUN python extract_starts.py /app/starts.npz && rm -rf /root/.cache/huggingface

COPY world_model_env.py cosmos_world_model.py ./
# The gym id pairs this env with every model that declares it runs on `libero`.
LABEL dev.rlmesh.package='{"schemaVersion":1,"name":"world-model-libero","description":"LIBERO-10 with an action-conditioned world model in place of the simulator.","gymId":"libero"}'
ENV PYTHONUNBUFFERED=1 \
    RLMESH_READY_FILE=/tmp/rlmesh-ready.json
EXPOSE 7447
# The first session downloads ~16 GB of weights before it serves.
HEALTHCHECK --interval=5s --start-period=900s CMD test -f /tmp/rlmesh-ready.json
CMD ["python", "-m", "rlmesh.serve", "--env", "world_model_env:WorldModelLibero"]
