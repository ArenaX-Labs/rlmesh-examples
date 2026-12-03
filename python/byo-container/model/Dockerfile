# A bring-your-own model container: serves a policy on an RLMesh session.
# Build it, then drive it against any RLMesh env with SandboxModel:
#
#   docker build -t my-model:latest python/byo-container/model
#   docker build -t my-model:latest python/byo-container/model --label \
#     "$(docker run --rm --entrypoint rlmesh my-model:latest describe entrypoint:MyPolicy --label)"
#
#   import rlmesh
#   rlmesh.SandboxModel("image://my-model:latest").run(env, episodes=1)
#
# RLMesh Managed runs the same tag. The container is driven by its own baked
# config: SandboxModel(image://...) injects no bootstrap payload.
FROM python:3.11-slim

# Pin rlmesh to the build your host runs against (the handshake checks
# compatibility). Add your policy's framework + weights handling here.
ARG RLMESH_VERSION=0.2.0a4
RUN pip install --no-cache-dir "rlmesh==${RLMESH_VERSION}" "gymnasium" "numpy"

WORKDIR /app
COPY entrypoint.py .

# A session host listens on one port, which every traffic class dials.
EXPOSE 7447
# Written once the model answers, removed when it stops.
ENV RLMESH_READY_FILE=/tmp/rlmesh-ready.json
HEALTHCHECK --interval=2s --start-period=300s CMD test -f /tmp/rlmesh-ready.json
# Or skip entrypoint.py and serve the recipe directly:
#   ENTRYPOINT ["python", "-m", "rlmesh.serve", "entrypoint:MyPolicy"]
ENTRYPOINT ["python", "entrypoint.py"]
