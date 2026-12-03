# A bring-your-own env container: hosts an RLMesh session and serves a
# Gymnasium env in it. Build it, then run it as a sandbox (locally) or hand
# the tag to RLMesh Managed.
#
#   docker build -t my-env:latest python/byo-container/env
#   docker build -t my-env:latest python/byo-container/env --label \
#     "$(docker run --rm --entrypoint rlmesh my-env:latest describe entrypoint:MyEnv --label)"
#   python -c "import rlmesh; e=rlmesh.SandboxEnv('image://my-env:latest'); print(e.reset())"
FROM python:3.11-slim

# Pin rlmesh to the build your host runs against. Add your env's own
# dependencies here too.
ARG RLMESH_VERSION=0.2.0a4
RUN pip install --no-cache-dir "rlmesh==${RLMESH_VERSION}" "gymnasium"

WORKDIR /app
COPY entrypoint.py .

# A session host listens on one port, which every traffic class dials.
EXPOSE 7447
# Written once the env answers, removed when it stops.
ENV RLMESH_READY_FILE=/tmp/rlmesh-ready.json
HEALTHCHECK --interval=2s --start-period=120s CMD test -f /tmp/rlmesh-ready.json
# Or skip entrypoint.py and serve the recipe directly:
#   ENTRYPOINT ["python", "-m", "rlmesh.serve", "--env", "entrypoint:MyEnv"]
ENTRYPOINT ["python", "entrypoint.py"]
