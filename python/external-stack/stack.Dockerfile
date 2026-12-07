# Start from your stack's own image instead, if it has Python 3.10 or newer.
FROM python:3.11-slim
ARG RLMESH_VERSION=0.2.0a5
RUN pip install --no-cache-dir "rlmesh[numpy]==${RLMESH_VERSION}"

WORKDIR /app
COPY stack.py bridge.py ./

EXPOSE 7447
CMD ["python", "-m", "rlmesh.serve", "bridge:Bridge"]
