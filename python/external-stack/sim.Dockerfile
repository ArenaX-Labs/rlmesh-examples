FROM python:3.11-slim
ARG RLMESH_VERSION=0.2.0a4
RUN pip install --no-cache-dir "rlmesh[gymnasium,numpy]==${RLMESH_VERSION}"

WORKDIR /app
COPY sim.py .

EXPOSE 7447
CMD ["python", "-m", "rlmesh.serve", "--env", "sim:TrackerEnv"]
