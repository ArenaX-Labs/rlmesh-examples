"""Bake the first frame and state of a few LIBERO-10 demonstrations per task into starts.npz.

    python extract_starts.py starts.npz REVISION

Reads nvidia/LIBERO_LeRobot_v3 (LeRobot v3: parquet tables and MP4 shards) at the dataset commit
REVISION. It is the dataset the world model was trained on, so each episode starts from a frame it
has seen the like of.
"""

import sys

import av
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO = "nvidia/LIBERO_LeRobot_v3"
SUITE = "libero_10"
PER_TASK = 5
VIEWS = {"agentview": "observation.images.image", "wrist": "observation.images.wrist_image"}
# LIBERO's own task order, so libero_10/<i> names the same task as the simulator env does.
INSTRUCTIONS = [
    "put both the alphabet soup and the tomato sauce in the basket",
    "put both the cream cheese box and the butter in the basket",
    "turn on the stove and put the moka pot on it",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "pick up the book and place it in the back compartment of the caddy",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the alphabet soup and the cream cheese box in the basket",
    "put both moka pots on the stove",
    "put the yellow and white mug in the microwave and close it",
]


def frame_at(path, seconds):
    """The first decoded frame at or after `seconds`."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(seconds / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.time >= seconds - 1e-3:
                return frame.to_ndarray(format="rgb24")
    raise ValueError(f"no frame at {seconds}s in {path}")


def main(out, revision):
    root = snapshot_download(
        REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=[f"{SUITE}/meta/*", f"{SUITE}/meta/**"],
    )
    episodes = pq.read_table(f"{root}/{SUITE}/meta/episodes").to_pylist()
    # LeRobot stores each task string as the table's pandas index.
    tasks = pq.read_table(f"{root}/{SUITE}/meta/tasks.parquet").to_pydict()["__index_level_0__"]
    assert sorted(tasks) == sorted(INSTRUCTIONS), tasks

    chosen, per_task = [], {}
    for episode in sorted(episodes, key=lambda e: e["episode_index"]):
        task = INSTRUCTIONS.index(episode["tasks"][0])
        if per_task.get(task, 0) < PER_TASK:
            per_task[task] = per_task.get(task, 0) + 1
            chosen.append((task, episode))

    files = {
        f"{SUITE}/data/chunk-{e['data/chunk_index']:03d}/file-{e['data/file_index']:03d}.parquet"
        for _, e in chosen
    }
    for view in VIEWS.values():
        files |= {
            f"{SUITE}/videos/{view}/chunk-{e[f'videos/{view}/chunk_index']:03d}/file-{e[f'videos/{view}/file_index']:03d}.mp4"
            for _, e in chosen
        }
    root = snapshot_download(
        REPO, repo_type="dataset", revision=revision, allow_patterns=sorted(files)
    )

    states = {}
    for name in {f for f in files if f.endswith(".parquet")}:
        table = pq.read_table(f"{root}/{name}", columns=["index", "observation.state"]).to_pydict()
        states.update(zip(table["index"], table["observation.state"]))

    out_arrays = {"task_index": [], "state": [], "agentview": [], "wrist": []}
    for task, episode in chosen:
        out_arrays["task_index"].append(task)
        out_arrays["state"].append(states[episode["dataset_from_index"]])
        for key, view in VIEWS.items():
            shard = (
                f"{root}/{SUITE}/videos/{view}/chunk-{episode[f'videos/{view}/chunk_index']:03d}"
                f"/file-{episode[f'videos/{view}/file_index']:03d}.mp4"
            )
            out_arrays[key].append(frame_at(shard, episode[f"videos/{view}/from_timestamp"]))
    np.savez_compressed(
        out,
        instructions=np.array(INSTRUCTIONS),
        **{key: np.array(value) for key, value in out_arrays.items()},
    )
    print(f"{out}: {len(chosen)} starts over {len(per_task)} tasks")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
