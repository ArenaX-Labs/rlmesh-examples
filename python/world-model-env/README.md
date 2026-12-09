# World model as an env

A LIBERO-10 task with no simulator behind it: each episode starts from a real demonstration frame,
and an action-conditioned world model generates what the cameras see after every 16 actions. A VLA
that runs on [`libero`](../libero/) with delta actions runs on it unchanged. Here that is RLMesh
Managed's prebuilt SmolVLA.

The world model is the `worldmodel_fd` checkpoint of
[UniWAM](https://huggingface.co/jiachenjiang/uniwam-libero-checkpoints), a Cosmos3-Edge fine-tune on
LIBERO-10 that predicts 16 frames of both cameras from the first frame and 16 actions. It runs on
NVIDIA's [cosmos-framework](https://github.com/NVIDIA/cosmos-framework).

## Run it

Build and push the env image (the build bakes 50 start frames from
[`nvidia/LIBERO_LeRobot_v3`](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3)):

```bash
uv run --directory python/world-model-env rlmesh login
uv run --directory python/world-model-env rlmesh registry login     # prints your namespace
img=registry.rlmesh.dev/<namespace>/world-model-libero
# No attestations: they turn the push into an OCI index, which Managed does not take.
docker build --platform linux/amd64 --provenance=false --sbom=false -t world-model-build \
  python/world-model-env
# Stamp the describe label, or Managed starts the image as an rlmesh 0.1 server.
label=$(docker run --rm --platform linux/amd64 --entrypoint rlmesh world-model-build \
  describe world_model_env:WorldModelLibero --label)
echo "FROM world-model-build" | docker buildx build --platform linux/amd64 --provenance=false \
  --sbom=false --label "$label" --output "type=image,name=${img}:v1,oci-mediatypes=true" -
docker tag "${img}:v1" "${img}:latest"
docker push "${img}:v1" && docker push "${img}:latest"    # latest is what an untagged request runs
```

Once its probe passes, put your namespace in [`request.json`](request.json) and run SmolVLA on it:

```bash
uv run --directory python/world-model-env rlmesh eval submit request.json --wait
```

The request records three videos for each episode:

| Video              | Shows                                                             |
| ------------------ | ----------------------------------------------------------------- |
| `render`           | Every frame the world model generated, both cameras side by side. |
| `primary`, `wrist` | What the policy saw. The picture changes once every 16 steps.     |

`render` is the environment's `render()` frame. This environment has cameras, so a request records
`render` only when it names it in `record.video.raw`.

`taskId` picks the LIBERO-10 task (`libero_10/0` to `libero_10/9`, LIBERO's own order), and each
episode's trial index picks one of that task's five start frames.

## The RLMesh part

The env keeps LIBERO's observation keys and tags, so a model's adapter resolves exactly as it does
against the simulator. Only the images differ: the start frames are stored upright, so their tags
drop `upside_down` ([`world_model_env.py`](world_model_env.py)):

```python
class WorldModelLibero(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            "agentview_image": adapt.ImageTag(adapt.IMAGE_PRIMARY),
            "robot0_eye_in_hand_image": adapt.ImageTag(adapt.IMAGE_WRIST),
            ...
        },
        action=adapt.Action(...),  # LIBERO's OSC delta: position, axis-angle, gripper
    )
```

The image's package label names the gym id `libero`, so Managed pairs the environment with every
model that declares LIBERO. It takes the settings those models bind on `libero`:

| Setting                        | Here                                                                                    |
| ------------------------------ | --------------------------------------------------------------------------------------- |
| `max_episode_steps`            | Applied. A model's own LIBERO-10 budget replaces the default of 320.                    |
| `wait_steps`, `settle_gripper` | Accepted and unused. There is no physics to settle.                                     |
| `init_states`                  | Accepted and unused. Every episode starts from a demonstration frame.                   |
| `action_type`                  | `delta` only. With a model that binds `abs`, the run fails when the environment starts. |

`step()` collects actions and calls the world model once per 16, the chunk it was trained on:

```python
def step(self, action):
    self.pending.append(action)
    ...
    if len(self.pending) == CHUNK:
        agentview, wrist = self.predict(*self.frames, to_world_model_actions(self.pending), ...)
        self.frames = (agentview[-1], wrist[-1])
        self.pending = []
    return self._obs(), 0.0, False, self.steps >= self.max_steps, {}
```

`maxActionChunk: 16` in the request makes the policy re-plan on the same beat, so it only looks at
frames the world model has just generated. [`cosmos_world_model.py`](cosmos_world_model.py) builds
the forward-dynamics batch: both cameras side by side, the 7-D LIBERO actions as the 10-D
`[dpos, rot6d, gripper]` the checkpoint was trained on, normalized with its quantiles.

## Batching

Set `WORLD_MODEL_LANES` to serve N episodes from one GPU, with one world-model pass for all of them
per 16 actions instead of N passes in turn:

```json
{
  "taskId": "libero_10/0",
  "env": "your-namespace/world-model-libero",
  "episodes": 16,
  "envVars": { "WORLD_MODEL_LANES": "8" }
}
```

RLMesh steps a list of lanes one after another on one thread, so `BatchedWorldModelEnv` serves the
lanes as one vector env instead, and batches every chunk that lands on the same step. Its lanes
restart themselves when an episode ends (`autoreset_mode: NextStep`), each walking its own stride
through the task's start frames, so the run cannot set per-episode seeds or trial indices.

## Needs

An NVIDIA GPU with a driver for CUDA 12.8, and network access to the Hugging Face Hub: the first
session downloads 16 GB of weights (the checkpoint and the Wan2.2 VAE). The image is large; build it
on an amd64 machine if you can.

## Limits

- No success signal: nothing checks the task, so episodes run to `max_episode_steps` and the success
  rate reads 0. The default is 320 steps, which is 20 world-model calls. SmolVLA binds its LIBERO-10
  budget of 520 steps, which is 32 calls.
- Proprio is dead-reckoned from the commands, not observed.
- Batch lanes with `WORLD_MODEL_LANES`, not `RLMESH_NUM_ENVS` or `async` lanes: those step lanes in
  turn, or load a copy of the model per lane.
- The model saw only LIBERO-10's demonstrations; off-distribution actions drift, and errors compound
  over chunks.
- Licenses: cosmos-framework and Cosmos3-Edge are OpenMDW-1.1; the UniWAM card names no license.

## Next

- Swap the world model: `CosmosWorldModel.predict_batch(requests)` is the only call the env makes.
  Any model that maps frames and actions to frames fits there.
- `rlmesh describe world_model_env:WorldModelLibero` inside the image lists the ten tasks.
