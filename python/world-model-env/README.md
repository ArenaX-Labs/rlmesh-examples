# World model as an env

A LIBERO-10 task with no simulator behind it: each episode starts from a real demonstration frame,
and an action-conditioned world model generates what the cameras see after every 16 actions. The
environment pairs with models that declare LIBERO. Here that is RLMesh Managed's prebuilt SmolVLA. A
model that binds absolute actions or a setting the environment does not declare is refused when the
environment starts.

The world model is the `worldmodel_fd` checkpoint of
[UniWAM](https://huggingface.co/jiachenjiang/uniwam-libero-checkpoints), a Cosmos3-Edge fine-tune on
LIBERO-10 that predicts 16 frames of both cameras from the first frame and 16 actions. It runs on
NVIDIA's [cosmos-framework](https://github.com/NVIDIA/cosmos-framework).

**The UniWAM checkpoint names no license.** Its model card says `license: other` and gives no
license text. Check its terms before you use it. See [Licenses](#licenses) for the other parts.

## Run it

Run the commands from this folder. Sign in, then publish the environment image:

```bash
uv run rlmesh login
uv run rlmesh registry login     # prints your namespace
uv run rlmesh registry publish registry.rlmesh.dev/<namespace>/world-model-libero:v1 --channel latest
```

`publish` builds the [`Dockerfile`](Dockerfile) for `linux/amd64`, stamps the labels from
[`rlmesh.toml`](rlmesh.toml), and pushes `v1` with `latest` pointing at it. `latest` is what a
request without a tag runs. The build bakes in 50 start frames from
[`nvidia/LIBERO_LeRobot_v3`](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3) and the
Cosmos3-Edge processor files (35 MB), both at pinned revisions.

The image holds no weights. The checkpoint (13.5 GB) and the Wan2.2 VAE (2.8 GB) are the
`inputArtifacts` in `rlmesh.toml`, each at a pinned revision. RLMesh Managed puts them in the
checkpoint store, and the environment reads them under `/rlmesh/checkpoints` with the Hugging Face
Hub offline.

Once its probe passes, put your namespace in [`request.json`](request.json) and run SmolVLA on it:

```bash
uv run rlmesh eval submit request.json --wait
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

### Weights for a local run

To run the image on your own GPU, download the weights and mount the directory at
`/rlmesh/checkpoints`:

```bash
uv run --with huggingface_hub python weights.py checkpoints ~/rlmesh-checkpoints
```

A start with a file missing fails with an error that names each one.

## The RLMesh part

The environment declares the action the world model was trained on: a position delta, a rotation
delta in `rot6d`, and a gripper of 1 for open and 0 for closed. Each model's adapter converts the
model's own output to it, so a LIBERO model's 7-D command reaches the world model with no conversion
code in the environment. The observations keep LIBERO's keys and tags. Only the images differ: the
start frames are stored upright, so their tags drop `upside_down`
([`world_model_env.py`](world_model_env.py)):

```python
class WorldModelLibero(rlmesh.EnvFactory):
    tags = adapt.EnvTags(
        observation={
            # The demonstrations are stored upright, unlike LIBERO's raw upside-down render.
            "agentview_image": adapt.ImageTag(adapt.IMAGE_PRIMARY),
            "robot0_eye_in_hand_image": adapt.ImageTag(adapt.IMAGE_WRIST),
            ...
        },
        action=adapt.Action(
            adapt.Actuator(adapt.ACTION_DELTA_POS, dim=3),
            adapt.Actuator(adapt.ACTION_DELTA_ROT, dim=6, encoding="rot6d"),
            adapt.Actuator(
                adapt.ACTION_GRIPPER,
                dim=1,
                range=(0.0, 1.0),
                binary=True,
                invert=True,
                threshold=-0.5,
                clip=True,
                polarity="open",
            ),
            clip=(-1.0, 1.0),
        ),
    )
    reset_options = ("trial_index",)
    requires_episode_cap = True
```

A LIBERO model's gripper command runs from -1 for open to 1 for closed. The adapter maps it onto
`range`, inverts it, snaps it at the midpoint and clamps it to 0 or 1, so a command of 0 or below
opens. `polarity="open"` refuses a model whose command already opens as it rises.

`rlmesh.toml` names the gym id `libero`, so RLMesh Managed pairs the environment with every model
that declares LIBERO. It takes the settings those models bind on `libero`:

| Setting                        | Here                                                                                                                                   |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| `max_episode_steps`            | Required. The model's LIBERO-10 budget is the episode's. The environment sets `requires_episode_cap`, so a run without one is refused. |
| `wait_steps`, `settle_gripper` | Accepted and unused. There is no physics to settle.                                                                                    |
| `init_states`                  | Accepted and unused. Every episode starts from a demonstration frame.                                                                  |
| `action_type`                  | `delta` only. With a model that binds `abs`, the run fails when the environment starts.                                                |
| Any other setting              | Refused when the environment starts. The cameras render 256x256 and take no size setting.                                              |

`step()` hands each action to `push()`, which calls the world model once per 16 actions, the chunk
it was trained on:

```python
def push(self, action):
    """Take one action; return the chunk once 16 are in, for the world model to run."""
    action = np.asarray(action, dtype=np.float32)
    self.pending.append(action)
    ...
    if len(self.pending) < CHUNK:
        return None
    # Clear first, so a failed call cannot leave the buffer past CHUNK for good.
    actions, self.pending = np.stack(self.pending), []
    return actions
```

`maxActionChunk: 16` in the request makes the policy re-plan on the same beat, so it only looks at
frames the world model has just generated. [`cosmos_world_model.py`](cosmos_world_model.py) builds
the forward-dynamics batch: both cameras side by side, and the 16 actions normalized with the
checkpoint's quantiles.

## Needs

An NVIDIA GPU with a driver for CUDA 12.8, and the two weight repos at `/rlmesh/checkpoints`. The
image is large. Build it on an amd64 machine if you can.

## Limits

- No success signal. Nothing checks the task, so every episode runs to `max_episode_steps` and its
  outcome is unknown. RLMesh reports no success for it.
- SmolVLA binds its LIBERO-10 budget of 520 steps. That is 32 world-model calls, and the last 8
  actions reach no call.
- Proprio is dead-reckoned from the commands, not observed.
- Lanes are untested. With `RLMESH_NUM_ENVS` set, the lanes share the one world model and take turns
  calling it. Nothing about that has been measured.
- The model saw only LIBERO-10's demonstrations. Off-distribution actions drift, and errors compound
  over chunks.

## Licenses

| Part                                                    | License                                                                                  |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| UniWAM checkpoint                                       | None given. The model card says `license: other` with no license text. Check before use. |
| cosmos-framework                                        | OpenMDW-1.1                                                                              |
| Cosmos3-Edge processor files, in the image              | OpenMDW-1.1                                                                              |
| Wan2.2 VAE                                              | Apache-2.0                                                                               |
| `nvidia/LIBERO_LeRobot_v3`                              | OpenMDW-1.1. The 50 start frames are baked into the image you push.                      |
| Base image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` | NVIDIA Deep Learning Container License                                                   |

## Next

- Swap the world model: `CosmosWorldModel.predict_batch(requests)` is the only call the env makes.
  Any model that maps frames and actions to frames fits there.
- `rlmesh describe world_model_env:WorldModelLibero` inside the image lists the ten tasks.
