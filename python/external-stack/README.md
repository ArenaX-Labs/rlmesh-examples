# External stack

This example shows you how to evaluate a whole stack against a simulator, not only a policy. The
stack here is a separate process with its own loop, three stages and internal state, and it contains
no RLMesh. A small model called the bridge passes it each observation and waits for its command. The
simulator advances only after the command arrives.

## Run it

Serve the simulator, then run three episodes in a second terminal:

```bash
uv run --directory python/external-stack python -m rlmesh.serve --env sim:TrackerEnv --address 127.0.0.1:7447
uv run --directory python/external-stack run.py    # in a second terminal
```

```text
stack v1: sent 600 commands
seed=0 steps=200 return=72.8590
seed=1 steps=200 return=78.7732
seed=2 steps=200 return=84.3214
```

The stack sent one command for each simulator step. Run it again and the returns are the same.

Change the algorithm with a variable on the stack's side, and the scenario with one on the
simulator's side.

| Variable            | Set it on     | Default | What it changes                                                      |
| ------------------- | ------------- | ------- | -------------------------------------------------------------------- |
| `ALGORITHM_VERSION` | `run.py`      | `1`     | Version `2` plans ahead of the moving target. Version `1` chases it. |
| `WIND`              | the simulator | `0.2`   | The strength of the gusts.                                           |

```bash
ALGORITHM_VERSION=2 uv run --directory python/external-stack run.py
```

## The RLMesh part

The bridge is an RLMesh model ([`bridge.py`](bridge.py)). It starts the stack in `load()` and stops
it in `close()`. Its `predict` sends one tick and blocks until the stack answers:

```python
def predict(self, observation, context):
    first = context["predict_index"] == 0
    if first:
        self.episode = context["episode_id"]
        if self.stack.poll() is not None:
            self._stop(wait=0)
            self.load()
    elif context["episode_id"] != self.episode:
        raise RuntimeError("another episode took over the stack, which runs one at a time")
    tick = {**observation, "time": observation["time"][0], "reset": first}
    with contextlib.suppress(BrokenPipeError):
        print(json.dumps(tick), file=self.stack.stdin, flush=True)
    if not select.select([self.stack.stdout], [], [], TICK_TIMEOUT_S)[0]:
        self._stop(wait=0)
        raise RuntimeError(f"the stack did not answer in {TICK_TIMEOUT_S} s")
    command = self.stack.stdout.readline()
    if not command:
        raise RuntimeError(f"the stack exited with status {self.stack.wait()}")
    return np.array(json.loads(command), dtype=np.float32)
```

The other files stay on their own side of it.

| File                   | What it holds                                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------------------- |
| [`sim.py`](sim.py)     | The simulator, a Gymnasium environment with a fixed 0.05 s time step, and the factory that tags it |
| [`stack.py`](stack.py) | The stack. It estimates on every tick, plans every 0.2 s, then controls.                           |
| [`run.py`](run.py)     | One `model.run` call over a list of seeds                                                          |

## Wrap your own stack

1. **Put the simulation time in the observation.** RLMesh does not send it to the model any other
   way. Run every timer in the stack from it, and never from the wall clock.
2. **Replace the pipe.** This bridge writes JSON lines to the stack's stdin and reads its stdout, so
   the stack logs to stderr. Use a socket or your own middleware if the stack already speaks one.
3. **Reset on the first tick.** RLMesh has no hook for the start of an episode. The first predict of
   an episode has `predict_index` 0, and the stack clears its state there. Do not rely on
   `on_episode_end` for this, because it does not run when a client dies in the middle of an
   episode.
4. **Edit the `spec` and `tags`.** They name each field the two sides share. Set `dtype="float64"`
   on the time, because a `State` is `float32` by default.

| When                                       | What happens                                                                                                                                                                                                                                  |
| ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The stack is slow or paused                | The simulator waits, and the returns do not change. After 60 s on one tick the bridge stops the stack and the run fails with `RuntimeError: the stack did not answer in 60 s`. `max_episode_seconds` is only checked after the stack answers. |
| The stack dies in the middle of an episode | The simulator stops at that step. `run` raises `RuntimeError: the stack exited with status -9` and returns no results. From an image it raises `ModelException` with the same message.                                                        |
| A run starts after that                    | The bridge starts the stack again.                                                                                                                                                                                                            |
| Two clients use one served bridge          | The second episode takes the stack. The first fails with `another episode took over the stack, which runs one at a time`. Serve one bridge per client.                                                                                        |

## Run it from images

[`sim.Dockerfile`](sim.Dockerfile) holds the simulator. [`stack.Dockerfile`](stack.Dockerfile) holds
the bridge and the stack together, because the bridge starts the stack.

```bash
docker build -t rlmesh-examples/external-stack-sim \
  -f python/external-stack/sim.Dockerfile python/external-stack
docker build -t rlmesh-examples/external-stack \
  -f python/external-stack/stack.Dockerfile python/external-stack
uv run --directory python/external-stack rlmesh check-image rlmesh-examples/external-stack-sim
uv run --directory python/external-stack rlmesh check-image rlmesh-examples/external-stack
uv run --directory python/external-stack run.py --images
```

The returns match the run without images. A sandbox does not pass environment variables to a
container, so this run uses the default algorithm and wind.

## Needs

CPU. Docker for the images.

## Next

- [`byo-container`](../byo-container/) shows how to label these images for RLMesh Managed. The
  classes to describe are `sim:TrackerEnv` and `bridge:Bridge`.
- [`hello-env`](../hello-env/) covers environment parameters and named variants.
