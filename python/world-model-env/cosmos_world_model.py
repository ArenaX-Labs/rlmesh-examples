"""UniWAM's action-conditioned Cosmos3-Edge world model, as a batched predict(frames, actions) call.

The checkpoint (jiachenjiang/uniwam-libero-checkpoints, ``worldmodel_fd``) was trained on LIBERO-10
in forward-dynamics mode: given the first frame (third-person and wrist cameras side by side) and
16 actions, generate the 16 frames those actions produce. This module loads it with NVIDIA's
cosmos-framework the way its LIBERO policy server does, and builds a forward-dynamics batch.
"""

import json
import tempfile
from pathlib import Path

import numpy as np

import weights

FPS = 20
CHUNK = 16
VIEW_DESCRIPTION = (
    "The left half shows the third-person view; the right half shows the wrist-mounted camera."
)
PROCESSOR_TARGET = "cosmos_framework.data.generator.processors.build_processor_lazy"


def fill_defaults(target, defaults):
    """Add the keys `target` lacks from `defaults`, recursing into plain (non-_target_) dicts."""
    added = []
    for key, value in defaults.items():
        if key.startswith("_"):
            continue
        if key not in target:
            target[key] = value
            added.append(key)
        elif isinstance(target[key], dict) and isinstance(value, dict):
            if "_target_" not in target[key] and "_target_" not in value:
                added += [f"{key}.{k}" for k in fill_defaults(target[key], value)]
    return added


def use_local_processor(config, processor):
    """Point the model's tokenizer node at `processor`, a directory, instead of a Hub repo."""
    tokenizer = config["model"]["config"]["vlm_config"]["tokenizer"]
    if tokenizer.get("_target_") != PROCESSOR_TARGET:
        raise ValueError(
            f"vlm_config.tokenizer builds {tokenizer.get('_target_')!r}, not "
            f"{PROCESSOR_TARGET!r}; the processor cannot be pointed at {processor}"
        )
    for key in ("repository", "revision", "subdir"):
        tokenizer.pop(key, None)
    tokenizer["tokenizer_type"] = str(processor)


def complete_config(path, processor):
    """UniWAM's config.yaml is a raw training dump that predates keys the framework now reads
    (multiview_attention, radar_tokenizer, ...); fill them from the framework's own defaults. It
    also names the processor at the Hub's `main`; point it at `processor`, the pinned copy in the
    image. The completed config goes to a temporary directory: the checkpoint store is read-only."""
    import yaml
    from cosmos_framework.configs.base.defaults.model_config import OmniMoTModelConfig
    from cosmos_framework.inference.common.config import config_converter

    config = yaml.safe_load(path.read_text())
    defaults = config_converter.unstructure(OmniMoTModelConfig())
    added = fill_defaults(config["model"]["config"], defaults)
    print(f"world model config: filled framework defaults for {added}", flush=True)
    use_local_processor(config, processor)
    completed = Path(tempfile.mkdtemp(prefix="world-model-")) / "config.completed.yaml"
    completed.write_text(yaml.safe_dump(config))
    return completed


class CosmosWorldModel:
    def __init__(self):
        import cosmos_framework
        from cosmos_framework.scripts import action_policy_server_libero as server

        weights.check()
        config = complete_config(weights.CONFIG, weights.PROCESSOR)
        checkpoint, vae = weights.CHECKPOINT, weights.VAE
        # The server's defaults load a gated guardrail model that screens prompts and images;
        # a world model fed by a policy has nothing to screen.
        build = server.ActionServerArgs.build_setup_overrides

        def without_guardrails(self):
            overrides = build(self)
            overrides.guardrails = False
            return overrides

        server.ActionServerArgs.build_setup_overrides = without_guardrails
        stats = (
            Path(cosmos_framework.__file__).parent
            / "data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
        )
        self.service = server.ActionModelService(
            server.ActionServerArgs.model_validate(
                {
                    "checkpoint": {
                        "checkpoint_path": str(checkpoint),
                        "config_file": str(config),
                        "experiment_overrides": [f"model.config.tokenizer.vae_path={vae}"],
                        "use_ema_weights": False,
                    },
                    "action_stats_path": stats,
                    "action_normalization": "quantile_rot",
                    "raw_action_dim": 10,
                    "format_prompt_as_json": True,
                }
            )
        )
        quantiles = json.loads(stats.read_text())["global_raw"]
        self.q01 = np.array(quantiles["q01"], dtype=np.float32)
        self.q99 = np.array(quantiles["q99"], dtype=np.float32)

    def predict_batch(self, requests, *, num_steps=30):
        """(agentview, wrist, actions, instruction, seed) per lane, with (256, 256, 3) frames and
        (16, 10) actions, to that lane's two (16, 256, 256, 3) frame stacks: one diffusion pass."""
        import torch
        import torch.nn.functional as F
        from cosmos_framework.data.generator.action.utils import action_processing as ap
        from cosmos_framework.data.generator.action.utils import transforms
        from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
        from cosmos_framework.utils.generator.data_utils import get_vision_data_resolution

        service, model = self.service, self.service.model
        height, width = requests[0][0].shape[0], requests[0][0].shape[1] * 2
        target_w, target_h = transforms.find_closest_target_size(
            height, width, get_vision_data_resolution((height, width))
        )
        videos, prompts, actions = [], [], []
        for agentview, wrist, lane_actions, instruction, _ in requests:
            frame = torch.from_numpy(np.concatenate([agentview, wrist], axis=1)).permute(2, 0, 1)
            pad = {"video": frame.unsqueeze(1).repeat(1, CHUNK + 1, 1, 1)}
            transforms.reflection_pad_to_target(pad, ["video"], True, target_w, target_h)
            videos.append(pad)
            prompts.append(
                json.dumps(
                    service._prompt_json_formatter(
                        {
                            "ai_caption": instruction,
                            "viewpoint": "concat_view",
                            "additional_view_description": VIEW_DESCRIPTION,
                            "video": pad["video"],
                            "image_size": pad["image_size"],
                            "conditioning_fps": torch.tensor(FPS),
                            "mode": "forward_dynamics",
                            "action": torch.zeros((CHUNK, service.cfg.max_action_dim)),
                            "idle_frames": torch.tensor(0),
                        }
                    )["ai_caption"]
                )
            )
            # quantile normalization, as the training dataset applied it.
            normalized = 2 * (lane_actions - self.q01) / (self.q99 - self.q01) - 1
            actions.append(
                ap.pad_action_to_max_dim(torch.from_numpy(normalized), service.cfg.max_action_dim)
            )
        n = len(requests)
        plan = transforms.build_sequence_plan_from_mode(
            mode="forward_dynamics", video_length=CHUNK + 1, action_length=CHUNK
        )
        batch = {
            service._input_video_key(): [[pad["video"]] for pad in videos],
            **ap.make_batched_action_processing_fields(
                ap.ActionProcessingRecord(raw_action_dim=10, action_normalizer=None), batch_size=n
            ),
            "action": [[action] for action in actions],
            "mode": ["forward_dynamics"] * n,
            "ai_caption": prompts,
            "prompt": prompts,
            "conditioning_fps": [torch.tensor(FPS) for _ in range(n)],
            "image_size": torch.stack([pad["image_size"] for pad in videos]).cuda(),
            "domain_id": [torch.tensor(get_domain_id("libero")) for _ in range(n)],
            "sequence_plan": [plan] * n,
        }
        out = []
        # The VAE keeps decode state on the instance, so calls stay one at a time.
        with service._lock, torch.inference_mode():
            samples = model.generate_samples_from_batch(
                batch,
                guidance=1.0,
                seed=[request[4] for request in requests],
                num_steps=num_steps,
                has_negative_prompt=False,
            )
            # shortcut: decodes lane by lane; batch the VAE decode if it shows in the profile.
            for i, pad in enumerate(videos):
                video = model.decode(samples["vision"][i]).squeeze(0)  # (3, 17, h, w) in [-1, 1]
                video = transforms.remove_reflection_padding(video, pad["image_size"])
                video = F.interpolate(
                    video[:, 1:].float().permute(1, 0, 2, 3), size=(height, width), mode="bilinear"
                )
                frames = (
                    ((video.clamp(-1, 1) + 1) * 127.5)
                    .round()
                    .byte()
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                out.append((frames[:, :, : width // 2], frames[:, :, width // 2 :]))
        return out
