"""Factory around unmodified official policy, encoders, U-Net and EMA modules."""
from pathlib import Path
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor/stanford_diffusion_policy"))
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.model.vision.model_getter import get_resnet
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusers import DDPMScheduler

def fit_normalization(dataset):
    normalizer = LinearNormalizer()
    normalizer.fit(dataset.normalization_arrays(), last_n_dims=1, mode="limits")
    fields = {}
    for name in ("action", "robot_state"):
        params = normalizer[name].params_dict
        fields[name] = {"scale": params["scale"].tolist(), "offset": params["offset"].tolist(),
                        "input_stats": {key: value.tolist() for key, value in params["input_stats"].items()}}
    return {"fit_split": "train", "episodes": len(dataset.entries),
            "seeds": [entry["seed"] for entry in dataset.entries], "mode": "limits",
            "fields": fields, "rgb": "uint8 /255 once, then fixed upstream 2*x-1; no ImageNet normalization"}

def make_normalizer(normalization):
    normalizer = LinearNormalizer()
    for name, item in normalization["fields"].items():
        normalizer[name] = SingleFieldLinearNormalizer.create_manual(
            scale=torch.tensor(item["scale"], dtype=torch.float32),
            offset=torch.tensor(item["offset"], dtype=torch.float32),
            input_stats_dict={key: torch.tensor(value, dtype=torch.float32)
                              for key, value in item["input_stats"].items()})
    for key in ("top_rgb", "wrist_rgb"):
        normalizer[key] = get_image_range_normalizer()
    normalizer.requires_grad_(False)
    return normalizer

def make_policy(config, normalization):
    model_cfg = config["model"]
    shape_meta = {"obs": {"top_rgb": {"shape": [3,128,128], "type": "rgb"},
                          "wrist_rgb": {"shape": [3,128,128], "type": "rgb"},
                          "robot_state": {"shape": [6], "type": "low_dim"}},
                  "action": {"shape": [6]}}
    encoder = MultiImageObsEncoder(
        shape_meta=shape_meta, rgb_model=get_resnet("resnet18", weights=None),
        crop_shape=tuple(model_cfg["crop_shape"]), random_crop=True,
        use_group_norm=True, share_rgb_model=False, imagenet_norm=False)
    scheduler = DDPMScheduler(
        num_train_timesteps=100, beta_start=.0001, beta_end=.02,
        beta_schedule="squaredcos_cap_v2", variance_type="fixed_small",
        clip_sample=True, prediction_type="epsilon")
    policy = DiffusionUnetImagePolicy(
        shape_meta=shape_meta, noise_scheduler=scheduler, obs_encoder=encoder,
        horizon=16, n_action_steps=8, n_obs_steps=2, num_inference_steps=100,
        obs_as_global_cond=True, diffusion_step_embed_dim=model_cfg["diffusion_step_embed_dim"],
        down_dims=tuple(model_cfg["down_dims"]), kernel_size=5, n_groups=8,
        cond_predict_scale=True)
    policy.set_normalizer(make_normalizer(normalization))
    policy.normalizer.requires_grad_(False)
    return policy

def make_ema(policy):
    return EMAModel(policy, update_after_step=0, inv_gamma=1.0, power=.75,
                    min_value=0.0, max_value=.9999)
