"""Adapted from ARPL ThermalGen thermalgen_demo.py, MIT, commit 681f8f96be1bb55779b49e10af0a273ff8e74895.
Local imports, no CLI or Hub mixin. Both VAE weights are already in the official safetensors.
RGB VAE config from stabilityai/sd-vae-ft-ema. Original forward and ODE sampler.
"""
import torch
import torch.nn as nn
from diffusers.models import AutoencoderKL
from .sit_networks import sit_networks
from .sit_networks.transport import create_transport, Sampler
from pathlib import Path
import json

class ThermalGenSIT(nn.Module):
    def __init__(self, model_config):
        
        super().__init__()
        self.model_config = model_config
        num_classes = 1000

        # --- Build SiT backbone (KL-VAE only)
        assert model_config['vae_model'] == "klvae", "Only klvae is supported"
        self.model = sit_networks.SiT_models[
            f"SiT-{model_config['arch']}/{model_config['patch_size']}"
        ](
            in_channels=4,
            num_classes=num_classes,
            injection_args=model_config['injection_args'],
            learn_sigma=False,
        )

        # Thermal + RGB VAEs
        self.thermal_vae = AutoencoderKL(**model_config['vae_config'])
        self.RGB_vae = AutoencoderKL.from_config(json.loads(
            Path(__file__).with_name("vae.json").read_text(encoding="utf-8")))

        # Transport & Sampler
        self.transport = create_transport(**model_config['transport_config'])
        self.sampler = Sampler(self.transport)

        # EMA copy for eval
        self.ema = self.model
        self.use_cfg = model_config['cfg_scale'] > 1.0
        self.thermal_normalizer = model_config.get('thermal_normalizer', None)
        self.RGB_normalizer = model_config.get('RGB_normalizer', None)

    @torch.no_grad()
    def forward(self, RGB, dataset_idx):
        # latent sampling size is tied to VAE downsample ratio (8 for KL-VAE)
        latent_size = RGB.shape[2] // 8, RGB.shape[3] // 8
        zs = torch.randn(RGB.shape[0], 4, *latent_size, device=RGB.device)

        # Encode RGB with KL-VAE
        x_RGB = self.RGB_vae.encode(RGB).latent_dist.sample()
        if self.RGB_normalizer is not None:
            x_RGB = x_RGB * self.RGB_normalizer

        # Conditional sampling
        ys = dataset_idx
        sample_fn = self.sampler.sample_ode()
        if self.use_cfg:
            zs = torch.cat([zs, zs], 0)
            y_null = torch.tensor([1000] * len(ys), device=RGB.device)
            ys = torch.cat([ys, y_null], 0)
            x_RGB = torch.cat([x_RGB, x_RGB], 0)
            model_eval = self.ema.forward_with_cfg
            kwargs = dict(y=ys, x_RGB=x_RGB, cfg_scale=self.model_config['cfg_scale'])
        else:
            model_eval = self.ema.forward
            kwargs = dict(y=ys, x_RGB=x_RGB)

        samples = sample_fn(zs, model_eval, **kwargs)[-1]
        if self.use_cfg:
            samples, _ = samples.chunk(2, dim=0)

        # Decode thermal latent
        if self.thermal_normalizer is not None:
            samples = samples / self.thermal_normalizer
        Pred_Thermal = self.thermal_vae.decode(samples).sample

        return Pred_Thermal[:, :, :RGB.shape[2], :RGB.shape[3]]
