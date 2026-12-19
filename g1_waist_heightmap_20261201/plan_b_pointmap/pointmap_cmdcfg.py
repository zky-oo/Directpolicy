"""Stateless 3D point-map spatial conditioning for the waist command-CFG policy."""
import torch
from torch import nn

from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3
from policy import DIFFUSION_SCHEDULE, HISTORY, HORIZON, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion

ARCH = "pointmap_3d_spatial_cfg_v1"
POINTMAP_SHAPE = (4, 4, 54, 96)
SCHEDULE = {"schedule": DIFFUSION_SCHEDULE, "num_steps": 100}


class PointMapSpatialEncoder(nn.Module):
    """Shared static-shape 2D CNN encoding 4 causal point-maps into 4x18=72 spatiotemporal tokens."""

    def __init__(self, width=512):
        super().__init__()
        self.width = int(width)
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),       # (27, 48)
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),      # (14, 24)
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),    # (7, 12)
            nn.Conv2d(128, 256, 2, stride=2, padding=0), nn.GroupNorm(8, 256), nn.SiLU(),   # (3, 6)
            nn.Conv2d(256, self.width, 1), nn.SiLU(),                                       # (3, 6)
        )
        with torch.no_grad():
            self.cnn[-2].weight.mul_(0.05)
            self.cnn[-2].bias.zero_()
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, 18, self.width) * 0.02)
        self.frame_pos_embed = nn.Parameter(torch.randn(1, 4, 1, self.width) * 0.02)
        self.frame_age_mlp = nn.Sequential(
            nn.Linear(1, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )

    def forward(self, pointmap, depth_age):
        b, t, c, h, w = pointmap.shape
        features = self.cnn(pointmap.reshape(b * t, c, h, w))
        # Static (3, 6) -> 18 spatial tokens per frame
        tokens = features.flatten(2).transpose(1, 2).reshape(b, t, 18, self.width)
        age_embed = self.frame_age_mlp(depth_age.to(pointmap.dtype).unsqueeze(-1)).unsqueeze(2)
        tokens = tokens + self.spatial_pos_embed + age_embed + self.frame_pos_embed
        return tokens.reshape(b, t * 18, self.width)


class PointMapCommandCFGDenoiser(CommandCFGDenoiserV2):
    def __init__(self, width=512, layers=6, heads=8, num_steps=100,
                 attention=TEMPORAL_ATTENTION, upper_reference=True, command_cfg=True,
                 command_cfg_arch=ARCH, pointmap_shape=POINTMAP_SHAPE,
                 history_window=4):
        history_window = int(history_window)
        if not 1 <= history_window <= HISTORY:
            raise ValueError("history_window must be between 1 and {}".format(HISTORY))
        if (command_cfg_arch != ARCH or tuple(pointmap_shape) != POINTMAP_SHAPE
                or upper_reference is not True or num_steps != SCHEDULE["num_steps"]):
            raise ValueError("Invalid pointmap command CFG configuration")
        super().__init__(width=width, layers=layers, heads=heads, num_steps=num_steps,
                         attention=attention, upper_reference=upper_reference,
                         command_cfg=command_cfg)
        self.history_window = history_window
        del self.depth
        del self.depth_age
        del self.observation_position
        self.history_pos_embed = nn.Parameter(torch.randn(1, HISTORY, width) * 0.02)
        self.pointmap_encoder = PointMapSpatialEncoder(width)
        self.model_config.update(
            command_cfg_arch=ARCH,
            pointmap_shape=list(POINTMAP_SHAPE),
            history_window=self.history_window,
        )

    def encode_pointmap(self, obs):
        return self.pointmap_encoder(obs["pointmap"], obs["depth_age"])

    def forward(self, obs, noisy_action, noisy_state, action_t, state_t, pm_condition=None):
        pm_tokens = self.encode_pointmap(obs) if pm_condition is None else pm_condition
        if self.history_window < HISTORY:
            sl = slice(-self.history_window, None)
            hist_obs = {key: obs[key][:, sl] for key in
                        ("state", "base_velocity_valid", "command", "upper_reference")}
            if obs.get("command_valid") is not None:
                hist_obs["command_valid"] = obs["command_valid"][:, sl]
            history = self.encode_history(hist_obs) + self.history_pos_embed[:, sl]
        else:
            history = self.encode_history(obs) + self.history_pos_embed
        memory = torch.cat((history, pm_tokens), dim=1)
        action = self.action_in(noisy_action) + self.time_mlp(self.time_table[action_t])
        state = self.state_in(noisy_state) + self.time_mlp(self.time_table[state_t])
        tokens = torch.stack((state, action), dim=2).flatten(1, 2)
        tokens = self.transformer(tokens + self.position, memory, tgt_mask=self.joint_attention_mask)
        tokens = self.output_norm(tokens).reshape(noisy_action.shape[0], HORIZON, 2, -1)
        state, action = tokens[:, :, 0], tokens[:, :, 1]
        return self.action_out(action), self.state_out(state), self.contact_out(state)

    @classmethod
    def from_waist_hm_h4(cls, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        config = dict(checkpoint["model_config"])
        config["command_cfg_arch"] = ARCH
        config["pointmap_shape"] = list(POINTMAP_SHAPE)
        config["history_window"] = 4
        config.pop("heightmap_shape", None)
        model = cls(**config)
        source = checkpoint["ema"]
        backbone_state = {k: v for k, v in source.items() if not k.startswith("heightmap_encoder.")}
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)
        if unexpected:
            raise RuntimeError("Unexpected keys when loading h4 backbone: {}".format(unexpected))
        if not all(k.startswith("pointmap_encoder.") for k in missing):
            raise RuntimeError("Missing non-encoder keys when loading h4 backbone: {}".format(missing))
        return model


class TwoPassPointMapCmdCFG(TwoPassCmdCFGv3):
    def _guided(self, obs, features, action, state, t):
        times = torch.cat((t, t))
        a, s, _ = self.model(obs, torch.cat((action, action)), torch.cat((state, state)),
                             times, times, pm_condition=features)
        ac, au = a.chunk(2)
        sc, su = s.chunk(2)
        return au + self.scale * (ac - au), su + self.scale * (sc - su)

    def denoise(self, obs, noise_action, noise_state):
        obs = dict(obs)
        obs.pop("command_valid", None)
        features = self.model.encode_pointmap(obs)
        high = self.high.expand_as(noise_action[..., 0])
        middle = self.middle.expand_as(high)
        if self.guide_first or self.guide_second:
            valid = torch.ones_like(obs["base_velocity_valid"], dtype=torch.bool)
            paired = {key: torch.cat((obs[key], obs[key])) for key in
                      ("state", "base_velocity_valid", "command", "upper_reference")}
            paired["command_valid"] = torch.cat((valid, torch.zeros_like(valid)))
            pair_features = torch.cat((features, features))
        if self.guide_first:
            action, state = self._guided(paired, pair_features, noise_action, noise_state, high)
        else:
            action, state, _ = self.model(obs, noise_action, noise_state, high, high,
                                          pm_condition=features)
        action = action * self.clean_scale + noise_action * self.noise_scale
        state = state * self.clean_scale + noise_state * self.noise_scale
        if self.guide_second:
            return self._guided(paired, pair_features, action, state, middle)
        action, state, _ = self.model(obs, action, state, middle, middle, pm_condition=features)
        return action, state

    def forward(self, state, velocity_valid, command, reference, pointmap, depth_age, noise_action, noise_state):
        obs = dict(
            state=state,
            base_velocity_valid=velocity_valid,
            command=command,
            upper_reference=reference,
            pointmap=pointmap,
            depth_age=depth_age,
        )
        return self.denoise(obs, noise_action, noise_state)[0][:, :4]


def load_pointmap_cmdcfg_policy(checkpoint_path, normalizer_path, device="cpu", manifest_path=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    if (checkpoint.get("format") != POLICY_FORMAT or config.get("command_cfg") is not True
            or config.get("command_cfg_arch") != ARCH):
        raise ValueError("Expected a pointmap command CFG checkpoint")
    if checkpoint.get("normalizer_sha256") != file_sha256(normalizer_path):
        raise ValueError("Checkpoint normalizer hash mismatch")
    if manifest_path is not None and checkpoint.get("manifest_sha256") != file_sha256(manifest_path):
        raise ValueError("Checkpoint manifest hash mismatch")
    if checkpoint.get("diffusion") != SCHEDULE:
        raise ValueError("Unexpected pointmap policy diffusion schedule")
    weights = checkpoint.get("ema")
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError("Missing or nonfinite EMA weights")
    model = PointMapCommandCFGDenoiser(**config)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in
            ("format", "step", "seed", "diffusion", "manifest_sha256", "normalizer_sha256")
            if key in checkpoint}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path), command_cfg=True, command_cfg_arch=ARCH)
    return model, Diffusion(torch.device(device), **SCHEDULE), info
