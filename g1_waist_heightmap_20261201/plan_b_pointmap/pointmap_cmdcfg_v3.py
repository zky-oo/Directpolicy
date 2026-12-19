"""Stateless 3D point-map spatial conditioning for the waist command-CFG policy."""
from route1_guard import disk_guard
from pointmap_cmdcfg import TwoPassPointMapCmdCFG
import torch
from torch import nn

from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2, TwoPassCmdCFGv3
from policy import DIFFUSION_SCHEDULE, HISTORY, HORIZON, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion

ARCH = "pointmap_3d_spatial_cfg_v3_hscan"
POINTMAP_SHAPE = (4, 4, 54, 96)
SCHEDULE = {"schedule": DIFFUSION_SCHEDULE, "num_steps": 100}


class PointMapSpatialEncoderV3(nn.Module):
    """Shared static-shape 2D CNN encoding 4 causal point-maps into 4x36=144 spatiotemporal tokens."""

    def __init__(self, width=512):
        super().__init__()
        self.width = int(width)
        self.trunk = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),       # (27, 48)
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),      # (14, 24)
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),    # (7, 12)
        )
        self.token_head = nn.Sequential(
            nn.Conv2d(128, 256, 2, stride=(1, 2), padding=0), nn.GroupNorm(8, 256), nn.SiLU(),   # (6, 6)
            nn.Conv2d(256, self.width, 1), nn.SiLU(),                                       # (6, 6)
        )
        with torch.no_grad():
            self.token_head[-2].weight.mul_(0.05)
            self.token_head[-2].bias.zero_()
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, 1, 36, self.width) * 0.02)
        self.frame_pos_embed = nn.Parameter(torch.randn(1, 4, 1, self.width) * 0.02)
        self.frame_age_mlp = nn.Sequential(
            nn.Linear(1, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )

    def forward(self, pointmap, depth_age, return_trunk=False):
        b, t, c, h, w = pointmap.shape
        trunk = self.trunk(pointmap.reshape(b * t, c, h, w))
        features = self.token_head(trunk)
        # Static (6, 6) -> 36 spatial tokens per frame
        tokens = features.flatten(2).transpose(1, 2).reshape(b, t, 36, self.width)
        age_embed = self.frame_age_mlp(depth_age.to(pointmap.dtype).unsqueeze(-1)).unsqueeze(2)
        tokens = tokens + self.spatial_pos_embed + age_embed + self.frame_pos_embed
        tokens = tokens.reshape(b, t * 36, self.width)
        if return_trunk:
            return tokens, trunk.reshape(b, t, 128, 7, 12)
        return tokens


class HeightScanDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Upsample(size=(16, 10), mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, trunk_feat):
        return self.net(trunk_feat.reshape(trunk_feat.shape[0], 512, 7, 12)).squeeze(1)


class PointMapCommandCFGDenoiserV3(CommandCFGDenoiserV2):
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
        self.pointmap_encoder = PointMapSpatialEncoderV3(width)
        self.height_scan_decoder = HeightScanDecoder()
        self.model_config.update(
            command_cfg_arch=ARCH,
            pointmap_shape=list(POINTMAP_SHAPE),
            history_window=self.history_window,
        )

    def encode_pointmap(self, obs):
        return self.pointmap_encoder(obs["pointmap"], obs["depth_age"], return_trunk=False)

    def encode_pointmap_with_hscan(self, obs):
        tokens, trunk = self.pointmap_encoder(obs["pointmap"], obs["depth_age"], return_trunk=True)
        return tokens, self.height_scan_decoder(trunk)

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
    def from_v1_backbone(cls, checkpoint_path="weights_sparse/student_final.pt", **kwargs):
        disk_guard()
        if file_sha256(checkpoint_path) != "cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832":
            raise ValueError("V1 backbone SHA256 mismatch")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = dict(ckpt["model_config"], command_cfg_arch=ARCH, history_window=4)
        config.update(kwargs)
        model = cls(**config)
        allowed = ("pointmap_encoder.", "height_scan_decoder.")
        source = {k: v for k, v in ckpt["ema"].items() if not k.startswith(allowed)}
        missing, unexpected = model.load_state_dict(source, strict=False)
        assert all(k.startswith(allowed) for k in list(missing) + list(unexpected))
        return model


class TwoPassPointMapCmdCFGv3(TwoPassPointMapCmdCFG):
    """Two-pass inference through the point-map token path."""


def load_pointmap_cmdcfg_v3_policy(checkpoint_path, normalizer_path, device="cpu", manifest_path=None):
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
    model = PointMapCommandCFGDenoiserV3(**config)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in
            ("format", "step", "seed", "diffusion", "manifest_sha256", "normalizer_sha256")
            if key in checkpoint}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path), command_cfg=True, command_cfg_arch=ARCH)
    return model, Diffusion(torch.device(device), **SCHEDULE), info
