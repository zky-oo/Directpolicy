"""2.5 cm HR spatial heightmap conditioning for the waist command-CFG policy."""
import torch
from torch import nn

from checkpoint_io import file_sha256
from cmdcfg_v3 import CommandCFGDenoiserV2
from heightmap_cmdcfg import TwoPassHeightmapCmdCFG
from policy import DIFFUSION_SCHEDULE, HISTORY, HORIZON, POLICY_FORMAT, TEMPORAL_ATTENTION, Diffusion

ARCH = "heightmap_spatial_hr25_cfg_v1"
HEIGHTMAP_SHAPE = (4, 64, 32)
SCHEDULE = {"schedule": DIFFUSION_SCHEDULE, "num_steps": 100}


class HeightmapSpatialEncoderHR(nn.Module):
    def __init__(self, width=512):
        super().__init__()
        x, y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 64),
            torch.linspace(-1.0, 1.0, 32),
            indexing="ij",
        )
        self.register_buffer("coord_grid", torch.stack((x, y)).unsqueeze(0))
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.GroupNorm(8, 256), nn.SiLU(),
            nn.Conv2d(256, width, 1), nn.SiLU(),
        )
        with torch.no_grad():
            self.cnn[-2].weight.mul_(0.05)
            self.cnn[-2].bias.zero_()
        self.pos_embed = nn.Parameter(torch.randn(1, 128, width) * 0.02)

    def forward(self, heightmap):
        coordinates = self.coord_grid.to(heightmap.dtype).expand(heightmap.shape[0], -1, -1, -1)
        features = self.cnn(torch.cat((heightmap, coordinates), dim=1))
        return features.flatten(2).transpose(1, 2) + self.pos_embed


class HeightmapCommandCFGDenoiserHR(CommandCFGDenoiserV2):
    def __init__(self, width=512, layers=6, heads=8, num_steps=100,
                 attention=TEMPORAL_ATTENTION, upper_reference=True, command_cfg=True,
                 command_cfg_arch=ARCH, heightmap_shape=HEIGHTMAP_SHAPE,
                 history_window=4):
        history_window = int(history_window)
        if not 1 <= history_window <= HISTORY:
            raise ValueError("history_window must be between 1 and {}".format(HISTORY))
        if (command_cfg_arch != ARCH or tuple(heightmap_shape) != HEIGHTMAP_SHAPE
                or upper_reference is not True or num_steps != SCHEDULE["num_steps"]):
            raise ValueError("Invalid HR heightmap command CFG configuration")
        super().__init__(width=width, layers=layers, heads=heads, num_steps=num_steps,
                         attention=attention, upper_reference=upper_reference,
                         command_cfg=command_cfg)
        self.history_window = history_window
        del self.depth
        del self.depth_age
        del self.observation_position
        self.history_pos_embed = nn.Parameter(torch.randn(1, HISTORY, width) * 0.02)
        self.heightmap_encoder = HeightmapSpatialEncoderHR(width)
        self.model_config.update(
            command_cfg_arch=ARCH,
            heightmap_shape=list(HEIGHTMAP_SHAPE),
            history_window=self.history_window,
        )

    def encode_heightmap(self, obs):
        return self.heightmap_encoder(obs["heightmap"])

    def forward(self, obs, noisy_action, noisy_state, action_t, state_t, hm_condition=None):
        hm_tokens = self.encode_heightmap(obs) if hm_condition is None else hm_condition
        if self.history_window < HISTORY:
            sl = slice(-self.history_window, None)
            hist_obs = {key: obs[key][:, sl] for key in
                        ("state", "base_velocity_valid", "command", "upper_reference")}
            if obs.get("command_valid") is not None:
                hist_obs["command_valid"] = obs["command_valid"][:, sl]
            history = self.encode_history(hist_obs) + self.history_pos_embed[:, sl]
        else:
            history = self.encode_history(obs) + self.history_pos_embed
        memory = torch.cat((history, hm_tokens), dim=1)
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
        config["heightmap_shape"] = list(HEIGHTMAP_SHAPE)
        config["history_window"] = 4
        model = cls(**config)
        source = checkpoint["ema"]
        backbone_state = {k: v for k, v in source.items() if not k.startswith("heightmap_encoder.")}
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)
        assert not unexpected, "Unexpected keys: {}".format(unexpected)
        assert all(k.startswith("heightmap_encoder.") for k in missing), "Missing non-encoder keys: {}".format(missing)
        return model


TwoPassHeightmapHR25CmdCFG = TwoPassHeightmapCmdCFG


def load_heightmap_hr25_cmdcfg_policy(checkpoint_path, normalizer_path, device="cpu", manifest_path=None):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("model_config", {})
    if (checkpoint.get("format") != POLICY_FORMAT or config.get("command_cfg") is not True
            or config.get("command_cfg_arch") != ARCH):
        raise ValueError("Expected an HR25 spatial heightmap command CFG checkpoint")
    if checkpoint.get("normalizer_sha256") != file_sha256(normalizer_path):
        raise ValueError("Checkpoint normalizer hash mismatch")
    if manifest_path is not None and checkpoint.get("manifest_sha256") != file_sha256(manifest_path):
        raise ValueError("Checkpoint manifest hash mismatch")
    if checkpoint.get("diffusion") != SCHEDULE:
        raise ValueError("Unexpected HR25 policy diffusion schedule")
    weights = checkpoint.get("ema")
    if not weights or not all(torch.isfinite(value).all().item() for value in weights.values()):
        raise ValueError("Missing or nonfinite EMA weights")
    model = HeightmapCommandCFGDenoiserHR(**config)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval().requires_grad_(False)
    info = {key: checkpoint[key] for key in
            ("format", "step", "seed", "diffusion", "manifest_sha256", "normalizer_sha256")
            if key in checkpoint}
    info.update(checkpoint_sha256=file_sha256(checkpoint_path), command_cfg=True, command_cfg_arch=ARCH)
    return model, Diffusion(torch.device(device), **SCHEDULE), info
