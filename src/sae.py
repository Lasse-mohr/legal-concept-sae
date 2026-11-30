"""Minimal Gemma Scope JumpReLU SAE (loads params.npz directly; no sae-lens dependency)."""
import numpy as np
import torch

from src.paths import SCOPE_DIR

CANONICAL = {6: "layer_6/width_16k/average_l0_70",
             12: "layer_12/width_16k/average_l0_82",
             19: "layer_19/width_16k/average_l0_73"}


class JumpReLUSAE(torch.nn.Module):
    def __init__(self, params: dict):
        super().__init__()
        for k in ("W_enc", "b_enc", "threshold", "W_dec", "b_dec"):
            self.register_buffer(k, torch.from_numpy(np.asarray(params[k], dtype=np.float32)))

    @classmethod
    def load(cls, layer: int) -> "JumpReLUSAE":
        return cls(np.load(SCOPE_DIR / CANONICAL[layer] / "params.npz"))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.W_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec
