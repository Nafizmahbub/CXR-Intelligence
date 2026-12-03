
from pathlib import Path
import json

import torch
from torch import nn
from PIL import Image

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "DenseNet121_Best_Inferenc"
)

CONFIG_PATH = MODEL_DIR / "config.json"
ADAPTER_PATH = MODEL_DIR / "visual_adapter.pt"

DEVICE = torch.device("cpu")


# ==========================================
# VISUAL ADAPTER
# Exact architecture from training notebook
# ==========================================

class VisualAdapter(nn.Module):

    def __init__(
        self,
        dim=1024,
        hidden=2048,
        tokens=16
    ):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.gate = nn.Sequential(
            nn.Linear(2 * dim + 1, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )

        self.project = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden)
        )

        self.token_weights = nn.Linear(
            dim, tokens
        )

        self.offsets = nn.Parameter(
            torch.randn(1, tokens, hidden) * 0.02
        )

        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, f1, f2, second):

        f1, f2 = self.norm(f1), self.norm(f2)

        m = second.reshape(-1, 1).to(f1.dtype)

        gate = self.gate(
            torch.cat([f1, f2, m], dim=-1)
        )

        fused = (
            m * (gate * f1 + (1 - gate) * f2)
            + (1 - m) * f1
        )

        tokens = (
            self.project(fused)[:, None, :]
            + torch.sigmoid(
                self.token_weights(fused)
            )[:, :, None] * self.offsets
        )

        return self.output_norm(tokens)


# ==========================================
# LOAD TRAINED VISION COMPONENTS
# ==========================================

def load_vision_components():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Missing configuration: {CONFIG_PATH}"
        )

    if not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Missing visual adapter: {ADAPTER_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    if config["encoder"] != "densenet121":
        raise ValueError("Unexpected encoder architecture")

    if config["adapter"] != "gated_pooled_prefix":
        raise ValueError("Unexpected adapter architecture")

    print("Loading DenseNet121...")

    weights = DenseNet121_Weights.IMAGENET1K_V1

    transform = weights.transforms()

    encoder = densenet121(weights=weights)

    encoder.classifier = nn.Identity()

    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(DEVICE)

    print("DenseNet121 loaded.")

    print("Loading trained Visual Adapter...")

    state = torch.load(
        ADAPTER_PATH,
        map_location="cpu",
        weights_only=True
    )

    hidden_size = int(state["offsets"].shape[-1])
    token_count = int(state["offsets"].shape[1])

    if token_count != int(config["tokens"]):
        raise ValueError("Visual token count mismatch")

    adapter = VisualAdapter(
        dim=int(config["encoder_dim"]),
        hidden=hidden_size,
        tokens=token_count
    )

    adapter.load_state_dict(state, strict=True)

    adapter.eval()
    adapter.to(DEVICE)

    print("Visual Adapter loaded.")

    return {
        "encoder": encoder,
        "adapter": adapter,
        "transform": transform,
        "config": config
    }


# ==========================================
# SINGLE X-RAY IMAGE ENCODING
# ==========================================

@torch.inference_mode()
def encode_single_image(image, components):

    encoder = components["encoder"]
    adapter = components["adapter"]
    transform = components["transform"]

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    image = image.convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    features = encoder(image_tensor.to(DEVICE))

    if features.shape[-1] != 1024:
        raise ValueError("Unexpected DenseNet feature dimension")

    # Single-view input follows training convention:
    # second = 0

    second = torch.zeros(
        1,
        dtype=torch.float32,
        device=DEVICE
    )

    visual_tokens = adapter(
        features,
        features,
        second
    )

    return visual_tokens
