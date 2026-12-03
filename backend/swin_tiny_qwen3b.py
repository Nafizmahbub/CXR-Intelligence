"""Live new-image Swin-Tiny V1 + Qwen2.5-3B report generation.

Source of architecture / preprocessing / generation settings:
user's swin-tiny-qwen-3b.ipynb, best Epoch 3 checkpoint.

This module is lazy and does NOT run training, generate saved predictions,
or modify any other CXR backend/model/checkpoint. It requires the saved
LoRA adapter, tokenizer and VisualAdapter weights. A CPU RAM guard prevents
loading unquantized 3B models on a 16 GB RAM local computer.
"""
from __future__ import annotations

import gc
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
BEST = ROOT / "models" / "SwinTiny_Qwen3B" / "best"
LORA = BEST / "qwen_lora"
TOKENIZER = BEST / "tokenizer"
VISUAL_WEIGHTS = BEST / "visual_adapter.pt"
CONFIG = BEST / "config.json"
PROMPT = "Generate a concise chest X-ray radiology report based on the visual features.\nReport:"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def missing_checkpoint_files() -> list[str]:
    required = [
        LORA / "adapter_config.json",
        LORA / "adapter_model.safetensors",
        TOKENIZER / "tokenizer.json",
        TOKENIZER / "tokenizer_config.json",
        VISUAL_WEIGHTS,
        CONFIG,
    ]
    return [str(p) for p in required if not p.is_file()]


class VisualAdapter(nn.Module):
    """Exact 15-tensor gated_pooled_prefix adapter from the training notebook."""

    def __init__(self, dim=768, hidden=2048, tokens=16):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * dim + 1, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
        )
        self.token_weights = nn.Linear(dim, tokens)
        self.offsets = nn.Parameter(torch.randn(1, tokens, hidden) * 0.02)
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, f1, f2, second):
        f1, f2 = (self.norm(f1), self.norm(f2))
        mask = second.reshape(-1, 1).to(f1.dtype)
        gate = self.gate(torch.cat([f1, f2, mask], dim=-1))
        fused = mask * (gate * f1 + (1 - gate) * f2) + (1 - mask) * f1
        tokens = (
            self.project(fused)[:, None, :]
            + torch.sigmoid(self.token_weights(fused))[:, :, None] * self.offsets
        )
        return self.output_norm(tokens)


def _check_ram(min_available_gib=4.5):
    if DEVICE.type == "cuda":
        return
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("psutil is required for safe CPU memory checks.") from exc
    free = psutil.virtual_memory().available / (1024 ** 3)
    if free < min_available_gib:
        raise RuntimeError(
            f"Swin-Tiny + Qwen3B NOT started: {free:.1f} GiB RAM available; "
            f"minimum safety threshold is {min_available_gib:.1f} GiB. "
            "Stop Streamlit, close other heavy apps, restart Streamlit and test "
            "only Swin-Tiny + Qwen3B. Do not disable this guard."
        )


def _check_training_config():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = {
        "encoder": "swin_t",
        "encoder_dim": 768,
        "weights": "Swin_T_Weights.IMAGENET1K_V1",
        "adapter": "gated_pooled_prefix",
        "tokens": 16,
        "qwen_id": "Qwen/Qwen2.5-3B",
        "prompt": PROMPT,
    }
    invalid = {k: (cfg.get(k), expected) for k, expected in required.items()
               if cfg.get(k) != expected}
    if invalid:
        raise RuntimeError("Swin-Tiny training config mismatch: " + repr(invalid))
    return cfg


@lru_cache(maxsize=1)
def load_swin_tiny_qwen3b():
    """Load only when selected; never fall back to full-precision Qwen."""
    missing = missing_checkpoint_files()
    if missing:
        raise FileNotFoundError("Model 7 checkpoint missing: " + "; ".join(missing))
    _check_training_config()
    _check_ram()

    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    )
    try:
        # Matches the already-working Model 4/5 CPU-safe loading strategy.
        qwen = AutoPeftModelForCausalLM.from_pretrained(
            str(LORA),
            quantization_config=quant,
            device_map={"": 0 if DEVICE.type == "cuda" else "cpu"},
            dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            is_trainable=False,
        )
    except Exception as exc:
        gc.collect()
        raise RuntimeError(
            "Swin-Tiny + Qwen3B 4-bit Qwen load failed. Full-precision fallback "
            "is intentionally disabled for your 16 GB RAM local computer. "
            f"Original error: {exc}"
        ) from exc
    qwen.eval()
    qwen.config.use_cache = True

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Store torchvision's pretrained Swin weights on E: (inside project), not
    # Windows's C:\Users\...\.cache\torch. The original ImageNet-1K V1 weights
    # are essential; a randomly initialized Swin is NEVER substituted.
    torch_cache = ROOT / "models" / "_torch_hub_cache"
    torch_cache.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(torch_cache))
    from torchvision.models import swin_t, Swin_T_Weights
    weights = Swin_T_Weights.IMAGENET1K_V1
    try:
        encoder = swin_t(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained torchvision Swin-Tiny ImageNet-1K V1 "
            f"vision weights into the E: project cache: {exc}"
        ) from exc
    if encoder.head.in_features != 768:
        raise RuntimeError("Swin-Tiny must output 768D features before classifier")
    encoder.head = nn.Identity()
    encoder.requires_grad_(False).eval().to(DEVICE)
    transform = weights.transforms()   # Resize 232 bicubic -> center crop 224 -> ImageNet normalization.

    hidden = int(qwen.config.hidden_size)
    if hidden != 2048:
        raise RuntimeError(f"Qwen hidden size mismatch: expected 2048, got {hidden}")
    adapter = VisualAdapter(dim=768, hidden=hidden, tokens=16)
    state = torch.load(VISUAL_WEIGHTS, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "offsets" not in state:
        raise RuntimeError("Unexpected visual_adapter.pt format")
    adapter.load_state_dict(state, strict=True)
    del state
    adapter = adapter.eval().to(DEVICE)
    return {
        "qwen": qwen,
        "tokenizer": tokenizer,
        "encoder": encoder,
        "transform": transform,
        "adapter": adapter,
    }


@torch.inference_mode()
def generate_swin_tiny_qwen3b_report(image, max_new_tokens=120):
    """Generate a fresh report from the pixels of the user's uploaded X-ray."""
    components = load_swin_tiny_qwen3b()
    if isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        with Image.open(image) as f:
            img = f.convert("RGB")
    pixels = components["transform"](img).unsqueeze(0).to(DEVICE)
    encoder = components["encoder"]
    if DEVICE.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            features = encoder(pixels).float()
    else:
        features = encoder(pixels).float()
    if tuple(features.shape) != (1, 768):
        raise RuntimeError(f"Unexpected Swin feature shape: {tuple(features.shape)}")

    # The main website uploads one X-ray; notebook uses mask=0 for absent view 2.
    second = torch.zeros(1, dtype=torch.float32, device=DEVICE)
    adapter = components["adapter"]
    vis = adapter(features, features, second)
    tokenizer = components["tokenizer"]
    prompt_ids = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt")["input_ids"].to(DEVICE)
    qwen = components["qwen"]
    prompt_embeddings = qwen.get_input_embeddings()(prompt_ids)
    embeds = torch.cat([vis.to(prompt_embeddings.dtype), prompt_embeddings], dim=1)
    attn = torch.ones(embeds.shape[:2], dtype=torch.long, device=DEVICE)
    generated_ids = qwen.generate(
        inputs_embeds=embeds,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
