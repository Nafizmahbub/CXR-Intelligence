"""Live X-ray report inference: user's independently trained ResNet50 + Qwen2.5-3B.

Architecture and image transforms exactly reflect the uploaded Kaggle notebook.
Uses the trained QLoRA and 16-token visual adapter, not saved predictions.
Loads lazily only when selected; never retries in full precision on this CPU local computer.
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
BEST = ROOT / "models" / "ResNet50_Qwen3B" / "best"
CONFIG = BEST / "config.json"
LORA = BEST / "qwen_lora"
TOKENIZER = BEST / "tokenizer"
VISUAL_WEIGHTS = BEST / "visual_adapter.pt"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PROMPT = "Generate a concise chest X-ray radiology report based on the visual features.\nReport:"


class VisualAdapter(nn.Module):
    """Exact 15-tensor gated_pooled_prefix adapter trained with 2048D ResNet50."""
    def __init__(self, dim=2048, hidden=2048, tokens=16):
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
        m = second.reshape(-1, 1).to(f1.dtype)
        gate = self.gate(torch.cat([f1, f2, m], dim=-1))
        fused = m * (gate * f1 + (1 - gate) * f2) + (1 - m) * f1
        tokens = (
            self.project(fused)[:, None, :]
            + torch.sigmoid(self.token_weights(fused))[:, :, None] * self.offsets
        )
        return self.output_norm(tokens)


def _check_ram(min_available_gib=4.5):
    if DEVICE.type != "cpu":
        return
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("psutil is required for CPU RAM safety checks") from exc
    available = psutil.virtual_memory().available / 1024**3
    if available < min_available_gib:
        raise RuntimeError(
            f"ResNet50 + Qwen3B NOT started: {available:.1f} GiB available RAM "
            f"is below the {min_available_gib:.1f} GiB safety threshold. "
            "Stop Streamlit, close VS Code / ChatGPT Desktop and other heavy apps; "
            "restart Streamlit and run only ResNet50 + Qwen3B. "
            "Do not disable this guard or force full-precision loading."
        )


def _validate_checkpoint():
    needed = (
        CONFIG, VISUAL_WEIGHTS,
        LORA / "adapter_config.json", LORA / "adapter_model.safetensors",
        TOKENIZER / "tokenizer.json", TOKENIZER / "tokenizer_config.json",
    )
    missing = [str(p) for p in needed if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("ResNet50 trained checkpoint incomplete: " + "; ".join(missing))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = {
        "encoder": "resnet50", "encoder_dim": 2048, "encoder_frozen": True,
        "weights": "ResNet50_Weights.IMAGENET1K_V2",
        "adapter": "gated_pooled_prefix", "tokens": 16,
        "qwen_id": "Qwen/Qwen2.5-3B", "prompt": PROMPT,
        "generation": "greedy; no repetition penalty; no sampling",
    }
    invalid = {k: (cfg.get(k), v) for k, v in required.items() if cfg.get(k) != v}
    if invalid:
        raise RuntimeError("ResNet50 checkpoint training config mismatch: " + repr(invalid))
    lora_cfg = json.loads((LORA / "adapter_config.json").read_text(encoding="utf-8"))
    if lora_cfg.get("base_model_name_or_path") != "Qwen/Qwen2.5-3B":
        raise RuntimeError("Trained LoRA references a different base model")
    return cfg


@lru_cache(maxsize=1)
def load_resnet50_qwen3b():
    """Load *only* for a requested ResNet50 inference. No float32 fallback."""
    cfg = _validate_checkpoint()
    _check_ram()

    from transformers import AutoTokenizer, BitsAndBytesConfig
    from peft import AutoPeftModelForCausalLM
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    )
    try:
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
            "ResNet50 + Qwen3B 4-bit loading failed. Full-precision fallback "
            "is disabled to protect the 16GB RAM local computer and C: pagefile. "
            f"Original error: {exc}"
        ) from exc
    qwen.eval()
    qwen.config.use_cache = True
    if int(qwen.config.hidden_size) != 2048:
        raise RuntimeError("Qwen hidden size mismatch (expected 2048)")

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Match training: torchvision ImageNet-1K V2, resize 232 bilinear,
    # center crop 224 and ImageNet normalization. Cache official weights on E:.
    torch_hub = ROOT / "models" / "_torch_hub_cache"
    torch_hub.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(torch_hub))
    from torchvision.models import resnet50, ResNet50_Weights
    weights = ResNet50_Weights.IMAGENET1K_V2
    try:
        encoder = resnet50(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not load official pretrained ResNet50 ImageNet-1K V2 weights "
            "into the E: project cache: " + str(exc)
        ) from exc
    if encoder.fc.in_features != 2048:
        raise RuntimeError("ResNet50 must output 2048D pooled features")
    encoder.fc = nn.Identity()
    encoder.requires_grad_(False).eval().to(DEVICE)
    transform = weights.transforms()

    adapter = VisualAdapter(dim=2048, hidden=2048, tokens=16)
    stored = torch.load(VISUAL_WEIGHTS, map_location="cpu", weights_only=True)
    if not isinstance(stored, dict) or len(stored) != len(adapter.state_dict()):
        raise RuntimeError("Unexpected visual_adapter.pt format")
    adapter.load_state_dict(stored, strict=True)
    del stored
    adapter = adapter.eval().to(DEVICE)

    return dict(qwen=qwen, tokenizer=tokenizer, encoder=encoder,
                transform=transform, adapter=adapter,
                max_new_tokens=int(cfg["max_new_tokens"]))


@torch.inference_mode()
def generate_resnet50_qwen3b_report(image):
    """Generate a fresh radiology-style report from the uploaded X-ray pixels."""
    parts = load_resnet50_qwen3b()
    if isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        with Image.open(image) as file:
            img = file.convert("RGB")
    pixels = parts["transform"](img).unsqueeze(0).to(DEVICE)
    if DEVICE.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            f1 = parts["encoder"](pixels).float()
    else:
        f1 = parts["encoder"](pixels).float()
    if tuple(f1.shape) != (1, 2048):
        raise RuntimeError("Unexpected ResNet50 output shape: " + repr(tuple(f1.shape)))

    # Same rule as training: absent second view has mask=0 and reuses view 1.
    visual = parts["adapter"](f1, f1, torch.zeros(1, dtype=torch.float32, device=DEVICE))
    ids = parts["tokenizer"](PROMPT, add_special_tokens=False,
                             return_tensors="pt")["input_ids"].to(DEVICE)
    qwen = parts["qwen"]
    text_emb = qwen.get_input_embeddings()(ids)
    embeddings = torch.cat([visual.to(text_emb.dtype), text_emb], dim=1)
    attention_mask = torch.ones(embeddings.shape[:2], dtype=torch.long, device=DEVICE)
    opts = dict(inputs_embeds=embeddings, attention_mask=attention_mask,
                max_new_tokens=parts["max_new_tokens"], do_sample=False,
                num_beams=1, use_cache=True,
                pad_token_id=parts["tokenizer"].pad_token_id,
                eos_token_id=parts["tokenizer"].eos_token_id)
    if DEVICE.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            generated_ids = qwen.generate(**opts)
    else:
        generated_ids = qwen.generate(**opts)
    return parts["tokenizer"].decode(generated_ids[0], skip_special_tokens=True).strip()
