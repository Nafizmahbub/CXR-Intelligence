"""BioViL-T + Qwen2.5-3B live chest X-ray report inference.

Architecture, vision preprocessing, spatial-prefix mask, and generation settings
are reproduced from the user's biovil-t-qwen3b.ipynb (epoch 3). No retraining,
no test-image lookup, and no fabricated fallback reports. The bundled official
Microsoft BioViL-T vision code is included separately under its MIT license.
"""
from __future__ import annotations

import gc
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
BEST = ROOT / "models" / "BioViLT_Qwen3B" / "best"
CONFIG = BEST / "config.json"
LORA = BEST / "qwen_lora"
TOKENIZER = BEST / "tokenizer"
ADAPTER_WEIGHTS = BEST / "visual_adapter.pt"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EXPECTED_PROMPT = "Generate a concise chest X-ray radiology report based on the visual features.\nReport:"


class SpatialVisualAdapter(nn.Module):
    """Exact 10-tensor 4x4-region adapter from the uploaded BioViL-T notebook."""

    def __init__(self, dim=128, hidden=2048, grid_size=4):
        super().__init__()
        self.dim = dim
        self.patches = grid_size ** 2
        self.norm = nn.LayerNorm(dim)
        self.project = nn.Sequential(
            nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, hidden)
        )
        self.spatial = nn.Parameter(torch.randn(1, self.patches, hidden) * 0.02)
        self.view = nn.Parameter(torch.randn(2, 1, hidden) * 0.02)
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, f1, f2, second):
        assert f1.ndim == 3 and f1.shape[1:] == (self.patches, self.dim)
        assert f2.shape == f1.shape
        assert second.numel() == len(f1)
        first = self.output_norm(self.project(self.norm(f1)) + self.spatial + self.view[0])
        second_tokens = self.output_norm(self.project(self.norm(f2)) + self.spatial + self.view[1])
        second_mask = second.reshape(-1, 1).to(device=f1.device, dtype=torch.long).expand(-1, self.patches)
        visual_mask = torch.cat([torch.ones_like(second_mask), second_mask], dim=1)
        visual = torch.cat([first, second_tokens], dim=1)
        return visual * visual_mask.unsqueeze(-1).to(visual.dtype), visual_mask


def _check_memory(min_available_gib=4.5):
    if DEVICE.type == "cuda":
        return
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("psutil is needed for BioViL-T CPU memory safety checks.") from exc
    available = psutil.virtual_memory().available / 1024 ** 3
    if available < min_available_gib:
        raise RuntimeError(
            f"BioViL-T + Qwen3B NOT started: {available:.1f} GiB available RAM; "
            f"minimum safety threshold is {min_available_gib:.1f} GiB. "
            "Close VS Code/ChatGPT/Desktop apps, restart Streamlit and select only "
            "BioViL-T + Qwen-3B. Do not lower this limit."
        )


def _validated_config():
    required_files = (
        CONFIG, LORA / "adapter_config.json", LORA / "adapter_model.safetensors",
        TOKENIZER / "tokenizer_config.json", TOKENIZER / "tokenizer.json", ADAPTER_WEIGHTS,
    )
    missing = [str(p) for p in required_files if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("BioViL-T trained checkpoint is incomplete: " + "; ".join(missing))
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    expected = {
        "encoder": "biovil_t", "encoder_dim": 128, "encoder_frozen": True,
        "adapter": "spatial_patch_mlp_v1", "grid_size": 4,
        "feature_kind": "projected_patch_embeddings", "tokens": 32,
        "qwen_id": "Qwen/Qwen2.5-3B", "prompt": EXPECTED_PROMPT,
        "missing_second_view": "masked tokens with cumulative position IDs",
    }
    bad = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
    if bad:
        raise RuntimeError("BioViL-T training config mismatch: " + repr(bad))
    vision = cfg.get("visual_source", {})
    if vision.get("weights_filename") != "biovil_t_image_model_proj_size_128.pt":
        raise RuntimeError("Unexpected BioViL-T vision checkpoint name")
    if vision.get("weights_md5") != "a83080e2f23aa584a4f2b24c39b1bb64":
        raise RuntimeError("Unexpected BioViL-T vision checkpoint hash")
    return cfg


def _read_image(image):
    """Match notebook load_biovil_image: per-image min/max, grayscale, uint8."""
    if isinstance(image, Image.Image):
        im = image.copy()
    else:
        with Image.open(image) as file:
            im = file.copy()
    if im.mode == "P":
        im = im.convert("RGB")
    if im.mode not in {"L", "I", "I;16", "I;16B", "I;16L", "F", "RGB", "RGBA"}:
        raise ValueError("Unsupported BioViL-T image mode: " + im.mode)
    values = np.asarray(im).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("X-ray image has non-finite pixel values")
    values -= values.min()
    peak = float(values.max())
    if peak <= 0:
        raise ValueError("Constant image: cannot perform notebook's intensity scaling")
    values /= peak
    values *= 255
    return Image.fromarray(values.astype(np.uint8)).convert("L")


@lru_cache(maxsize=1)
def load_biovilt_qwen3b():
    cfg = _validated_config()
    _check_memory()

    # Use an explicit E:-project cache for the large official vision weights.
    from huggingface_hub import hf_hub_download
    from capstone_biovil_image.image.data.transforms import create_chest_xray_transform_for_inference
    from capstone_biovil_image.image.model.model import ImageModel
    from capstone_biovil_image.image.model.types import ImageEncoderType

    prov = cfg["visual_source"]
    weights_path = hf_hub_download(
        repo_id=prov["weights_repo"],
        filename=prov["weights_filename"],
        revision=prov["weights_revision"],
        cache_dir=str(ROOT / "models" / "_biovilt_hf_cache"),
    )
    with open(weights_path, "rb") as handle:
        actual_md5 = hashlib.file_digest(handle, "md5").hexdigest()
    if actual_md5 != prov["weights_md5"]:
        raise RuntimeError("Official BioViL-T vision weights checksum mismatch")

    visual = ImageModel(
        img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE,
        joint_feature_size=128, freeze_encoder=True, pretrained_model_path=None,
    )
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    visual.load_state_dict(state, strict=True)
    del state
    visual.requires_grad_(False).eval().to(DEVICE)
    transform = create_chest_xray_transform_for_inference(resize=512, center_crop_size=448)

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
            str(LORA), quantization_config=quant,
            device_map={"": 0 if DEVICE.type == "cuda" else "cpu"},
            dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True, is_trainable=False,
        )
    except Exception as exc:
        gc.collect()
        raise RuntimeError(
            "BioViL-T 4-bit Qwen load failed. The full-precision 3B fallback is "
            f"disabled to protect local computer RAM/C: pagefile. Error: {exc}"
        ) from exc
    qwen.eval()
    qwen.config.use_cache = True
    if int(qwen.config.hidden_size) != 2048:
        raise RuntimeError("BioViL-T adapter requires Qwen hidden size 2048")

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    adapter = SpatialVisualAdapter(dim=128, hidden=2048, grid_size=4)
    stored = torch.load(ADAPTER_WEIGHTS, map_location="cpu", weights_only=True)
    adapter.load_state_dict(stored, strict=True)
    del stored
    adapter.eval().to(DEVICE)
    return dict(qwen=qwen, visual=visual, adapter=adapter, tokenizer=tokenizer,
                transform=transform, prompt=cfg["prompt"], max_new_tokens=cfg["max_new_tokens"])


@torch.inference_mode()
def generate_biovilt_qwen3b_report(image):
    """Generate from one newly uploaded X-ray, with missing second view masked."""
    parts = load_biovilt_qwen3b()
    xray = _read_image(image)
    inp = parts["transform"](xray).unsqueeze(0).to(device=DEVICE, dtype=torch.float32)
    if tuple(inp.shape) != (1, 3, 448, 448):
        raise RuntimeError(f"Unexpected BioViL-T input shape {tuple(inp.shape)}")
    output = parts["visual"](inp)
    patches = output.projected_patch_embeddings
    if patches.ndim != 4 or patches.shape[1] != 128 or min(patches.shape[-2:]) < 4:
        raise RuntimeError(f"Unexpected BioViL-T projected patches: {tuple(patches.shape)}")
    f1 = F.adaptive_avg_pool2d(patches, (4, 4)).flatten(2).transpose(1, 2).contiguous().float()
    f2 = f1
    second = torch.zeros(1, device=DEVICE, dtype=torch.float32)
    visual, visual_mask = parts["adapter"](f1, f2, second)
    tokenizer, qwen = parts["tokenizer"], parts["qwen"]
    ids = tokenizer(parts["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(DEVICE)
    text = qwen.get_input_embeddings()(ids)
    embeddings = torch.cat([visual.to(text.dtype), text], dim=1)
    attention = torch.cat([visual_mask.long(), torch.ones_like(ids, dtype=torch.long)], dim=1)
    if DEVICE.type == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = qwen.generate(inputs_embeds=embeddings, attention_mask=attention,
                                   max_new_tokens=int(parts["max_new_tokens"]), do_sample=False,
                                   num_beams=1, use_cache=True, pad_token_id=tokenizer.pad_token_id,
                                   eos_token_id=tokenizer.eos_token_id)
    else:
        tokens = qwen.generate(inputs_embeds=embeddings, attention_mask=attention,
                               max_new_tokens=int(parts["max_new_tokens"]), do_sample=False,
                               num_beams=1, use_cache=True, pad_token_id=tokenizer.pad_token_id,
                               eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
