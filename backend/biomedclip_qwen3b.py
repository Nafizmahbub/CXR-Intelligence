"""Research-only live chest X-ray inference for the user's trained BioMedCLIP + Qwen2.5-3B.

Exact MultiViewVisualAdapter architecture and prompt copied from the provided Kaggle
notebook. It requires SAVED LoRA and visual adapter weights; no training is performed.
All loading is lazy. CPU uses 4-bit only, NEVER falls back to float32 3B loading.
This module does not alter any other model, checkpoint, or Streamlit page.
"""
from __future__ import annotations

import gc
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "BioMedCLIP_Qwen3B" / "best"
LORA_DIR = MODEL_DIR / "qwen_lora"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"
VISUAL_ADAPTER_PATH = MODEL_DIR / "visual_adapter_only.pt"
BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
PROMPT = "Generate a concise chest X-ray radiology report based on the visual features.\nReport:"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def missing_checkpoint_files() -> list[str]:
    required = [
        LORA_DIR / "adapter_config.json",
        LORA_DIR / "adapter_model.safetensors",
        TOKENIZER_DIR / "tokenizer_config.json",
        VISUAL_ADAPTER_PATH,
    ]
    # Both fast & slow tokenizer files are supported, but require one.
    if not ((TOKENIZER_DIR / "tokenizer.json").is_file() or
            (TOKENIZER_DIR / "vocab.json").is_file()):
        required.append(TOKENIZER_DIR / "tokenizer.json")
    return [str(p) for p in required if not p.is_file()]


class MultiViewVisualAdapter(nn.Module):
    """Matches the exact notebook definition; 512D BiomedCLIP -> 16 Qwen tokens."""
    def __init__(self, feature_dim=512, qwen_hidden_size=2048, num_visual_tokens=16):
        super().__init__()
        self.num_visual_tokens = num_visual_tokens
        self.qwen_hidden_size = qwen_hidden_size
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.fusion_gate = nn.Sequential(
            nn.Linear((feature_dim * 2) + 1, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 1),
            nn.Sigmoid(),
        )
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, qwen_hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(qwen_hidden_size, qwen_hidden_size),
        )
        self.token_weights = nn.Linear(feature_dim, num_visual_tokens)
        self.token_offsets = nn.Parameter(
            torch.randn(1, num_visual_tokens, qwen_hidden_size) * 0.02
        )
        self.output_norm = nn.LayerNorm(qwen_hidden_size)

    def forward(self, feature_1, feature_2, has_second_image):
        feature_1 = self.feature_norm(feature_1)
        feature_2 = self.feature_norm(feature_2)
        second_mask = has_second_image.float().view(-1, 1)
        gate_input = torch.cat([feature_1, feature_2, second_mask], dim=-1)
        gate = self.fusion_gate(gate_input)
        two_view_fused = gate * feature_1 + (1.0 - gate) * feature_2
        fused_feature = (second_mask * two_view_fused +
                         (1.0 - second_mask) * feature_1)
        base_embedding = self.projector(fused_feature).unsqueeze(1)
        token_weights = torch.sigmoid(self.token_weights(fused_feature)).unsqueeze(-1)
        visual_tokens = base_embedding + token_weights * self.token_offsets
        visual_tokens = self.output_norm(visual_tokens)
        return visual_tokens, gate.squeeze(-1)


def _cpu_ram_guard(min_available_gib=4.5):
    """Avoid known catastrophic paging; check *before* any heavy pretrained load."""
    if DEVICE.type != "cpu":
        return
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Install psutil to enable safe CPU RAM verification.") from exc
    free_gib = psutil.virtual_memory().available / 1024**3
    if free_gib < min_available_gib:
        raise RuntimeError(
            f"BioMedCLIP+Qwen3B live inference was NOT started: {free_gib:.1f} GiB "
            f"RAM available; conservative safety threshold is {min_available_gib:.1f} GiB. "
            "The trained checkpoint is safe. Do not lower the guard without a "
            "controlled memory test; no float32 fallback will be used."
        )


@lru_cache(maxsize=1)
def load_biomedclip_qwen3b():
    missing = missing_checkpoint_files()
    if missing:
        raise FileNotFoundError(
            "BioMedCLIP+Qwen3B TRAINED weights have not been provided. "
            "Required under models/BioMedCLIP_Qwen3B/best: " + "; ".join(missing)
        )
    _cpu_ram_guard()
    # These imports are lazy so that the other Streamlit models don't use more RAM.
    import open_clip
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=(torch.float16 if DEVICE.type == "cuda" else torch.float32),
    )
    try:
        model = AutoPeftModelForCausalLM.from_pretrained(
            str(LORA_DIR),
            quantization_config=quant,
            device_map={"": 0 if DEVICE.type == "cuda" else "cpu"},
            dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            is_trainable=False,
        )
    except Exception as exc:
        # Intentional: no unquantized retry; can exhaust 16GB RAM.
        gc.collect()
        raise RuntimeError(
            "4-bit loading of Qwen2.5-3B failed on this machine. "
            "Float32 fallback is disabled to protect RAM. Original error: " + str(exc)
        ) from exc
    model.eval()
    model.config.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR), local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    visual_model, _, preprocess = open_clip.create_model_and_transforms(BIOMEDCLIP_ID)
    visual = visual_model.visual.eval().to(DEVICE)
    visual.requires_grad_(False)
    del visual_model
    adapter = MultiViewVisualAdapter(
        feature_dim=512,
        qwen_hidden_size=model.config.hidden_size,
        num_visual_tokens=16,
    )
    # Accept ONLY the lightweight weights-only checkpoint made by notebook cell 18.
    state = torch.load(VISUAL_ADAPTER_PATH, map_location="cpu", weights_only=True)
    if "visual_adapter_state_dict" not in state:
        raise RuntimeError("visual_adapter_only.pt is missing visual_adapter_state_dict")
    adapter.load_state_dict(state["visual_adapter_state_dict"], strict=True)
    adapter.eval().to(DEVICE)
    del state
    return dict(qwen=model, tokenizer=tokenizer, visual=visual,
                preprocess=preprocess, adapter=adapter)


@torch.inference_mode()
def generate_biomedclip_qwen3b_report(image, max_new_tokens=120):
    """True *new-image* inference; a missing second view is masked as in training."""
    components = load_biomedclip_qwen3b()
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        with Image.open(image) as f:
            image = f.convert("RGB")
    pixels = components["preprocess"](image).unsqueeze(0).to(DEVICE)
    features = components["visual"](pixels).float()
    if tuple(features.shape) != (1, 512):
        raise RuntimeError(f"Unexpected BioMedCLIP feature shape: {tuple(features.shape)}")
    visual_tokens, _ = components["adapter"](
        features, features, torch.zeros(1, device=DEVICE)
    )
    token_ids = components["tokenizer"](
        PROMPT, add_special_tokens=False, return_tensors="pt"
    )["input_ids"].to(DEVICE)
    qwen = components["qwen"]
    prompt_embeds = qwen.get_input_embeddings()(token_ids)
    input_embeds = torch.cat([visual_tokens.to(prompt_embeds.dtype), prompt_embeds], dim=1)
    attn_mask = torch.ones(input_embeds.shape[:2], dtype=torch.long, device=DEVICE)
    ids = qwen.generate(
        inputs_embeds=input_embeds,
        attention_mask=attn_mask,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=2,
        eos_token_id=components["tokenizer"].eos_token_id,
        pad_token_id=components["tokenizer"].pad_token_id,
        use_cache=True,
    )
    return components["tokenizer"].decode(ids[0], skip_special_tokens=True).strip()
