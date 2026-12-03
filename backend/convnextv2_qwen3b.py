"""ConvNeXtV2 + Qwen2.5-3B live CXR inference, from the user's Kaggle notebook.

Uses the user's trained QLoRA and visual adapter. Lazy loading, no retraining,
no saved-prediction substitutes, no float32 fallback for the 3B language model.
Does not alter other backend modules, model checkpoints, or Streamlit code.
"""
from __future__ import annotations

import gc
from functools import lru_cache
from pathlib import Path

from PIL import Image
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "ConvNeXtV2_Qwen3B" / "best"
LORA_DIR = MODEL_DIR / "qwen_lora"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"
VISUAL_ADAPTER_PATH = MODEL_DIR / "visual_adapter_only.pt"
CONVNEXTV2_ID = "facebook/convnextv2-base-22k-224"
PROMPT = "Generate a concise chest X-ray radiology report based on the visual features.\nReport:"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def missing_checkpoint_files() -> list[str]:
    required = [
        LORA_DIR / "adapter_config.json",
        LORA_DIR / "adapter_model.safetensors",
        TOKENIZER_DIR / "tokenizer_config.json",
        TOKENIZER_DIR / "tokenizer.json",
        VISUAL_ADAPTER_PATH,
    ]
    return [str(f) for f in required if not f.is_file()]


class MultiViewVisualAdapter(nn.Module):
    """Exact notebook class: 1024D features, 2048D hidden, 16 visual tokens."""

    def __init__(self, feature_dim=1024, qwen_hidden_size=2048, num_visual_tokens=16):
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
        second_mask = has_second_image.to(dtype=feature_1.dtype).view(-1, 1)
        gate_input = torch.cat([feature_1, feature_2, second_mask], dim=-1)
        gate = self.fusion_gate(gate_input)
        two_view_fused = gate * feature_1 + (1.0 - gate) * feature_2
        fused_feature = second_mask * two_view_fused + (1.0 - second_mask) * feature_1
        base_embedding = self.projector(fused_feature).unsqueeze(1)
        token_weights = torch.sigmoid(self.token_weights(fused_feature)).unsqueeze(-1)
        visual_tokens = self.output_norm(base_embedding + token_weights * self.token_offsets)
        return visual_tokens, gate.squeeze(-1)


def _check_ram(min_available_gib=4.5):
    if DEVICE.type == "cuda":
        return
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("psutil is required for the CPU RAM safety check.") from exc
    free_gib = psutil.virtual_memory().available / (1024 ** 3)
    if free_gib < min_available_gib:
        raise RuntimeError(
            f"ConvNeXtV2 + Qwen3B was not loaded: available RAM {free_gib:.1f} GiB "
            f"is below safety limit {min_available_gib:.1f} GiB. "
            "Stop Streamlit, close heavy apps, restart Streamlit, and run only this model. "
            "Do not disable this RAM guard or force a float32 load."
        )


@lru_cache(maxsize=1)
def load_convnextv2_qwen3b():
    missing = missing_checkpoint_files()
    if missing:
        raise FileNotFoundError("Model 5 trained checkpoint missing: " + "; ".join(missing))
    _check_ram()

    # Deliberately lazy: the other working models import no ConvNeXtV2/Qwen weights.
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoImageProcessor, AutoTokenizer, BitsAndBytesConfig, ConvNextV2Model

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=(torch.float16 if DEVICE.type == "cuda" else torch.float32),
    )
    try:
        qwen = AutoPeftModelForCausalLM.from_pretrained(
            str(LORA_DIR),
            quantization_config=quant,
            device_map={"": 0 if DEVICE.type == "cuda" else "cpu"},
            dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            is_trainable=False,
        )
    except Exception as exc:
        gc.collect()
        raise RuntimeError(
            "Qwen2.5-3B 4-bit load failed; float32 fallback is disabled to protect "
            "the 16GB local computer. Original error: " + str(exc)
        ) from exc
    qwen.eval()
    qwen.config.use_cache = True

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    processor = AutoImageProcessor.from_pretrained(CONVNEXTV2_ID)
    encoder = ConvNextV2Model.from_pretrained(CONVNEXTV2_ID).to(DEVICE).eval()
    encoder.requires_grad_(False)
    visual_dim = int(encoder.config.hidden_sizes[-1])
    hidden_dim = int(qwen.config.hidden_size)
    if visual_dim != 1024 or hidden_dim != 2048:
        raise RuntimeError(f"Encoder/Qwen feature mismatch: {visual_dim} -> {hidden_dim}")

    adapter = MultiViewVisualAdapter(
        feature_dim=visual_dim, qwen_hidden_size=hidden_dim, num_visual_tokens=16
    )
    # The Model 5 ZIP stores a bare OrderedDict, not a training_state wrapper.
    state = torch.load(VISUAL_ADAPTER_PATH, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "token_offsets" not in state:
        raise RuntimeError("visual_adapter_only.pt has an unexpected checkpoint format")
    adapter.load_state_dict(state, strict=True)
    del state
    adapter = adapter.eval().to(DEVICE)
    return dict(qwen=qwen, tokenizer=tokenizer, encoder=encoder,
                processor=processor, adapter=adapter)


@torch.inference_mode()
def generate_convnextv2_qwen3b_report(image, max_new_tokens=120):
    """Generate a fresh report from uploaded X-ray pixels; single-view mask=0."""
    components = load_convnextv2_qwen3b()
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        with Image.open(image) as im:
            image = im.convert("RGB")

    pixel_values = components["processor"](
        images=image, return_tensors="pt"
    )["pixel_values"].to(DEVICE)
    features = components["encoder"](pixel_values=pixel_values).pooler_output.float()
    if tuple(features.shape) != (1, 1024):
        raise RuntimeError(f"Unexpected ConvNeXtV2 feature size: {tuple(features.shape)}")
    # The notebook duplicates first view when second is absent and supplies mask 0.
    tokens, _ = components["adapter"](
        features, features, torch.zeros(1, device=DEVICE, dtype=torch.float32)
    )
    tokenizer = components["tokenizer"]
    prompt_ids = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt")["input_ids"].to(DEVICE)
    qwen = components["qwen"]
    prompt_embeds = qwen.get_input_embeddings()(prompt_ids)
    inputs_embeds = torch.cat([tokens.to(prompt_embeds.dtype), prompt_embeds], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], device=DEVICE, dtype=torch.long)
    generated_ids = qwen.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
