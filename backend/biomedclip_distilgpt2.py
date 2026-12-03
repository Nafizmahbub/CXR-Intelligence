"""BioMedCLIP + DistilGPT2 inference; matches the supplied Kaggle training notebook.

This does not train any model. It requires the user's *own* best_model.pt and
saved tokenizer files in models/BioMedCLIP_DistilGPT2/.
"""

from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
import gc

import torch
from torch import nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "BioMedCLIP_DistilGPT2"
CHECKPOINT_PATH = MODEL_DIR / "best_model.pt"

BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DISTILGPT2_ID = "distilbert/distilgpt2"
PREFIX_LENGTH = 8
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class BiomedCLIPDistilGPT2(nn.Module):
    """State-dict structure copied from the trained architecture (not re-trained)."""

    def __init__(self, image_encoder, text_decoder, image_feature_dim=512, prefix_length=8):
        super().__init__()
        self.image_encoder = image_encoder
        self.text_decoder = text_decoder
        self.prefix_length = prefix_length
        self.hidden_size = text_decoder.config.n_embd
        self.projector = nn.Sequential(
            nn.Linear(image_feature_dim, self.hidden_size * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_size * 2, prefix_length * self.hidden_size),
        )
        self.prefix_norm = nn.LayerNorm(self.hidden_size)

    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        batch_size = pixel_values.size(0)
        image_features = self.image_encoder(pixel_values)
        prefix = self.projector(image_features).view(
            batch_size, self.prefix_length, self.hidden_size
        )
        prefix = self.prefix_norm(prefix)
        token_embeds = self.text_decoder.transformer.wte(input_ids)
        combined_embeds = torch.cat([prefix, token_embeds], dim=1)
        prefix_mask = torch.ones(
            (batch_size, self.prefix_length),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        combined_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        combined_labels = None
        if labels is not None:
            prefix_labels = torch.full(
                (batch_size, self.prefix_length),
                -100,
                dtype=labels.dtype,
                device=labels.device,
            )
            combined_labels = torch.cat([prefix_labels, labels], dim=1)
        return self.text_decoder(
            inputs_embeds=combined_embeds,
            attention_mask=combined_mask,
            labels=combined_labels,
            use_cache=False,
        )


@lru_cache(maxsize=1)
def load_biomedclip_distilgpt2():
    """Load the exact trained vision/decoder weights once per Streamlit process."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {CHECKPOINT_PATH}. "
            "Copy best_model.pt from your saved Kaggle output first."
        )

    try:
        from open_clip import create_model_from_pretrained
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "Missing model dependency. Activate your .venv and run: "
            "pip install open_clip_torch transformers"
        ) from exc

    # First use may download the public base-model architecture/weights; no training.
    base_biomedclip, image_preprocess = create_model_from_pretrained(BIOMEDCLIP_ID)
    encoder = base_biomedclip.visual
    del base_biomedclip

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR), use_fast=True, local_files_only=True
        )
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(
            f"Tokenizer files not loadable in {MODEL_DIR}. "
            "Copy tokenizer.json and tokenizer_config.json from the same trained model."
        ) from exc

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    decoder = AutoModelForCausalLM.from_pretrained(DISTILGPT2_ID)
    decoder.config.pad_token_id = tokenizer.pad_token_id
    decoder.config.use_cache = False

    model = BiomedCLIPDistilGPT2(
        image_encoder=encoder,
        text_decoder=decoder,
        image_feature_dim=512,
        prefix_length=PREFIX_LENGTH,
    )

    # The checkpoint contains training optimizer state too (~2GB total).
    # mmap=True avoids eagerly copying those unused optimizer tensors into RAM.
    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict.")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    gc.collect()

    model.to(DEVICE)
    model.eval()
    return model, tokenizer, image_preprocess


@torch.inference_mode()
def generate_biomedclip_report(
    image,
    max_new_tokens=120,
    repetition_penalty=1.12,
    no_repeat_ngram_size=4,
):
    """Image-only greedy decoding with conservative repetition controls.

    CXR_REPETITION_CONTROL_V1: decoding-only change. No training or weight edits.
    The model may still generate inaccurate findings or source-data 'xxxx' text.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be >= 1.0")
    if no_repeat_ngram_size < 2:
        raise ValueError("no_repeat_ngram_size must be >= 2")

    model, tokenizer, image_preprocess = load_biomedclip_distilgpt2()

    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")
    pixels = image_preprocess(image).unsqueeze(0).to(DEVICE)

    def autocast_ctx():
        if DEVICE.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    with autocast_ctx():
        features = model.image_encoder(pixels)
        prefix = model.projector(features).view(
            1, model.prefix_length, model.hidden_size
        )
        current_embeddings = model.prefix_norm(prefix)

    generated_ids = []
    n = no_repeat_ngram_size
    for _ in range(max_new_tokens):
        attention_mask = torch.ones(
            (1, current_embeddings.shape[1]),
            device=DEVICE,
            dtype=torch.long,
        )
        with autocast_ctx():
            output = model.text_decoder(
                inputs_embeds=current_embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            )

        # Adjust selection logits ONLY, never the model's trained weights.
        logits = output.logits[0, -1, :].float().clone()

        if generated_ids and repetition_penalty > 1.0:
            previously_used = torch.tensor(
                sorted(set(generated_ids)), device=logits.device, dtype=torch.long
            )
            original = logits[previously_used].clone()
            logits[previously_used] = torch.where(
                original < 0,
                original * repetition_penalty,
                original / repetition_penalty,
            )

        # Forbid the next token if it would create a previously seen n-gram.
        if len(generated_ids) >= n - 1:
            suffix = tuple(generated_ids[-(n - 1):])
            banned = set()
            for i in range(len(generated_ids) - n + 1):
                if tuple(generated_ids[i:i + n - 1]) == suffix:
                    banned.add(generated_ids[i + n - 1])
            for token_id in banned:
                if token_id != tokenizer.eos_token_id:
                    logits[token_id] = float("-inf")

        if not torch.isfinite(logits).any():
            break
        next_id = logits.argmax().reshape(1)
        token_id = int(next_id.item())
        if token_id == tokenizer.eos_token_id:
            break

        generated_ids.append(token_id)
        next_embed = model.text_decoder.transformer.wte(next_id).unsqueeze(1)
        current_embeddings = torch.cat(
            [current_embeddings, next_embed.to(current_embeddings.dtype)], dim=1
        )

    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

