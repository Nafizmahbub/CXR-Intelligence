"""Original Microsoft BioMedCLIP (ViT + PubMedBERT) zero-shot image/text similarity.

IMPORTANT: This foundation model is NOT a report-generation model, and scores are
NOT disease probabilities or validated diagnoses. Fixed candidate prompts are
provided solely to demonstrate image/text retrieval as a capstone baseline.
"""
from __future__ import annotations

from functools import lru_cache
from PIL import Image
import torch
import torch.nn.functional as F

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

# These are fixed, example text descriptions, NOT labels learned for this task.
# Scores depend on the candidate pool and prompt wording.
CANDIDATES = (
    ("No acute cardiopulmonary abnormality", "a frontal chest radiograph with clear lungs, normal heart size, and no acute cardiopulmonary abnormality"),
    ("Enlarged cardiac silhouette", "a chest radiograph showing an enlarged cardiac silhouette and cardiomegaly"),
    ("Pleural effusion", "a chest radiograph showing pleural effusion and blunting of the costophrenic angle"),
    ("Pneumothorax", "a chest radiograph showing pneumothorax with a visible pleural line"),
    ("Pulmonary consolidation", "a chest radiograph showing focal airspace consolidation in a lung"),
    ("Atelectasis", "a chest radiograph showing linear atelectasis and partial lung collapse"),
    ("Pulmonary edema", "a chest radiograph showing bilateral pulmonary edema with pulmonary vascular congestion"),
    ("Pulmonary hyperinflation", "a chest radiograph with hyperinflated lungs and flattened diaphragms"),
    ("Pulmonary nodule", "a chest radiograph showing a focal pulmonary nodule"),
)


def _ram_guard(min_free_gib=2.5):
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("psutil is required for the baseline memory safety check.") from exc
    free = psutil.virtual_memory().available / (1024 ** 3)
    if free < min_free_gib:
        raise RuntimeError(
            f"Original BioMedCLIP baseline not loaded: {free:.1f} GiB free RAM, "
            f"minimum safety threshold {min_free_gib:.1f} GiB. "
            "Close heavy apps, restart Streamlit and test the baseline alone."
        )


@lru_cache(maxsize=1)
def _load():
    # No Qwen weights or the user's trained model checkpoints are loaded here.
    _ram_guard()
    try:
        import open_clip
    except ImportError as exc:
        raise RuntimeError("open_clip_torch is needed for original BioMedCLIP baseline.") from exc

    try:
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_ID)
        tokenizer = open_clip.get_tokenizer(MODEL_ID)
    except Exception as exc:
        raise RuntimeError(
            "Cannot load pretrained Microsoft BioMedCLIP. Check internet/HF cache "
            "(HF_HOME=E:\\HF_CACHE) and try again. Original models were not changed."
        ) from exc
    model = model.to("cpu").eval()
    texts = [prompt for _, prompt in CANDIDATES]
    with torch.inference_mode():
        tokens = tokenizer(texts)
        text_features = model.encode_text(tokens.to("cpu"))
        text_features = F.normalize(text_features.float(), dim=-1)
    return model, preprocess, text_features


@torch.inference_mode()
def rank_biomedclip_descriptions(image, top_k=5):
    """Return top candidates ranked by cosine similarity to uploaded X-ray."""
    model, preprocess, text_features = _load()
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        with Image.open(image) as im:
            image = im.convert("RGB")
    pixels = preprocess(image).unsqueeze(0).to("cpu")
    image_features = F.normalize(model.encode_image(pixels).float(), dim=-1)
    scores = (image_features @ text_features.T).squeeze(0)
    if scores.numel() != len(CANDIDATES) or not torch.isfinite(scores).all().item():
        raise RuntimeError("Unexpected/non-finite BioMedCLIP cosine similarity results.")
    count = max(1, min(int(top_k), len(CANDIDATES)))
    indices = torch.argsort(scores, descending=True)[:count].tolist()
    return [
        {"label": CANDIDATES[i][0], "score": float(scores[i].item())}
        for i in indices
    ]
