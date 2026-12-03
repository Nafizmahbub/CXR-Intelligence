from pathlib import Path
import json

import torch
from PIL import Image
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel

from backend.model_loader import (
    load_vision_components,
    encode_single_image,
    MODEL_DIR,
    CONFIG_PATH
)

DEVICE = torch.device("cpu")

_VISION_CACHE = None
_TEXT_CACHE = None


def load_text_components():
    global _TEXT_CACHE

    if _TEXT_CACHE is not None:
        return _TEXT_CACHE

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    tokenizer_dir = MODEL_DIR / "tokenizer"
    lora_dir = MODEL_DIR / "qwen_lora"

    if not tokenizer_dir.exists():
        raise FileNotFoundError(f"Missing tokenizer folder: {tokenizer_dir}")

    if not lora_dir.exists():
        raise FileNotFoundError(f"Missing LoRA folder: {lora_dir}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir,
        use_fast=True
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Tokenizer loaded.")

    qwen_id = config["qwen_id"]
    qwen_revision = config["qwen_revision"]

    print("Loading Qwen base model...")

    load_mode = "4bit-cpu"

    try:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            qwen_id,
            revision=qwen_revision,
            quantization_config=quant_config,
            device_map={"": "cpu"},
            low_cpu_mem_usage=True
        )

        load_mode = "4bit-cpu"
        print("Qwen loaded in 4-bit CPU mode.")

    except Exception as exc:
        raise RuntimeError(
            "DenseNet Qwen 4-bit CPU loading failed. A full float32 retry is disabled "
            "to avoid exhausting local computer RAM. Original error: " + str(exc)
        ) from exc

    print("Loading LoRA adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        lora_dir,
        is_trainable=False
    )

    model.eval()

    print("LoRA adapter loaded.")

    _TEXT_CACHE = {
        "tokenizer": tokenizer,
        "model": model,
        "config": config,
        "load_mode": load_mode
    }

    return _TEXT_CACHE


def load_all_components():
    global _VISION_CACHE

    if _VISION_CACHE is None or _TEXT_CACHE is None:
        import psutil
        available = psutil.virtual_memory().available / (1024 ** 3)
        if available < 4.5:
            raise RuntimeError(
                f"DenseNet was not loaded: {available:.1f} GiB RAM available; "
                "at least 4.5 GiB is required by the loading safety check. "
                "Close heavy apps and retry, or use GPU inference."
            )
    if _VISION_CACHE is None:
        _VISION_CACHE = load_vision_components()

    text_components = load_text_components()

    return {
        "vision": _VISION_CACHE,
        "text": text_components
    }


@torch.inference_mode()
def generate_report(image_path):
    bundle = load_all_components()

    vision = bundle["vision"]
    text = bundle["text"]

    tokenizer = text["tokenizer"]
    model = text["model"]
    config = text["config"]

    if not isinstance(image_path, Image.Image):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    print("Encoding X-ray image...")
    visual_tokens = encode_single_image(image, vision)

    prompt = config["prompt"]

    prompt_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    )

    prompt_ids = prompt_inputs["input_ids"].to(DEVICE)

    embedding_layer = model.get_input_embeddings()
    prompt_embeds = embedding_layer(prompt_ids)

    visual_tokens = visual_tokens.to(prompt_embeds.dtype)

    inputs_embeds = torch.cat(
        [visual_tokens, prompt_embeds],
        dim=1
    )

    attention_mask = torch.ones(
        (inputs_embeds.shape[0], inputs_embeds.shape[1]),
        dtype=torch.long,
        device=DEVICE
    )

    print("Generating report...")

    output_ids = model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=30,
        do_sample=False,
        num_beams=1,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    decoded = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()

    prompt_clean = prompt.strip()

    if decoded.startswith(prompt_clean):
        decoded = decoded[len(prompt_clean):].strip()

    return decoded