"""Loads the fine-tuned Qwen detective model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from config import BASE_MODEL, ADAPTER_PATH


def load_model():
    """Load the base model + LoRA adapters. Returns (model, tokenizer, device)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_PATH)
    # Fold the LoRA weights into the base model. Same outputs, but each layer no
    # longer computes the adapter separately, which is noticeably faster on CPU.
    model = model.merge_and_unload()
    model = model.to(device)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded: {param_count:,} parameters")

    return model, tokenizer, device