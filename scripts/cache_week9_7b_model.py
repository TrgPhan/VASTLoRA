"""Download and validate the exact frozen Week 9 7B model before concurrent jobs."""
from __future__ import annotations

import gc
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_kaggle_3b
import run_week9_generation


def main() -> None:
    matrix = run_week9_generation.load_matrix(profile="qwen7b-rift-diagnostics")
    _, _, config, _ = next(run_week9_generation.specs(matrix, ROOT / "outputs/model_cache_probe"))
    model_config = config["model"]
    print(
        f"Caching and validating {model_config['name']} at {model_config['revision']}",
        flush=True,
    )
    tokenizer, model = run_kaggle_3b._load_model(config)
    if tokenizer.pad_token_id is None:
        raise RuntimeError("tokenizer has no padding token after production model setup")
    device = model.get_input_embeddings().weight.device
    allocated = torch.cuda.memory_allocated() / 2**30
    reserved = torch.cuda.memory_reserved() / 2**30
    print(
        {
            "device": str(device),
            "allocated_GiB": allocated,
            "reserved_GiB": reserved,
            "load_in_4bit": model_config["load_in_4bit"],
            "gradient_checkpointing": model_config.get("gradient_checkpointing"),
        },
        flush=True,
    )
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
