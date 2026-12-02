"""Small diagnostic of a cached Qwen checkpoint, not a benchmark or training run."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from run_kaggle_3b import _supervised_suffix_logits
from riftlora.scale import generation


PROBES = [
    ("capital", "What is the capital of France?", "", "Paris."),
    ("flag", "What colors are on the United States of America flag?", "", "Red, white, blue"),
    ("arithmetic", "What is 2 + 2?", "", "4"),
    ("context", "In which city does Mira work?", "Mira lives in Paris and works in Lyon.", "Lyon"),
    ("sag", "Best Actor award in 27th Screen Actors Guild(SAG) Awards was given posthumously to whom?", "", "Chadwick Boseman for Black Bottom"),
    ("albion", "What was Britain called - before it was Britain", "", "Albion"),
]


@torch.inference_mode()
def measure(model, tokenizer, config, *, production_evaluator):
    model.eval()
    device = next(model.parameters()).device
    records, first_logits = [], []
    for index, (name, question, context, reference) in enumerate(PROBES):
        item = dict(instruction=question, context=context, response=reference,
                    category="closed_qa" if context else "open_qa", source_id=index)
        content = question + ("\n\nContext:\n" + context if context else "")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_dict=False)
        if prompt != generation.prompt_ids(tokenizer, item, config):
            raise ValueError("independent and production prompt IDs differ")
        target = tokenizer(reference, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        inputs = torch.tensor([prompt + target], device=device)
        labels = torch.tensor([[-100] * len(prompt) + target], device=device)
        attention = torch.ones_like(inputs)
        outputs = model(input_ids=inputs, attention_mask=attention, labels=labels, use_cache=False)
        nll = float(outputs.loss)
        first_logits.append(outputs.logits[0, len(prompt) - 1].float().cpu())
        del outputs
        if production_evaluator:
            metrics, details = generation.evaluate_generation(
                model, tokenizer, [item], dataset_config=config, max_length=256,
                batch_size=1, suffix_logits=_supervised_suffix_logits)
            record = details[0]
            record["full_teacher_forcing_nll"] = nll
            record["nll_abs_difference"] = abs(nll - metrics["nll"])
        else:
            ids = torch.tensor([prompt], device=device)
            generated = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                num_beams=1, max_new_tokens=config["max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=generation.stop_token_ids(model, tokenizer), use_cache=True,
            )[0, len(prompt):]
            record = dict(prediction=tokenizer.decode(generated, skip_special_tokens=True).strip(),
                          full_teacher_forcing_nll=nll, generated_tokens=len(generated))
        record.update(probe=name, instruction=question, context=context, reference=reference)
        records.append(record)
        print(f"  {name}: NLL={nll:.5f}, tokens={record['generated_tokens']}", flush=True)
    return records, first_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["nf4", "fp32"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(9201)
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = dict(revision=revision, local_files_only=True, low_cpu_mem_usage=True)
    if args.precision == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError("NF4 probe requires CUDA")
        kwargs.update(torch_dtype=torch.float16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True))
    else:
        kwargs.update(torch_dtype=torch.float32, device_map={"": "cpu"})
    print(f"Loading {args.precision} from pinned local cache", flush=True)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    config = dict(prompt_format="chat_v1", max_prompt_tokens=192, max_response_tokens=64,
                  max_new_tokens=args.max_new_tokens)
    report = dict(model=name, revision=revision, precision=args.precision,
                  device=str(next(model.parameters()).device), dataset_config=config,
                  purpose="Six manually selected diagnostic probes, not a representative evaluation or confirmation.",
                  packages={p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "bitsandbytes")},
                  stages={}, comparisons={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous_logits = previous_records = None
    stages = ["clean", "prepared", "peft_zero"] if args.precision == "nf4" else ["clean"]
    for stage in stages:
        if stage == "prepared":
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        elif stage == "peft_zero":
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(
                r=8, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                bias="none", task_type="CAUSAL_LM"))
            model.config.use_cache = False
            b_parameters = [p for n, p in model.named_parameters() if "lora_B" in n]
            if not b_parameters or any(torch.count_nonzero(p).item() for p in b_parameters):
                raise ValueError("initial adapter contribution is not zero")
        started = time.perf_counter()
        print(stage, flush=True)
        records, logits = measure(model, tokenizer, config, production_evaluator=stage == "peft_zero")
        report["stages"][stage] = dict(rows=records, seconds=time.perf_counter() - started)
        if previous_logits is not None:
            report["comparisons"][stage + "_vs_previous"] = {
                "same_prediction_count": sum(a["prediction"] == b["prediction"] for a, b in zip(records, previous_records)),
                "maximum_first_token_logit_difference": max(float((a - b).abs().max()) for a, b in zip(logits, previous_logits)),
                "maximum_full_nll_difference": max(abs(a["full_teacher_forcing_nll"] - b["full_teacher_forcing_nll"])
                                                   for a, b in zip(records, previous_records)),
            }
        previous_logits, previous_records = logits, records
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    main()
