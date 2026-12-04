"""GPU Training Suite 2: Fine-Tune `Qwen/Qwen2.5-7B-Instruct` LoRA on Catalysis Intent SFT Corpus
and Evaluate Before vs After vs GPT-4o-mini Baseline on the 30-Case Held-Out `eval_set.jsonl`.

Uses native PyTorch + HuggingFace `transformers` + `peft` with assistant-only loss masking:
  - Automatically runs native `bfloat16` LoRA on >= 22 GB VRAM GPUs (L40S 48GB, A100, H100, Blackwell 97GB)
  - Automatically switches to 4-bit NF4 QLoRA on smaller GPUs (< 22 GB VRAM)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chatdft.ml.intent_eval import aggregate, load_eval_set  # noqa: E402
from chatdft.ml.intent_eval import run as run_eval  # noqa: E402
from chatdft.ml.intent_prompt import INTENT_SYSTEM_PROMPT  # noqa: E402
from training.build_intent_sft_corpus import generate_sft_examples  # noqa: E402

BASE_MODEL_ID = os.environ.get("CHATDFT_BASE_LLM", "Qwen/Qwen2.5-7B-Instruct")


class AssistantMaskedSFTDataset(Dataset):
    """Tokenizes (system, user, assistant) chat messages and masks loss (-100) on prompt tokens."""

    def __init__(self, examples: List[Dict[str, Any]], tokenizer: Any, max_len: int = 1536):
        self.items: List[Dict[str, torch.Tensor]] = []
        for ex in examples:
            msgs = ex["messages"]
            prompt_msgs = msgs[:-1]
            prompt_txt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = list(tokenizer(prompt_txt, add_special_tokens=False)["input_ids"])
            full_ids = list(tokenizer(full_txt, add_special_tokens=False)["input_ids"])
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            n_prompt = min(len(prompt_ids), len(full_ids))
            labels = [-100] * n_prompt + full_ids[n_prompt:]
            self.items.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.items[idx]


def _collate_padded(batch: List[Dict[str, torch.Tensor]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_l = max(x["input_ids"].shape[0] for x in batch)
    inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), max_l), dtype=torch.long)
    lbl = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        L = item["input_ids"].shape[0]
        inp[i, :L] = item["input_ids"]
        att[i, :L] = 1
        lbl[i, :L] = item["labels"]
    return {"input_ids": inp, "attention_mask": att, "labels": lbl}


def _extract_json_obj(raw_text: str) -> Dict[str, Any]:
    s = raw_text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1]
        if s.endswith("```"):
            s = s[:-3].strip()
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start : end + 1]
    try:
        return json.loads(s)
    except Exception as exc:
        return {"_error": f"JSONDecodeError: {exc}"}


@torch.no_grad()
def evaluate_model_on_benchmark(model: Any, tokenizer: Any, eval_cases: List[Any]) -> Dict[str, Any]:
    """Run zero-temperature greedy decoding on all 30 held-out eval cases and score via harness."""
    model.eval()
    dev = next(model.parameters()).device

    def _predictor(query: str) -> Dict[str, Any]:
        msgs = [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        prompt_txt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        enc = tokenizer(prompt_txt, return_tensors="pt", add_special_tokens=False)
        prompt_ids = enc["input_ids"].to(dev)
        attention_mask = enc["attention_mask"].to(dev)
        gen = model.generate(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=640,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        new_tokens = gen[0, prompt_ids.shape[1] :]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _extract_json_obj(decoded)

    t0 = time.perf_counter()
    case_results = run_eval(eval_cases, _predictor)
    errs = [r.error for r in case_results if r.error]
    if errs:
        print(f"  [Eval Diagnostics] {len(errs)}/{len(case_results)} cases had runtime errors; sample={errs[0]}", flush=True)
    rep = aggregate(case_results)
    for fail in rep.failures:
        bad_fields = {k: v for k, v in fail.field_scores.items() if not v}
        print(f"  [Miss {fail.id}] bad_fields={bad_fields} | pred_sub={fail.predicted.get('substrate')} vs gold_sub={fail.gold.get('substrate')}", flush=True)
    d = rep.to_dict()
    d["n_failures"] = len(rep.failures)
    d["eval_time_s"] = round(time.perf_counter() - t0, 2)
    return d


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for Qwen2.5-7B-Instruct LoRA training.")

    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else (REPO_ROOT / "models" / "intent_lora")
    skip_zeroshot = "--skip-zeroshot" in sys.argv
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    use_bf16 = (vram_gb >= 22.0) and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print("=== ChatDFT Intent LoRA GPU Training (Wave 2: r=32, Nomenclature-Hardened 2,400 SFT) ===", flush=True)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Mode: {'Native BF16 LoRA' if use_bf16 else f'4-bit NF4 QLoRA ({compute_dtype})'}", flush=True)
    print(f"Base Model: {BASE_MODEL_ID}", flush=True)

    # 1. Build zero-leakage Wave 2 SFT train/val dataset & load 30-case held-out eval_set
    train_rows, val_rows = generate_sft_examples(n_train=2400, n_val=250, seed=2026)
    eval_cases = load_eval_set(REPO_ROOT / "chatdft" / "ml" / "eval_set.jsonl")
    baseline_gpt4o = json.loads((REPO_ROOT / "chatdft" / "ml" / "baseline_gpt4o_mini.json").read_text(encoding="utf-8"))
    print(f"Dataset ready: {len(train_rows)} train, {len(val_rows)} val, {len(eval_cases)} held-out eval cases.", flush=True)

    # 2. Load tokenizer & model (prefer local scratch HF cache so compute nodes never block on internet)
    hf_home = Path(os.environ.get("HF_HOME", ""))
    cached_qwen = hf_home / "hub" / f"models--{BASE_MODEL_ID.replace('/', '--')}"
    local_only = cached_qwen.exists()
    print(f"Loading tokenizer & weights (local_files_only={local_only})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=False, local_files_only=local_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_bf16:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            local_files_only=local_only,
        )
    else:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=bnb_cfg,
            torch_dtype=compute_dtype,
            device_map={"": 0},
            local_files_only=local_only,
        )

    # 3. Evaluate or reuse verified 0-shot Base Qwen2.5-7B-Instruct benchmark
    prev_bench_path = REPO_ROOT / "models" / "intent_lora" / "qwen_lora_benchmark.json"
    if skip_zeroshot and prev_bench_path.is_file():
        prev_b = json.loads(prev_bench_path.read_text(encoding="utf-8"))
        base_eval = prev_b["benchmark_comparison"]["qwen25_7b_zero_shot"]
        print(f"Loaded verified 0-shot Qwen2.5-7B baseline: field_accuracy={base_eval['field_accuracy']:.4f}, critical_em_rate={base_eval['critical_em_rate']:.4f}", flush=True)
    else:
        print("\n--- Evaluating 0-Shot Base Qwen2.5-7B-Instruct on 30 Held-Out Cases ---", flush=True)
        base_eval = evaluate_model_on_benchmark(model, tokenizer, eval_cases)
        print(
            f"Base Qwen2.5-7B (0-shot): field_accuracy={base_eval['field_accuracy']:.4f}, "
            f"critical_em_rate={base_eval['critical_em_rate']:.4f}",
            flush=True,
        )

    # 4. Attach Wave 2 LoRA Adapter (r=32, alpha=64, all attention & MLP linear projections)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable_p = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in peft_model.parameters())
    print(f"LoRA r=32 attached: {trainable_p:,} trainable / {total_p:,} total ({100.0 * trainable_p / total_p:.3f}%)", flush=True)

    # 5. Train for 3 epochs with assistant-only loss masking
    max_seq_len = 1408 if vram_gb >= 18.0 else 1024
    tr_ds = AssistantMaskedSFTDataset(train_rows, tokenizer, max_len=max_seq_len)
    va_ds = AssistantMaskedSFTDataset(val_rows, tokenizer, max_len=max_seq_len)

    micro_bs = 8 if vram_gb >= 75.0 else (4 if vram_gb >= 40.0 else (2 if vram_gb >= 18.0 else 1))
    grad_accum = max(1, 16 // micro_bs)
    n_epochs = 3

    tr_loader = DataLoader(
        tr_ds,
        batch_size=micro_bs,
        shuffle=True,
        collate_fn=lambda b: _collate_padded(b, tokenizer.pad_token_id),
    )
    va_loader = DataLoader(
        va_ds,
        batch_size=micro_bs,
        shuffle=False,
        collate_fn=lambda b: _collate_padded(b, tokenizer.pad_token_id),
    )

    total_opt_steps = math.ceil(len(tr_loader) / grad_accum) * n_epochs
    warmup_steps = max(5, int(0.06 * total_opt_steps))
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=2.0e-4,
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    use_fp16_scaler = compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    train_history: List[Dict[str, float]] = []
    t_train_start = time.perf_counter()
    global_step = 0

    for epoch in range(1, n_epochs + 1):
        peft_model.train()
        running_loss = 0.0
        n_micro = 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, batch in enumerate(tr_loader, start=1):
            batch_gpu = {k: v.to(0, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=compute_dtype):
                out = peft_model(**batch_gpu)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            running_loss += float(out.loss.detach().item())
            n_micro += 1

            if step_i % grad_accum == 0 or step_i == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0 or step_i == len(tr_loader):
                    avg_tr = running_loss / max(n_micro, 1)
                    print(
                        f"  Epoch {epoch}/{n_epochs} | opt_step {global_step}/{total_opt_steps} | "
                        f"train_loss={avg_tr:.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        # End-of-epoch validation loss
        peft_model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for vb in va_loader:
                vb_gpu = {k: v.to(0, non_blocking=True) for k, v in vb.items()}
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    val_loss_sum += float(peft_model(**vb_gpu).loss.item())
        val_loss = val_loss_sum / max(len(va_loader), 1)
        ep_tr_loss = running_loss / max(n_micro, 1)
        train_history.append(
            {"epoch": epoch, "train_loss": round(ep_tr_loss, 5), "val_loss": round(val_loss, 5)}
        )
        print(f"==> End Epoch {epoch}: train_loss={ep_tr_loss:.4f} | val_loss={val_loss:.4f}", flush=True)

    train_wall_s = round(time.perf_counter() - t_train_start, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)

    # Save LoRA adapter weights
    adapter_dir = out_dir / "qwen25_7b_intent_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # 6. Evaluate Fine-Tuned LoRA Model at zero temperature on the 30 Held-Out Cases
    peft_model.config.use_cache = True
    peft_model.gradient_checkpointing_disable()
    print("\n--- Evaluating Fine-Tuned Qwen2.5-7B + ChatDFT-LoRA on 30 Held-Out Cases ---")
    lora_eval = evaluate_model_on_benchmark(peft_model, tokenizer, eval_cases)
    print(
        f"Fine-Tuned Qwen2.5-7B-LoRA: field_accuracy={lora_eval['field_accuracy']:.4f} "
        f"(vs GPT-4o-mini {baseline_gpt4o['field_accuracy']:.4f}, 0-shot {base_eval['field_accuracy']:.4f}) | "
        f"critical_em_rate={lora_eval['critical_em_rate']:.4f} "
        f"(vs GPT-4o-mini {baseline_gpt4o['critical_em_rate']:.4f}, 0-shot {base_eval['critical_em_rate']:.4f})"
    )

    report = {
        "wave": 2,
        "model": BASE_MODEL_ID,
        "gpu_name": gpu_name,
        "vram_total_gb": round(vram_gb, 2),
        "peak_vram_allocated_gb": peak_vram_gb,
        "precision": "bfloat16" if use_bf16 else "nf4_4bit",
        "lora_config": {"r": 32, "alpha": 64, "dropout": 0.05, "trainable_params": trainable_p, "total_params": total_p},
        "dataset": {"train_examples": len(train_rows), "val_examples": len(val_rows), "eval_cases": len(eval_cases)},
        "train_wall_time_s": train_wall_s,
        "train_history": train_history,
        "benchmark_comparison": {
            "gpt4o_mini_baseline": {
                "field_accuracy": baseline_gpt4o["field_accuracy"],
                "critical_em_rate": baseline_gpt4o["critical_em_rate"],
                "per_field_accuracy": baseline_gpt4o["per_field_accuracy"],
            },
            "qwen25_7b_zero_shot": base_eval,
            "qwen25_7b_chatdft_lora_wave1": {
                "field_accuracy": 0.9742,
                "critical_em_rate": 0.9000,
                "n_failures": 3,
            },
            "qwen25_7b_chatdft_lora": lora_eval,
        },
        "beats_gpt4o_mini_baseline": (
            lora_eval["field_accuracy"] >= baseline_gpt4o["field_accuracy"]
            and lora_eval["critical_em_rate"] >= baseline_gpt4o["critical_em_rate"]
        ),
        "beats_wave1_lora": (
            lora_eval["field_accuracy"] >= 0.9742 and lora_eval["critical_em_rate"] >= 0.9000
        ),
        "adapter_remote_path": str(adapter_dir),
    }
    (out_dir / "qwen_lora_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== QWEN2.5-7B INTENT LORA TRAINING & EVAL COMPLETE ===")
    print(json.dumps(report["benchmark_comparison"], indent=2))


if __name__ == "__main__":
    main()
