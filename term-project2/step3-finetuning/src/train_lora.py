"""Qwen2.5-3B-Instruct QLoRA 파인튜닝: 메모 -> 연구노트 JSON. 손실은 정답(assistant) 토큰에만 건다.

python src/train_lora.py [--epochs 2] [--n 1000]
"""
import argparse, json, math, time
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments,
                          DataCollatorForSeq2Seq)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from common import ROOT, BASE_MODEL, ADAPTER_DIR, SHORT_SYSTEM, user_msg, target_json, load_jsonl

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=float, default=1); ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--out", default=str(ADAPTER_DIR)); ap.add_argument("--train", default="train.jsonl"); args = ap.parse_args()
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
MAXLEN = 768


class MemoDS(Dataset):
    def __init__(self, rows):
        self.items = []
        for r in rows:
            msgs = [{"role": "system", "content": SHORT_SYSTEM},
                    {"role": "user", "content": user_msg(r["memo"], r["file_year"], r["author"])}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            full = prompt + target_json(r["gold"]) + tok.eos_token
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(full, add_special_tokens=False)["input_ids"][:MAXLEN]
            labels = [-100] * len(p_ids) + ids[len(p_ids):]
            self.items.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels[:len(ids)]})

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


train = MemoDS(load_jsonl(ROOT / "data" / args.train)[:args.n])
dev = MemoDS(load_jsonl(ROOT / "data" / "dev.jsonl"))
print("train", len(train), "dev", len(dev), "max len", max(len(x["input_ids"]) for x in train.items), flush=True)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0})
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

targs = TrainingArguments(output_dir=str(ROOT / "outputs" / "ckpt"), num_train_epochs=args.epochs, per_device_train_batch_size=2,
                          gradient_accumulation_steps=8, per_device_eval_batch_size=2, learning_rate=2e-4, lr_scheduler_type="cosine",
                          warmup_ratio=0.05, logging_steps=5, save_strategy="no", bf16=True,
                          eval_strategy="no",  # 학습 중 검증은 메모리를 크게 써서 끔 (8GB GPU)
                          gradient_checkpointing=True, report_to=[], optim="paged_adamw_8bit", seed=0)
trainer = Trainer(model=model, args=targs, train_dataset=train,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
t0 = time.time(); trainer.train(); sec = time.time() - t0
model.save_pretrained(args.out); tok.save_pretrained(args.out)
log = [x for x in trainer.state.log_history]
import pathlib
(ROOT / "outputs" / f"train_log_{pathlib.Path(args.out).name}.json").write_text(
    json.dumps({"seconds": round(sec), "n_train": len(train), "epochs": args.epochs, "log": log}, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", args.out, "seconds", round(sec), flush=True)
