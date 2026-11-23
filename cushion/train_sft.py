"""정화·요구사항 추출 모델 QLoRA SFT (Colab GPU에서 실행, CPU에서는 작은 모델로 시험만).

  python -m cushion.train_sft --model-name Qwen/Qwen2.5-3B-Instruct --epochs 2

데이터
  본 과제  data/train/sft_*.jsonl     : 악성 민원 → {"cleaned", "requirements", "risk_labels", "intensity"} JSON
  보조 과제 data/public/detox_*.jsonl : 유해 문장 → 중립 문장(KOTOX), 반말·말투 → 존댓말(SmileStyle)
    보조 과제는 '공격성만 빼고 뜻은 유지'하는 능력을 일반 문장으로 더 연습시키는 용도 (본 과제 수 × aux_ratio 만큼)
핵심 기법
  - 4비트 양자화(QLoRA) + LoRA: T4 16GB 에서도 3~4B 모델 학습
  - 답변(assistant) 토큰에만 손실: 프롬프트는 -100 으로 가려 외우지 않게
  - 학습 후 test 민원에 대해 생성 → cushion.evaluate 로 바로 채점
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config, jsonl
from .evaluate import evaluate, format_report, load_gold


@dataclass
class SFTConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"  # 대안: LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct (한국어 강함)
    main_dir: str = str(config.DATA_DIR / "train")
    aux_dir: str = str(config.DATA_DIR / "public")
    aux_ratio: float = 0.5
    gold_path: str = str(config.DATA_DIR / "synth" / "toxic.jsonl")
    out_dir: str = str(config.ROOT / "outputs" / "cleaner")
    max_len: int = 1024
    load_in_4bit: bool = True       # GPU 에서만 적용
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 2e-4
    epochs: float = 2.0
    batch_size: int = 4
    grad_accum: int = 4
    warmup_ratio: float = 0.03
    gradient_checkpointing: bool = True
    save_steps: int = 200
    max_train_rows: int | None = None
    eval_rows: int = 200            # 학습 후 생성·채점할 test 민원 수
    gen_batch_size: int = 8
    max_new_tokens: int = 768
    seed: int = 42
    trust_remote_code: bool = False  # EXAONE 등은 True 필요


def load_examples(cfg: SFTConfig, split: str, limit: int | None = None) -> list[dict]:
    rng = random.Random(cfg.seed)
    main_path = Path(cfg.main_dir) / f"sft_{split}.jsonl"
    main = list(jsonl.read(main_path)) if main_path.exists() else []
    aux_path = Path(cfg.aux_dir) / f"detox_{split}.jsonl"
    aux = list(jsonl.read(aux_path)) if aux_path.exists() and cfg.aux_ratio > 0 else []
    rng.shuffle(aux)
    if main:
        aux = aux[: int(len(main) * cfg.aux_ratio)]
    rows = [{"id": r.get("id", ""), "messages": r["messages"], "task": "main"} for r in main]
    rows += [{"id": "", "messages": r["messages"], "task": r.get("source", "aux")} for r in aux]
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def encode(example: dict, tok, max_len: int) -> dict | None:
    """프롬프트 토큰은 labels=-100 으로 가리고 답변 토큰만 학습. 너무 길면 버린다(JSON 이 잘리면 안 되므로)."""
    msgs = example["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    if full.startswith(prompt):
        completion = full[len(prompt):]
    else:
        completion = msgs[-1]["content"] + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    ids = p_ids + c_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + c_ids}


def load_model(cfg: SFTConfig, for_training: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=cfg.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": dtype, "trust_remote_code": cfg.trust_remote_code}
    if cuda and cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    if not cuda:
        model.to("cpu")
    return model, tok, cuda, bf16


def train(cfg: SFTConfig) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok, cuda, bf16 = load_model(cfg)
    tok.padding_side = "right"
    quantized = cuda and cfg.load_in_4bit
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    examples = load_examples(cfg, "train", cfg.max_train_rows)
    encoded = [e for e in (encode(x, tok, cfg.max_len) for x in examples) if e is not None]
    tasks = {}
    for x in examples:
        tasks[x["task"]] = tasks.get(x["task"], 0) + 1
    print(f"[데이터] 학습 예시 {len(encoded):,}개 (너무 길어 제외 {len(examples) - len(encoded)}개) 구성 {tasks}")
    if not encoded:
        raise RuntimeError("학습 데이터가 없습니다. data/train/sft_train.jsonl (합성 민원) 을 먼저 만드세요.")

    steps_per_epoch = math.ceil(len(encoded) / (cfg.batch_size * cfg.grad_accum))
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(steps_per_epoch * cfg.epochs * cfg.warmup_ratio)),
        logging_steps=10,
        disable_tqdm=True,          # 진행 막대 대신 손실을 print → Kaggle 백그라운드 실행 로그에서도 보임
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        bf16=bf16,
        fp16=cuda and not bf16,
        gradient_checkpointing=cfg.gradient_checkpointing and cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if quantized else "adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        seed=cfg.seed,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=encoded,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
        processing_class=tok,
    )
    resume = any((out_dir / "checkpoints").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)  # Colab 이 끊겨도 이어서 학습
    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")

    result = {"config": asdict(cfg), "train_examples": len(encoded), "log": trainer.state.log_history[-5:]}
    if cfg.eval_rows:
        result["eval"] = generate_and_score(model, tok, cfg)
    (out_dir / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def generate(model, tok, examples: list[dict], cfg: SFTConfig) -> list[dict]:
    """examples 의 마지막(정답) 메시지를 빼고 모델이 답하게 한다."""
    import torch

    tok.padding_side = "left"
    model.eval()
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(examples), cfg.gen_batch_size):
        batch = examples[i:i + cfg.gen_batch_size]
        prompts = [tok.apply_chat_template(x["messages"][:-1], tokenize=False, add_generation_prompt=True)
                   for x in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for x, seq in zip(batch, out):
            text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds.append({"id": x["id"], "output": text.strip()})
        print(f"  생성 {min(i + cfg.gen_batch_size, len(examples))}/{len(examples)}")
    return preds


def generate_and_score(model, tok, cfg: SFTConfig) -> dict:
    test = [x for x in load_examples(SFTConfig(**{**asdict(cfg), "aux_ratio": 0.0}), "test") if x["task"] == "main"]
    test = test[: cfg.eval_rows]
    if not test:
        print("[평가] test 민원이 없어 생성 평가를 건너뜁니다.")
        return {}
    preds = generate(model, tok, test, cfg)
    out_dir = Path(cfg.out_dir)
    jsonl.write(out_dir / "preds_test.jsonl", preds)
    if not Path(cfg.gold_path).exists():
        print(f"[평가] 정답 파일이 없어 채점을 건너뜁니다: {cfg.gold_path}")
        return {}
    gold = load_gold(cfg.gold_path, "test")
    res = evaluate(gold, preds)
    print(format_report(res, "파인튜닝 모델"))
    return res


def main() -> None:
    from .argutil import parse_into

    train(parse_into(SFTConfig, "정화 모델 QLoRA SFT"))


if __name__ == "__main__":
    main()
