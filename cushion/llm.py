"""LLM 백엔드: Claude API(동기·배치)와 오프라인 테스트용 가짜(mock) 백엔드."""
from __future__ import annotations

import copy
import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Iterator

log = logging.getLogger(__name__)

# 서버 측 거절 폴백(server-side fallbacks)을 지원하는 모델
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
BATCH_LIMIT = 100_000  # 배치 1개당 최대 요청 수


@dataclass
class LLMTask:
    custom_id: str  # 배치 API 규칙: 영문·숫자·-·_ 만, 64자 이하
    kind: str       # "seed" | "tone"
    system: str
    user: str
    schema: dict
    effort: str
    meta: dict = field(default_factory=dict)


@dataclass
class LLMResult:
    custom_id: str
    data: dict | None
    error: str | None = None


# 가짜 백엔드: API 키 없이 파이프라인 전체를 시험할 때 사용 (학습용 데이터로 쓰면 안 됨)
class MockBackend:
    name = "mock"

    def __init__(self, samples: list[dict], seed: int = 0):
        self.samples = samples
        self.seed = seed

    def run(self, tasks: list[LLMTask], workers: int = 1) -> list[LLMResult]:
        return [self._one(t) for t in tasks]

    def _one(self, task: LLMTask) -> LLMResult:
        rng = random.Random(f"{self.seed}:{task.custom_id}")
        if task.kind == "seed":
            pool = [s for s in self.samples if s["domain"] == task.meta["domain"]] or self.samples
            keep = ("text", "requests", "facts", "deadline", "location")
            out = [{k: copy.deepcopy(rng.choice(pool)[k]) for k in keep} for _ in range(task.meta["n"])]
            for c in out:  # 같은 예시가 반복돼도 중복 제거에 걸리지 않게 접수번호를 붙인다
                c["text"] += f" 접수번호는 {rng.randrange(10**6):06d}번입니다."
            return LLMResult(task.custom_id, {"complaints": out})
        if task.kind == "tone":
            return LLMResult(task.custom_id, {"text": _mock_tone(task.meta["text"], task.meta["level"])})
        return LLMResult(task.custom_id, None, f"unknown kind {task.kind}")

    def submit_batch(self, tasks: list[LLMTask]) -> str:
        raise RuntimeError("mock 백엔드는 --mode sync 만 지원합니다.")


def _mock_tone(text: str, level: int) -> str:
    if level == 1:
        return "정말 너무 화가 납니다. " + text + " 이번에는 꼭 제대로 처리해 주세요."
    rules = [
        ("하겠습니다", "할 거다"), ("드립니다", "한다"), ("주십시오", "줘"), ("주셨으면 합니다", "줘"),
        ("주세요", "줘"), ("합니다", "한다"), ("입니다", "이다"), ("습니다", "다"), ("세요", "라"), ("요.", "."),
    ]
    for a, b in rules:
        text = text.replace(a, b)
    return "아니 이거 몇 번을 말해야 알아듣냐? " + text + " 빨리 좀 해."


# Claude API 백엔드
class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: str, max_tokens: int, use_fallbacks: bool):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("anthropic 패키지가 없습니다. 먼저 `pip install -r requirements.txt` 를 실행하세요.") from e
        self._anthropic = anthropic
        # 인증 정보는 환경변수 ANTHROPIC_API_KEY (또는 `ant auth login` 프로필)에서 읽습니다.
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks and model in FALLBACK_MODELS

    def _params(self, task: LLMTask) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": task.system,
            "messages": [{"role": "user", "content": task.user}],
            "output_config": {
                "effort": task.effort,
                "format": {"type": "json_schema", "schema": task.schema},
            },
        }

    @staticmethod
    def _parse(message) -> tuple[dict | None, str | None]:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            return None, f"refusal({getattr(details, 'category', None)})"
        if message.stop_reason == "max_tokens":
            return None, "max_tokens"
        text = next((b.text for b in message.content if b.type == "text"), None)
        if text is None:
            return None, "no_text"
        try:
            return json.loads(text), None
        except json.JSONDecodeError as e:
            return None, f"bad_json: {e}"

    def _call(self, task: LLMTask) -> LLMResult:
        a = self._anthropic
        try:
            if self.use_fallbacks:
                message = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    **self._params(task),
                )
            else:
                message = self.client.messages.create(**self._params(task))
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError):
            raise  # API 키·권한·모델 이름 문제는 계속해도 소용없으므로 바로 멈춤
        except a.BadRequestError as e:
            return LLMResult(task.custom_id, None, f"bad_request: {e.message}")
        except a.RateLimitError:
            return LLMResult(task.custom_id, None, "rate_limited")
        except a.APIStatusError as e:
            return LLMResult(task.custom_id, None, f"api_error_{e.status_code}")
        except a.APIConnectionError:
            return LLMResult(task.custom_id, None, "connection_error")
        data, err = self._parse(message)
        return LLMResult(task.custom_id, data, err)

    def run(self, tasks: list[LLMTask], workers: int = 4) -> list[LLMResult]:
        results: list[LLMResult] = []
        ex = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [ex.submit(self._call, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 10 == 0 or i == len(tasks):
                    log.info("  진행 %d/%d", i, len(tasks))
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()
        return results

    # 배치 API: 50% 저렴, 보통 1시간 안에 완료 (최대 24시간)
    def submit_batch(self, tasks: list[LLMTask]) -> str:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        if len(tasks) > BATCH_LIMIT:
            raise ValueError(f"배치 1개에는 최대 {BATCH_LIMIT}건까지 넣을 수 있습니다. --n 을 줄여 나눠 실행하세요.")
        requests = [
            Request(custom_id=t.custom_id, params=MessageCreateParamsNonStreaming(**self._params(t)))
            for t in tasks
        ]
        batch = self.client.messages.batches.create(requests=requests)
        return batch.id

    def batch_status(self, batch_id: str) -> tuple[str, dict]:
        b = self.client.messages.batches.retrieve(batch_id)
        c = b.request_counts
        counts = {
            "processing": c.processing, "succeeded": c.succeeded, "errored": c.errored,
            "canceled": c.canceled, "expired": c.expired,
        }
        return b.processing_status, counts

    def batch_results(self, batch_id: str) -> Iterator[LLMResult]:
        for r in self.client.messages.batches.results(batch_id):
            if r.result.type == "succeeded":
                data, err = self._parse(r.result.message)
                yield LLMResult(r.custom_id, data, err)
            else:
                yield LLMResult(r.custom_id, None, r.result.type)


# 오픈 모델 백엔드 (Hugging Face transformers, GPU 권장 — 보통 Colab)
class HFBackend:
    """구조화 출력 기능이 없는 오픈 모델용: JSON 뼈대를 지시하고, 꺼내서 스키마를 확인하고, 틀리면 다시 생성한다."""

    name = "hf"

    def __init__(self, model: str, trust_remote_code: bool = False, load_in_4bit: bool = True, batch_size: int = 8,
                 max_new_tokens_seed: int = 1600, max_new_tokens_tone: int = 700, temperature_seed: float = 0.9,
                 temperature_tone: float = 0.7, max_retries: int = 2, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.gen = {"seed": (max_new_tokens_seed, temperature_seed), "tone": (max_new_tokens_tone, temperature_tone)}
        cuda = torch.cuda.is_available()
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"dtype": dtype, "trust_remote_code": trust_remote_code}
        if cuda and load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
            kwargs["device_map"] = {"": 0}
        self.lm = AutoModelForCausalLM.from_pretrained(model, **kwargs).eval()
        if not cuda:
            self.lm.to("cpu")
        self.device = next(self.lm.parameters()).device
        template = self.tok.chat_template or ""
        self.template_kwargs = {"enable_thinking": False} if "enable_thinking" in template else {}
        log.info("오픈 모델 준비: %s (%s%s)", model, self.device, ", 4비트" if "quantization_config" in kwargs else "")

    def _prompt(self, task: LLMTask) -> str:
        from .quality import schema_hint

        system = (f"{task.system}\n\n출력 형식: 아래 모양의 JSON 하나만 출력하세요. 코드블록·설명·인사말은 쓰지 마세요. "
                  f"모든 내용은 한국어로만 쓰고 한자는 쓰지 마세요.\n{schema_hint(task.schema)}")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": task.user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.template_kwargs)

    def _generate(self, prompts: list[str], kind: str) -> list[str]:
        max_new, temp = self.gen.get(kind, self.gen["tone"])
        try:
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            with self.torch.no_grad():
                out = self.lm.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp, top_p=0.95,
                                       repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
            return [self.tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True) for seq in out]
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(prompts) == 1:
                return [""]
            half = len(prompts) // 2  # 메모리가 모자라면 반씩 나눠 다시
            return self._generate(prompts[:half], kind) + self._generate(prompts[half:], kind)

    def run(self, tasks: list[LLMTask], workers: int = 1) -> list[LLMResult]:
        from .quality import extract_json, validate

        prompts = {t.custom_id: self._prompt(t) for t in tasks}
        done: dict[str, dict] = {}
        errors: dict[str, str] = {}
        pending = list(tasks)
        for attempt in range(self.max_retries + 1):
            if not pending:
                break
            failed = []
            for kind in sorted({t.kind for t in pending}):
                group = sorted((t for t in pending if t.kind == kind), key=lambda t: len(prompts[t.custom_id]))
                for i in range(0, len(group), self.batch_size):
                    batch = group[i:i + self.batch_size]
                    for t, text in zip(batch, self._generate([prompts[t.custom_id] for t in batch], kind)):
                        data = extract_json(text)
                        err = "JSON 없음" if data is None else validate(data, t.schema)
                        if err:
                            errors[t.custom_id] = err
                            failed.append(t)
                        else:
                            done[t.custom_id] = data
                    log.info("  [%s 시도 %d] %d/%d (성공 누적 %d)", kind, attempt + 1, min(i + len(batch), len(group)),
                             len(group), len(done))
            pending = failed
        return [LLMResult(t.custom_id, done.get(t.custom_id), None if t.custom_id in done else errors.get(t.custom_id))
                for t in tasks]

    def submit_batch(self, tasks: list[LLMTask]) -> str:
        raise RuntimeError("오픈 모델(hf) 백엔드는 --mode sync 만 지원합니다.")


def make_backend(name: str, synth_cfg: dict, samples: list[dict], model: str | None = None):
    if name == "mock":
        return MockBackend(samples, seed=synth_cfg["toxify"]["random_seed"])
    if name == "anthropic":
        llm = synth_cfg["llm"]
        return AnthropicBackend(model or llm["model"], llm["max_tokens"], llm["use_fallbacks"])
    if name == "hf":
        hf = dict(synth_cfg["hf"])
        hf["model"] = model or hf["model"]
        return HFBackend(**hf)
    raise ValueError(f"알 수 없는 백엔드: {name}")
