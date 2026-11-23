"""2단계: 정상 민원을 '거꾸로' 악성 민원으로 만든다.

정상 민원(정답)에서 출발하므로 요구사항·정화문 정답을 처음부터 알고 있다.
  1) 강도(0~4)와 넣을 유해 유형을 정한다 (seed id로 결정되는 난수 → 언제 돌려도 같은 결과)
  2) 강도 1~4는 LLM이 어조만 바꾼다 (요구사항 유지, 욕설·협박은 넣지 않음)
  3) 욕설·모욕·협박 등은 templates.toml 문구를 문장 경계에 끼워 넣고 위치를 기록한다

variants
  one : 민원 1건 → 무작위 강도 1개
  all : 민원 1건 → configs/synth.toml 의 all_levels 만큼 (기본 7개: 강도 0,1,2,3,3,4,4)
        LLM 호출은 어조 단계별 1번씩(정당한 분노·무례 → 최대 2번)만 하고, 강도 3·4 는 같은 무례 문장에
        서로 다른 유해 문구를 끼워 넣어 만든다 → 같은 비용으로 학습 데이터가 몇 배.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from . import config, prompts
from .llm import LLMTask
from .textutil import Injection, inject_phrases, render


@dataclass
class ToxPlan:
    seed_id: str
    intensity: int          # 0 정중 / 1 정당한 분노 / 2 무례 / 3 욕설·모욕 / 4 협박·성희롱·스토킹
    tone_level: int         # 0 원문 유지 / 1 정당한 분노 / 2 무례
    labels: list[str]       # 분류기 정답 라벨
    inject: list[str]       # 끼워 넣을 유해 문구의 라벨
    legit_escalation: bool  # 끝에 '정식 절차 예고' 문장을 붙이는지
    variant: int = 0        # 같은 민원에서 만든 몇 번째 버전인지

    def to_dict(self) -> dict:
        return asdict(self)


def _weighted_sample(rng: random.Random, weights: dict[str, float], k: int) -> list[str]:
    pool = dict(weights)
    picks = []
    for _ in range(min(k, len(pool))):
        keys = list(pool)
        choice = rng.choices(keys, weights=[pool[x] for x in keys])[0]
        picks.append(choice)
        del pool[choice]
    return picks


def plan_for(seed: dict, variant: int = 0, intensity: int | None = None) -> ToxPlan:
    t = config.synth()["toxify"]
    key = f"{t['random_seed']}:plan:{seed['id']}" + (f":{variant}" if variant else "")
    rng = random.Random(key)
    weights = t["intensity_weights"]
    drawn = int(rng.choices(list(weights), weights=list(weights.values()))[0])
    intensity = drawn if intensity is None else intensity

    picks: list[str] = []
    if intensity == 3:
        picks = _weighted_sample(rng, t["level3_weights"], 1 if rng.random() < 0.6 else 2)
    elif intensity == 4:
        picks = _weighted_sample(rng, t["level4_weights"], 1)
        if rng.random() < 0.5:
            picks += _weighted_sample(rng, t["level3_weights"], 1)
    inject = list(picks)
    if "PROFANITY" in picks and rng.random() < 0.3:
        inject.append("PROFANITY")  # 욕설은 한 민원에 여러 번 나오는 경우가 많음
    inject = inject[: t["max_injections"]]

    tone_level = intensity if intensity <= 1 else 2
    order = config.toxicity_labels()
    labels = (["RUDE"] if tone_level == 2 else []) + [x for x in inject if x != "RUDE"]
    labels = sorted(set(labels), key=order.index)
    legit = rng.random() < t["legit_escalation_prob"].get(str(intensity), 0.0)
    return ToxPlan(seed["id"], intensity, tone_level, labels, inject, legit, variant)


def plans_for(seed: dict, variants: str = "one") -> list[ToxPlan]:
    if variants == "one":
        return [plan_for(seed)]
    if variants == "all":
        levels = config.synth()["toxify"]["all_levels"]
        return [plan_for(seed, k, int(lv)) for k, lv in enumerate(levels)]
    raise ValueError(f"variants 는 one 또는 all: {variants}")


def tone_key(seed_id: str, level: int) -> str:
    return f"t{level}-{seed_id}"


def tone_task(seed: dict, level: int) -> LLMTask:
    channel = config.channels()[seed["channel"]]
    return LLMTask(
        custom_id=tone_key(seed["id"], level),
        kind="tone",
        system=prompts.TONE_SYSTEM,
        user=prompts.tone_user_prompt(seed["text"], level, channel),
        schema=prompts.TONE_SCHEMA,
        effort=config.synth()["llm"]["tone_effort"],
        meta={"text": seed["text"], "level": level, "seed_id": seed["id"]},
    )


def tone_tasks(seed_rows: list[dict], plans: dict[str, list[ToxPlan]]) -> list[LLMTask]:
    """민원마다 필요한 어조 단계(1, 2)만 한 번씩 요청한다."""
    tasks = []
    for s in seed_rows:
        for level in sorted({p.tone_level for p in plans[s["id"]] if p.tone_level > 0}):
            tasks.append(tone_task(s, level))
    return tasks


def _render_phrase(label: str, group: str, rng: random.Random) -> Injection:
    tpl = config.templates()
    options = tpl["templates"][label]
    idx = rng.randrange(len(options))
    ph = tpl["placeholders"][group]
    values = {
        "title": rng.choice(ph["title"]),
        "org": rng.choice(ph["org"]),
        "p": rng.choice(config.lexicon("profanity")),
        "a": rng.choice(config.lexicon("intensifier")),
        "i": rng.choice(config.lexicon("insult")),
    }
    return Injection(render(options[idx], values), label, f"template:{label}:{idx}")


def finalize(seed: dict, plan: ToxPlan, toned_text: str | None, tone_source: str) -> dict:
    """어조가 바뀐 글에 유해 문구를 끼워 넣고 학습용 레코드를 만든다."""
    t = config.synth()["toxify"]
    rng = random.Random(f"{t['random_seed']}:inject:{seed['id']}" + (f":{plan.variant}" if plan.variant else ""))
    group = config.domain_group(seed["domain"])

    base = seed["text"] if plan.tone_level == 0 else (toned_text or "").strip()
    injections = [_render_phrase(label, group, rng) for label in plan.inject]
    text, spans = inject_phrases(base, injections, rng)
    clean_text = seed["text"]

    if plan.legit_escalation:
        legit = _render_phrase("LEGIT_ESCALATION", group, rng)
        start = len(text) + 1
        text = f"{text} {legit.phrase}"
        spans.append({"start": start, "end": len(text), "label": legit.label, "source": legit.source, "text": legit.phrase})
        clean_text = f"{clean_text} {legit.phrase}"  # 정당한 항의는 정화 결과에도 남긴다

    return {
        "id": f"x-{seed['id']}-{plan.variant}",
        "seed_id": seed["id"],
        "domain": seed["domain"],
        "channel": seed["channel"],
        "intensity": plan.intensity,
        "labels": plan.labels,
        "legit_escalation": plan.legit_escalation,
        "text": text,              # 모델 입력 (악성 민원)
        "clean_text": clean_text,  # 정화 정답
        "spans": spans,            # 끼워 넣은 문구의 위치·라벨 (하이라이트·평가용)
        "requirements": {k: seed[k] for k in ("requests", "facts", "deadline", "location")},
        "tone_source": tone_source,  # none | anthropic | mock
    }
