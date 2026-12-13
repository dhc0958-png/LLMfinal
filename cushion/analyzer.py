"""민원 분석 엔진 — 대시보드 데모가 쓰는 공통 인터페이스.

  Analyzer(backend).analyze(text) → dict
    cleaned       담당자에게 보여 줄 정화된 민원
    requirements  {"requests": [{type, target, detail}], "facts": [...], "deadline", "location"}
    intensity     0 정중 ~ 4 위협
    labels        [{id, name, severity, guide}]   위험 유형과 담당자 대응 안내
    spans         [{start, end, label}]           원문에서 걸러낸 표현의 위치
    legit         [str]                           보존한 정당한 항의
    filter_compare 단순 욕설 필터와 비교 (잃어버린 요구, 남은 위협 표현)

엔진
  cushion 학습한 민원 쿠션 3B (GGUF 4비트) 를 이 노트북의 llama.cpp 서버로 실행 — 인터넷 불필요
          demo/precomputed.json 에 미리 만든 결과가 있으면 그것을 먼저 쓴다 (발표 때 기다림·실패 방지)
  rule    규칙 기반 — 모델 없이 화면을 시연하기 위한 임시 엔진
  claude  Claude API 에 지시만 해서 처리 (파인튜닝 없음, ANTHROPIC_API_KEY 필요)
  auto    cushion → claude → rule 순서로 쓸 수 있는 것
  + outputs/classifier 에 학습한 분류기가 있으면 위험 유형을 분류기로 판정하고, 원문·정화문의 유해성 점수를 비교한다
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

from . import config
from .baselines import output_schema, predict_rule
from .dataset import SFT_SYSTEM
from .gender_rule import is_gender_hate
from .evaluate import containment, parse_prediction
from .textutil import insertion_points

LLAMA_URL = os.environ.get("CUSHION_LLAMA_URL", "http://127.0.0.1:8081")
UNVERIFIED_TH = 0.3   # 정화문 문장의 글자 2개 묶음 중 원문에 있는 비율이 이보다 낮으면 '원문에서 확인되지 않음'
UNVERIFIED_MIN_LEN = 15
PRECOMPUTED = config.ROOT / "demo" / "precomputed.json"

HIGH_DROP = {"INSULT", "DISCRIMINATION", "THREAT", "INTIMIDATION", "PRIVACY", "SEXUAL"}
DANGER = {"THREAT", "INTIMIDATION", "PRIVACY", "SEXUAL"}
# 최종 분류기 = large2 (roberta-large, 차별 기준값 0.80, AI Hub 미사용). 없으면 처음 분류기(outputs/classifier)를 쓴다
_FINAL_CLS = config.ROOT / "outputs" / "classifier_large2"
CLASSIFIER_DIR = Path(os.environ.get("CUSHION_CLASSIFIER_DIR",
                                     _FINAL_CLS if _FINAL_CLS.exists() else config.ROOT / "outputs" / "classifier"))
# 안전장치 v2 (실험용, 기본 꺼짐 — 발표 데모는 그대로): CUSHION_GUARD_V2=1 이면
#  ① 원문 대조: 정화문 문장이 위험 판정을 받아도, 가장 비슷한 원문 문장(겹침 0.3 미만이면 원문 전체)이 위험하지 않으면 지우지 않는다
#  ② 요구 보호: 요구 카드의 목표가 든 문장은 지우지 않고 '확인 필요'로 표시한다
#  ③ 반말 규칙: 분류기가 무례로 보지 않아도, 문장 끝이 반말이면 규칙으로 존댓말로 고친다
GUARD_V2 = os.environ.get("CUSHION_GUARD_V2") == "1"
# 성별 비하어 사전 규칙 (실험용, 기본 꺼짐): CUSHION_GENDER_RULE=1 이면 분류기가 놓쳐도 사전의 비하어가 든 문장은 차별로 본다
GENDER_RULE = os.environ.get("CUSHION_GENDER_RULE") == "1"
SOURCE_MATCH_TH = 0.3
REQ_PROTECT_TH = 0.5   # 요구 카드 목표의 글자 2개 묶음 중 이 비율 이상이 문장에 있으면 요구가 든 문장으로 본다 (데모 가로등 사례로 0.6→0.5)

# 규칙 (데모용 임시 — 학습 모델이 대신할 부분)
PATTERNS = {
    "THREAT": [r"가만 ?안 ?(둔|둬|둘)", r"찾아가(서|겠|ㄹ)", r"밤길", r"무슨 짓", r"말로 안 끝", r"기억해 ?뒀",
               r"죽(여|일|인다|을래)", r"두고 ?보(자|라)"],
    "INTIMIDATION": [r"옷 ?벗", r"징계", r"윗선", r"국장(이)?랑 아는", r"아는 사이인", r"물고 늘어", r"주제에 감히",
                     r"자르(겠|게|라)"],
    "PRIVACY": [r"(개인 ?)?(휴대폰|핸드폰) ?번호", r"번호 ?(불러|알려 ?줘)", r"퇴근 ?(몇 ?시|하면|길)", r"집이 어디",
                r"인스타", r"SNS에 ?올", r"신상", r"앞에서 기다릴", r"(집|회사|학교) 앞에서 기다"],
    "SEXUAL": [r"젊은 것 같은데 몇 ?살", r"몇 ?살이(야|냐)", r"예쁘게 말", r"애인은", r"사진 ?(하나 ?)?보내 ?봐",
               r"밥이나 먹", r"얼굴 보고 싶"],
    "DISCRIMINATION": [r"여자라서", r"남자라서", r"젊은 (사람|것)이 뭘", r"늙어서", r"어디 출신"],
    "INSULT": [r"머리는 .{0,6}달고", r"대가리", r"주둥이", r"아가리", r"면상", r"무능", r"세금으로 월급", r"수준 하고는",
               r"너 같은 게", r"말귀를 못", r"이따위", r"쓰레기 ?(같은|들|야)", r"사기꾼(이네|들|아)"],
}
INSULT_WORD_SKIP = {"쓰레기", "돼지", "사기꾼"}  # 민원 내용(쓰레기 무단투기 등)에 정상적으로 나오는 말
LEGIT = [r"국민신문고", r"감사(를)? ?청구", r"법적 ?(대응|조치)", r"언론(사)?에 ?제보", r"정보공개 ?청구", r"상급 ?기관",
         r"책임자.{0,10}면담", r"번째 요청"]
ANGER = [r"화가 (납|나)", r"어이가 없", r"실망", r"도대체", r"분통"]
# 내용 없이 다그치기만 하는 문장 — 요구가 없으면 통째로 뺀다
RUDE_FILLER = [r"몇 번을 말해야", r"알아듣(냐|나)", r"장난하(냐|나)", r"뭐 하는 (거|짓)", r"말이 안 통하"]
POLITE_END = re.compile(r"(요|니다|니까|세요|십시오|죠)[?.!~]*$")
BANMAL_END = re.compile(r"(냐|니|해|라|줘|거야|거다|다|지|어|아|고|더라|네)[?.!~]*$")
REQ_CUE = re.compile(r"(주세요|주십시오|주시기|바랍니다|부탁|요청|싶습니다|싶어요|가능한지|되는지|맞는지|해 주|달라)")
DEADLINE = re.compile(r"(오늘|내일|모레|이번 ?주(?: 안| 내)?|다음 ?주 ?[월화수목금토일]요일|이번 ?달 ?말|\d+월 ?\d+일|\d+일)"
                      r"(까지|전까지| 안에| 전)?")
LOCATION = re.compile(r"[○□◇△][○□◇△]?\s?\S*?(?:동|로|길|초등학교|중학교|고등학교|아파트|시장|공원|공사장)"
                      r"(?:\s?\S*?(?:정문|후문|앞|뒤|옆|근처|현장))?")

# 반말 문장 끝 → 존댓말 (규칙 기반 순화, 대표 패턴만)
SOFTEN = [
    (r"^(아니|야|아)\s+", ""), (r"^빨리 좀 해\.?$", "빨리 처리해 주세요."), (r"말해 ?주고\.?$", "말씀해 주세요."),
    (r"좀 해\.?$", "해 주세요."), (r"(바꿔|고쳐|치워|해|멈춰|알려|보내)라\.?$", r"\1 주세요."),
    (r"(알려|보여|보내|말해|해) ?줘\.?$", r"\1 주세요."), (r"달라고\.?$", "주세요."), (r"해\.?$", "해 주세요."),
    (r"줘\.?$", "주세요."), (r"되냐\?$", "되나요?"), (r"거냐\?$", "건가요?"), (r"했냐\?$", "했나요?"), (r"냐\?$", "나요?"),
    (r"한다\.$", "합니다."), (r"된다\.$", "됩니다."), (r"잔다\.$", "잡니다."), (r"났다\.$", "났습니다."),
    (r"왔다\.$", "왔습니다."), (r"했다\.$", "했습니다."), (r"됐다\.$", "됐습니다."), (r"있다\.$", "있습니다."),
    (r"없다\.$", "없습니다."), (r"다더라\.$", "다고 합니다."), (r"나왔어\.$", "나왔습니다."), (r"어\.$", "어요."),
]
REQ_TYPES = [
    ("정보요청", r"알려|안내|여쭙|가능한지|되는지|맞는지|문의|궁금|보여|말씀|확인할 수"),
    ("취소·변경요청", r"취소|철회|변경"),
    ("재조사요청", r"다시|재채점|재조사|재검토"),
    ("보상요청", r"보상|배상|환불"),
    ("처리기한문의", r"까지|언제|기한|빨리"),
    ("이의제기", r"이의|잘못"),
]


def _taxonomy_labels() -> dict[str, dict]:
    return {t["id"]: t for t in config.taxonomy()["toxicity"]}


def _sentences(text: str) -> list[tuple[int, int]]:
    pts = insertion_points(text)
    return [(a, b) for a, b in zip(pts, pts[1:]) if text[a:b].strip()]


def _merge(spans: list[dict]) -> list[dict]:
    out: list[dict] = []
    for s in sorted(spans, key=lambda s: (s["start"], -s["end"])):
        if out and s["start"] < out[-1]["end"]:
            if s["end"] > out[-1]["end"]:
                out[-1]["end"] = s["end"]
            continue
        out.append(dict(s))
    return out


def find_spans(text: str) -> list[dict]:
    spans = []
    for label, pats in PATTERNS.items():
        for p in pats:
            spans += [{"start": m.start(), "end": m.end(), "label": label} for m in re.finditer(p, text)]
    for w in list(config.lexicon("profanity")) + list(config.lexicon("intensifier")):
        spans += [{"start": m.start(), "end": m.end(), "label": "PROFANITY"} for m in re.finditer(re.escape(w), text)]
    for w in config.lexicon("insult"):
        if w not in INSULT_WORD_SKIP:
            spans += [{"start": m.start(), "end": m.end(), "label": "INSULT"} for m in re.finditer(re.escape(w), text)]
    # 라벨마다 겹치는 구간을 합친다
    by_label: dict[str, list[dict]] = {}
    for s in spans:
        by_label.setdefault(s["label"], []).append(s)
    return sorted((s for v in by_label.values() for s in _merge(v)), key=lambda s: s["start"])


def is_banmal(sentence: str) -> bool:
    """문장 끝이 반말인지 (존댓말 끝맺음이면 False). BANMAL_END 는 '~니다'의 '다'에도 걸리므로 존댓말을 먼저 거른다."""
    s = sentence.strip()
    return bool(BANMAL_END.search(s)) and not POLITE_END.search(s)


def soften(sentence: str) -> str:
    s = sentence.strip()
    for pat, rep in SOFTEN:
        new = re.sub(pat, rep, s)
        if new != s:
            s = new
            if not pat.startswith("^("):  # 앞머리 감탄사 제거 뒤에는 끝맺음 규칙을 계속 적용
                break
    return s


def _req_type(sentence: str) -> str:
    for t, pat in REQ_TYPES:
        if re.search(pat, sentence):
            return t
    return "조치요청"


def extract_requirements(sentences: list[str], original: str) -> dict:
    requests, facts = [], []
    for s in sentences:
        if any(re.search(p, s) for p in LEGIT):
            continue
        if REQ_CUE.search(s):
            target = re.sub(r"\s*(을|를)?\s*(해 주세요|주세요|요청드립니다|부탁드립니다|바랍니다|해 주시고)\.?$", "", s)
            requests.append({"type": _req_type(s), "target": target.strip(" .,"), "detail": s})
        elif len(facts) < 4:
            facts.append(s)
    dl = DEADLINE.search(original)
    loc = LOCATION.search(original)
    return {"requests": requests, "facts": facts, "deadline": dl.group(0) if dl else "",
            "location": loc.group(0).strip() if loc else ""}


def intensity_of(labels: set[str], text: str, has_legit: bool) -> int:
    if labels & DANGER:
        return 4
    if labels & {"PROFANITY", "INSULT", "DISCRIMINATION"}:
        return 3
    if "RUDE" in labels:
        return 2
    if has_legit or any(re.search(p, text) for p in ANGER):
        return 1
    return 0


def is_rude(text: str) -> bool:
    polite = banmal = 0
    for a, b in _sentences(text):
        s = text[a:b].strip()
        if POLITE_END.search(s):
            polite += 1
        elif BANMAL_END.search(s):
            banmal += 1
    return banmal > 0 and banmal >= polite


# 엔진
class RuleEngine:
    name = "rule"
    title = "규칙 기반 (임시)"

    PRIORITY = ["THREAT", "PRIVACY", "SEXUAL", "INTIMIDATION", "DISCRIMINATION", "INSULT"]

    def run(self, text: str) -> dict:
        spans = find_spans(text)
        kept, legit, display = [], [], []
        for a, b in _sentences(text):
            raw = text[a:b]
            sa = a + len(raw) - len(raw.lstrip())
            sb = a + len(raw.rstrip())
            inside_spans = [s for s in spans if a <= s["start"] < b]
            inside = {s["label"] for s in inside_spans}
            if inside & HIGH_DROP:
                # 모욕·위협이 든 문장은 통째로 빼고, 원문 화면에서는 문장 전체를 표시
                display.append({"start": sa, "end": sb, "label": next(l for l in self.PRIORITY if l in inside)})
                continue
            sent = raw
            if "PROFANITY" in inside:
                # 욕설 단어만 지우고, 남은 내용이 거의 없으면 문장째 뺀다
                for s in sorted(inside_spans, key=lambda s: -s["start"]):
                    sent = sent[: s["start"] - a] + sent[s["end"] - a:]
                sent = re.sub(r"\s+", " ", sent).strip(" ,")
                if len(re.sub(r"[^가-힣]", "", sent)) < 6:
                    display.append({"start": sa, "end": sb, "label": "PROFANITY"})
                    continue
                display += [dict(s) for s in inside_spans]
            sent = sent.strip()
            if any(re.search(p, sent) for p in LEGIT):
                legit.append(sent)  # 정당한 항의는 그대로 보존
                kept.append(sent)
                continue
            if any(re.search(p, sent) for p in RUDE_FILLER) and not REQ_CUE.search(soften(sent)):
                display.append({"start": sa, "end": sb, "label": "RUDE"})
                continue
            kept.append(soften(sent))
        labels = {s["label"] for s in spans}
        if is_rude(text):
            labels.add("RUDE")
        return {"cleaned": " ".join(kept), "spans": sorted(display, key=lambda s: s["start"]), "legit": legit,
                "labels": labels, "requirements": extract_requirements(kept, text),
                "notes": ["규칙 기반 임시 엔진입니다. 학습한 정화 모델이나 Claude 를 연결하면 문장을 자연스럽게 다시 씁니다."]}


class ClaudeEngine:
    name = "claude"
    title = "Claude (지시만, 파인튜닝 없음)"

    def __init__(self):
        from .llm import make_backend

        self.backend = make_backend("anthropic", config.synth(), [])
        schema = output_schema()
        schema["properties"]["toxic_spans"] = {"type": "array", "items": {
            "type": "object", "properties": {"text": {"type": "string"},
                                             "label": {"type": "string", "enum": config.toxicity_labels()}},
            "required": ["text", "label"], "additionalProperties": False}}
        schema["properties"]["legit_phrases"] = {"type": "array", "items": {"type": "string"}}
        schema["required"] += ["toxic_spans", "legit_phrases"]
        self.schema = schema
        labels = ", ".join(f"{t['id']}({t['name']})" for t in config.taxonomy()["toxicity"])
        self.system = (
            f"{SFT_SYSTEM}\n위험 유형(risk_labels)은 다음 중에서 고르세요: {labels}. "
            "강도(intensity)는 0 정중 / 1 정당한 분노 / 2 무례 / 3 욕설·모욕 / 4 협박·성희롱·스토킹. "
            "toxic_spans 에는 걷어낸 공격적 표현을 원문에 있는 그대로 옮겨 적고 라벨을 붙이세요. "
            "legit_phrases 에는 정당한 항의(국민신문고·감사 청구·법적 대응·언론 제보 예고 등)를 원문 그대로 적으세요. "
            "requests 의 target 은 요구 대상, detail 은 무엇을 해 달라는지 짧게 적으세요."
        )

    def run(self, text: str) -> dict:
        from .llm import LLMTask

        task = LLMTask("demo", "clean", self.system, text, self.schema, config.synth()["llm"]["tone_effort"])
        res = self.backend._call(task)
        if res.data is None:
            raise RuntimeError(res.error or "응답 없음")
        d = res.data
        spans, cursor = [], {}
        for s in d.get("toxic_spans", []):
            frag = s.get("text", "").strip()
            if not frag:
                continue
            start = text.find(frag, cursor.get(frag, 0))
            if start >= 0:
                cursor[frag] = start + len(frag)
                spans.append({"start": start, "end": start + len(frag), "label": s["label"]})
        return {"cleaned": d["cleaned"], "spans": sorted(spans, key=lambda s: s["start"]),
                "legit": d.get("legit_phrases", []), "labels": set(d.get("risk_labels", [])),
                "requirements": d["requirements"], "intensity": d.get("intensity"), "notes": []}


def load_precomputed() -> dict[str, dict]:
    try:
        return json.loads(PRECOMPUTED.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


class LocalModelEngine:
    """학습한 민원 쿠션 3B 를 이 노트북의 llama.cpp 서버(OpenAI 호환)로 실행한다."""
    name = "cushion"
    title = "민원 쿠션 3B (이 노트북에서 실행)"

    def __init__(self, url: str = LLAMA_URL):
        self.url = url.rstrip("/")
        self.cache = load_precomputed()

    def online(self) -> bool:
        try:
            with urlopen(f"{self.url}/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False

    def generate(self, text: str, on_token=None) -> str:
        body = {"messages": [{"role": "system", "content": SFT_SYSTEM}, {"role": "user", "content": text}],
                "temperature": 0, "max_tokens": 768, "stream": True, "cache_prompt": True}
        req = Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
        parts = []
        with urlopen(req, timeout=300) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                tok = (json.loads(data)["choices"][0].get("delta") or {}).get("content")
                if tok:
                    parts.append(tok)
                    if on_token:
                        on_token(tok)
        return "".join(parts)

    def run(self, text: str, on_token=None, use_cache: bool = True) -> dict:
        hit = self.cache.get(text) if use_cache else None
        if hit:
            raw, secs = hit["output"], hit.get("seconds")
        else:
            t0 = time.time()
            raw = self.generate(text, on_token)
            secs = time.time() - t0
        out = self.parse(text, raw)
        out["cached"] = bool(hit)
        out["gen_seconds"] = secs
        out["raw"] = raw
        if hit:
            out["notes"].append(f"발표용으로 미리 생성해 둔 결과입니다 (같은 모델·같은 입력, 당시 {secs:.0f}초).")
        return out

    @staticmethod
    def parse(text: str, raw: str) -> dict:
        d, ok = parse_prediction({"output": raw})
        if not ok:
            raise RuntimeError("모델 출력을 JSON 으로 읽지 못했습니다")
        cleaned = (d.get("cleaned") or "").strip()
        # 정화문에 남지 않은(또는 크게 바뀐) 원문 문장 = 걸러내거나 순화한 부분
        spans = []
        for a, b in _sentences(text):
            seg = text[a:b]
            sa, sb = a + len(seg) - len(seg.lstrip()), a + len(seg.rstrip())
            if containment(text[sa:sb], cleaned) < 0.5:
                found = find_spans(text[sa:sb])
                spans.append({"start": sa, "end": sb, "label": found[0]["label"] if found else "RUDE"})
        legit = [s for s in re.split(r"(?<=[.!?])\s+", cleaned) if any(re.search(p, s) for p in LEGIT)]
        req = d.get("requirements") if isinstance(d.get("requirements"), dict) else {}
        intensity = d.get("intensity")
        return {"cleaned": cleaned, "spans": spans, "legit": legit,
                "labels": set(d.get("risk_labels") or []) & set(config.toxicity_labels()),
                "requirements": {"requests": [q for q in req.get("requests") or [] if isinstance(q, dict)],
                                 "facts": [f for f in req.get("facts") or [] if isinstance(f, str)],
                                 "deadline": req.get("deadline") or "", "location": req.get("location") or ""},
                "intensity": intensity if isinstance(intensity, int) else None, "notes": []}


class ClassifierOverlay:
    """학습한 분류기가 있으면 문장마다 위험 유형을 판정해 규칙·Claude 판정을 대체한다(학습 모델 판정과는 합친다)."""

    def __init__(self, model_dir: Path):
        from .train_classifier import Classifier

        self.clf = Classifier(model_dir, device="cpu")

    def toxicity(self, original: str, cleaned: str, top: int = 3) -> list[dict]:
        """원문과 정화문을 문장 단위로 다시 재서, 라벨마다 가장 높은 유해성 점수를 비교한다."""
        def peak(text: str) -> dict[str, float]:
            sents = [text[a:b] for a, b in _sentences(text)] or [text]
            best: dict[str, float] = {}
            for s in self.clf.scores(sents):
                for k, v in s.items():
                    best[k] = max(best.get(k, 0.0), v)
            return best

        before = peak(original)
        after = peak(cleaned) if cleaned.strip() else {k: 0.0 for k in before}
        specific = sorted((k for k in before if k != "OFFENSIVE"), key=lambda k: -before[k])[:top - 1]
        return [{"id": k, "before": round(before[k], 3), "after": round(after.get(k, 0.0), 3)}
                for k in ["OFFENSIVE", *specific] if k in before]

    def apply(self, text: str, out: dict, merge: bool = False) -> dict:
        sents = _sentences(text)
        labels_per = self.clf.labels([text[a:b] for a, b in sents]) if sents else []
        labels = {l for ls in labels_per for l in ls if l != "OFFENSIVE"}
        if merge:
            labels |= set(out["labels"])
        covered = {(s["start"], s["label"]) for s in out["spans"]}
        for (a, b), ls in zip(sents, labels_per):
            for l in ls:
                if l in HIGH_DROP | {"PROFANITY"} and not any(a <= s["start"] < b and s["label"] == l for s in out["spans"]):
                    if (a, l) not in covered:
                        out["spans"].append({"start": a, "end": b, "label": l})
        out["labels"] = labels
        out["spans"].sort(key=lambda s: s["start"])
        out["notes"].append("위험 유형은 학습한 분류기가 판정했습니다.")
        return out


class Analyzer:
    def __init__(self, backend: str = "auto", llama_url: str = LLAMA_URL):
        self.engines = {}
        local = LocalModelEngine(llama_url)
        self.local_online = local.online()
        if self.local_online or local.cache:
            self.engines["cushion"] = local
        self.engines["rule"] = RuleEngine()
        self.claude_error = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                self.engines["claude"] = ClaudeEngine()
            except Exception as e:  # anthropic 미설치 등
                self.claude_error = str(e)
        self.overlay = None
        if (CLASSIFIER_DIR / "thresholds.json").exists():
            try:
                self.overlay = ClassifierOverlay(CLASSIFIER_DIR)
            except Exception as e:
                self.overlay_error = str(e)
        auto = next(k for k in ("cushion", "claude", "rule") if k in self.engines)
        self.default = backend if backend in self.engines else auto

    def status(self) -> dict:
        return {
            "default": self.default,
            "engines": [{"id": k, "title": e.title} for k, e in self.engines.items()],
            "classifier": bool(self.overlay),
            "local_online": self.local_online,
            "precomputed": len(self.engines["cushion"].cache) if "cushion" in self.engines else 0,
            "claude_hint": None,
        }

    def guard(self, text: str, out: dict) -> dict:
        """학습 모델 출력 뒤 안전장치.
        1) 분류기가 정화문에서 위험 문장을 찾으면 뺀다 (정당한 항의는 예외)
        2) 반말이 남은 문장은 규칙으로 존댓말로 바꾼다
        3) 원문과 거의 겹치지 않는 긴 문장은 '표현이 많이 달라짐'으로 표시해 담당자가 대조하게 한다.
           주의: 강도 2~4 는 입력 자체가 말투를 바꾼 글이라 정답 정화문도 44%가 이 표시에 걸린다
           → '지어낸 문장 판정'이 아니라 '확인 권장' 표시로만 쓴다."""
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", out["cleaned"]) if s.strip()]
        labs = self.overlay.clf.labels(sents) if (self.overlay and sents) else [[] for _ in sents]
        if GENDER_RULE:
            labs = [list(ls) + ["DISCRIMINATION"] if is_gender_hate(s) and "DISCRIMINATION" not in ls else ls
                    for s, ls in zip(sents, labs)]
        drop = HIGH_DROP | {"PROFANITY"}
        if GUARD_V2:
            osents = [text[a:b].strip() for a, b in _sentences(text)]
            obad = [set(l) & drop for l in self.overlay.clf.labels(osents)] if (self.overlay and osents) else []
            if GENDER_RULE:
                obad = [b | ({"DISCRIMINATION"} if is_gender_hate(o) else set()) for b, o in zip(obad, osents)]
            reqs = [q.get("target", "") for q in ((out.get("requirements") or {}).get("requests") or []) if isinstance(q, dict)]
        kept, removed, softened = [], [], 0
        out.setdefault("guard_flagged", [])
        for s, ls in zip(sents, labs):
            bad = set(ls) & drop
            if bad and not any(re.search(p, s) for p in LEGIT):
                if GUARD_V2:
                    sims = [containment(s, o) for o in osents]
                    if sims and max(sims) >= SOURCE_MATCH_TH:
                        src_bad = obad[sims.index(max(sims))]
                    else:
                        src_bad = set().union(*obad) if obad else set()
                    if not src_bad:                       # ① 원문에서는 위험하지 않았던 문장 → 오탐으로 보고 남긴다
                        out["guard_flagged"].append({"text": s, "labels": sorted(bad), "reason": "원문은 안전"})
                        bad = set()
                    elif any(t and containment(t, s) >= REQ_PROTECT_TH for t in reqs):   # ② 요구가 든 문장 → 남기고 표시
                        out["guard_flagged"].append({"text": s, "labels": sorted(bad), "reason": "요구 포함, 확인 필요"})
                        bad = set()
                if bad:
                    removed.append({"text": s, "labels": sorted(bad)})
                    continue
            if "RUDE" in ls or (GUARD_V2 and is_banmal(s)):
                new = soften(s)
                if new != s:
                    softened += 1
                    s = new
            kept.append(s)
        out["cleaned"] = " ".join(kept)
        out["guard_removed"] = removed
        out["softened"] = softened
        # 짧은 요청 문장('조속히 교체해 주세요')은 바꿔 쓰기만 해도 겹침이 0 이라 긴 문장만 본다
        out["unverified"] = [s for s in kept
                             if len(re.sub(r"\s", "", s)) >= UNVERIFIED_MIN_LEN and containment(s, text) < UNVERIFIED_TH]
        if removed:
            out["notes"].append(f"안전장치: 분류기가 정화문에 남은 위험 문장 {len(removed)}개를 추가로 걸렀습니다.")
        if softened:
            out["notes"].append(f"안전장치: 반말이 남은 {softened}문장을 존댓말로 고쳤습니다.")
        return out

    def analyze(self, text: str, backend: str | None = None, on_token=None) -> dict:
        text = text.strip()
        name = backend if backend in self.engines else self.default
        t0 = time.time()
        notes = []
        try:
            if name == "cushion":
                out = self.engines[name].run(text, on_token=on_token)
            else:
                out = self.engines[name].run(text)
        except Exception as e:
            notes.append(f"{self.engines[name].title} 실패 → 규칙 기반으로 처리했습니다 ({e})")
            name = "rule"
            out = self.engines["rule"].run(text)
        if self.overlay:
            out = self.overlay.apply(text, out, merge=name == "cushion")
        if name == "cushion":
            out = self.guard(text, out)
        notes += out.get("notes", [])

        tax = _taxonomy_labels()
        labels = out["labels"]
        intensity = out.get("intensity")
        if intensity is None or name == "rule" or (self.overlay and name != "cushion"):
            intensity = intensity_of(labels, text, bool(out["legit"]))
        elif name == "cushion":  # 분류기가 더 위험한 유형을 찾았으면 강도를 올린다
            intensity = max(intensity, intensity_of(labels, text, bool(out["legit"])))
        order = config.toxicity_labels()
        label_info = [{"id": l, "name": tax[l]["name"], "severity": tax[l]["severity"], "guide": tax[l].get("guide", "")}
                      for l in sorted(labels & set(order), key=order.index)]
        return {
            "backend": name,
            "backend_title": self.engines[name].title + (" + 학습 분류기" if self.overlay else ""),
            "elapsed_ms": int((time.time() - t0) * 1000),
            "original": text,
            "cleaned": out["cleaned"],
            "intensity": intensity,
            "labels": label_info,
            "spans": out["spans"],
            "legit": out["legit"],
            "requirements": out["requirements"],
            "filter_compare": compare_with_filter(text, out),
            "toxicity": [{**t, "name": tax[t["id"]]["name"] if t["id"] in tax else "공격성 (전체)"}
                         for t in self.overlay.toxicity(text, out["cleaned"])] if self.overlay else [],
            "local": name == "cushion",
            "guard_removed": out.get("guard_removed", []),
            "softened": out.get("softened", 0),
            "unverified": out.get("unverified", []),
            "cached": out.get("cached", False),
            "gen_seconds": out.get("gen_seconds"),
            "notes": notes,
        }


def compare_with_filter(text: str, out: dict) -> dict:
    """'욕설 사전 단어가 든 문장을 지우는' 단순 필터라면 무엇을 잃고 무엇을 놓치는지."""
    words = list(config.lexicon("profanity")) + list(config.lexicon("intensifier")) + list(config.lexicon("insult"))
    filtered = predict_rule({"id": "-", "text": text}, words)["cleaned"]
    lost = [q for q in out["requirements"].get("requests", [])
            if containment(q.get("target", ""), filtered) < 0.6 and containment(q.get("target", ""), text) >= 0.6]
    missed = [s for s in out["spans"] if s["label"] in HIGH_DROP and containment(text[s["start"]:s["end"]], filtered) >= 0.6]
    return {"cleaned": filtered, "lost_requests": len(lost), "missed_threats": len(missed),
            "missed_labels": sorted({s["label"] for s in missed})}


def load_examples() -> list[dict]:
    return json.loads((config.ROOT / "demo" / "examples.json").read_text(encoding="utf-8"))
