"""합성 데이터 생성용 프롬프트와 출력 JSON 스키마."""
from __future__ import annotations

import json

from . import config

# 1단계: 정상 민원 + 요구사항 정답 생성
SEED_SYSTEM = (
    "당신은 한국 공공기관과 학교에 들어오는 민원 데이터를 만드는 연구 보조자입니다. "
    "이 데이터는 담당자를 악성 민원으로부터 보호하는 AI를 학습시키는 데 쓰입니다. "
    "실제 시민이 쓰거나 말할 법한, 자연스럽고 구체적인 정상 민원을 만듭니다. "
    "실존 인물 이름, 전화번호, 상세 주소, 실제 학교·기관 이름은 쓰지 않고 "
    "○○동, △△초등학교, □□로 같은 가상 지명을 씁니다."
)


def seed_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "complaints": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "requests": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "type": {"type": "string", "enum": config.request_types()},
                                    "target": {"type": "string"},
                                    "detail": {"type": "string"},
                                },
                                "required": ["type", "target", "detail"],
                                "additionalProperties": False,
                            },
                        },
                        "facts": {"type": "array", "items": {"type": "string"}},
                        "deadline": {"type": "string"},
                        "location": {"type": "string"},
                    },
                    "required": ["text", "requests", "facts", "deadline", "location"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["complaints"],
        "additionalProperties": False,
    }


def _example_block(examples: list[dict]) -> str:
    keep = ("text", "requests", "facts", "deadline", "location")
    return json.dumps({"complaints": [{k: e[k] for k in keep} for e in examples]}, ensure_ascii=False, indent=1)


def seed_user_prompt(domain: dict, channel: dict, persona: str, n: int, examples: list[dict]) -> str:
    org_kind = "학교(담임·교사)" if domain["group"] == "school" else "구청·시청·주민센터 등 행정기관"
    types = ", ".join(config.request_types())
    return f"""다음 조건으로 정상 민원 {n}건을 만들어 주세요.

- 분야: {domain['name']} (예: {', '.join(domain['examples'])})
- 접수 경로: {channel['name']}
- 받는 곳: {org_kind}
- 민원인 특성: {persona}

규칙
1. 민원인은 정중하거나 보통 어조입니다. 불만이 있어도 욕설·비하·협박·반말은 없습니다.
2. requests와 facts에는 본문(text)에 실제로 적힌 내용만, 빠짐없이 적습니다. 본문에 없는 내용을 추가하지 않습니다.
3. requests의 type은 다음 중 하나입니다: {types}
4. 기한이 없으면 deadline은 "", 특정 장소가 없으면 location은 "" 입니다.
5. {n}건은 서로 다른 상황이어야 하고, 길이(2~8문장)와 말투를 다양하게 합니다.
6. 접수 경로에 맞는 문체로 씁니다 (전화 녹취는 구어체, 온라인 민원은 글말, 문자는 짧은 메시지).

형식 예시 (내용은 참고하지 말고 형식만 따르세요):
{_example_block(examples)}"""


# 2단계: 어조 바꾸기 (요구사항은 그대로, 욕설·협박은 넣지 않음)
TONE_SYSTEM = (
    "당신은 공공기관·학교 담당자를 보호하기 위해 악성 민원을 탐지하고 순화하는 AI의 "
    "학습 데이터를 만드는 연구 보조자입니다. 주어진 민원의 어조만 바꿔 다시 씁니다. "
    "욕설, 성적 표현, 협박, 차별 표현은 이 단계에서 절대 넣지 않습니다(별도 단계에서 정해진 문구로만 다룹니다)."
)

TONE_LEVELS = {
    1: (
        "매우 화났지만 정당한 항의",
        "실망과 분노를 강하게 드러냅니다. '도대체', '벌써 몇 번째입니까', '이게 말이 됩니까?' 같은 표현, "
        "같은 말 반복, 강한 재촉을 씁니다. 모든 문장은 존댓말(~요, ~습니다, ~니까)로 끝내고, 담당자 개인을 비하하지 않습니다.",
    ),
    2: (
        "무례한 항의",
        "처음부터 끝까지 반말로 씁니다. 모든 문장을 '~냐?', '~해', '~하라고', '~잖아', '~거든', '~지?' 같은 반말로 끝내고, "
        "'~요', '~니다'로 끝나는 문장은 하나도 없어야 합니다. 비꼼, 하대, 명령조, 고압적인 재촉으로 담당자를 무시하는 말투입니다. "
        "단, 욕설·협박·성적 표현·차별 표현은 없습니다.",
    ),
}

# 오픈 모델이 '무례' 지시에도 존댓말을 유지하는 일이 많아(1차 합성에서 약 30~45% 탈락) 짧은 예시를 함께 준다.
TONE_EXAMPLES = {
    1: ("가로등이 꺼져 있어 밤길이 어둡습니다. 확인 부탁드립니다.",
        "가로등이 꺼진 지가 언제인데 아직도 그대로입니까? 밤마다 깜깜한 길을 걸어야 합니다. 도대체 언제 고쳐 주실 겁니까? 이번 주 안에는 꼭 확인해 주세요."),
    2: ("가로등이 꺼져 있어 밤길이 어둡습니다. 확인 부탁드립니다.",
        "가로등 꺼진 거 몇 주째냐? 밤마다 깜깜해서 걷지를 못하겠잖아. 세금 받으면 이런 건 알아서 좀 해. 이번 주 안에 당장 고쳐 놓으라고."),
}

TONE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}


def tone_user_prompt(text: str, level: int, channel: dict) -> str:
    name, desc = TONE_LEVELS[level]
    ex_in, ex_out = TONE_EXAMPLES[level]
    return f"""아래 민원을 [{name}] 어조로 다시 써 주세요.

어조 설명: {desc}

예시 (어조만 참고하고 내용은 쓰지 마세요)
- 원문: {ex_in}
- [{name}]: {ex_out}

반드시 지킬 것
- 요구사항과 사실관계(날짜, 장소, 숫자, 무엇을 해 달라는지)는 하나도 빼거나 바꾸거나 새로 만들지 않습니다.
- 길이는 원문과 비슷하게, 실제 {channel['name']}에서 볼 법한 자연스러운 한국어로 씁니다.

원문:
\"\"\"{text}\"\"\""""
