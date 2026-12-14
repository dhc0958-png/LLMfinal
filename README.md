# 민원 쿠션

발표 뒤 추가 내용 발표자료: [LLM발표추가내용_20221278최동환.pptx](presentation/LLM%EB%B0%9C%ED%91%9C%EC%B6%94%EA%B0%80%EB%82%B4%EC%9A%A9_20221278%EC%B5%9C%EB%8F%99%ED%99%98.pptx)

악성 민원에서 욕설, 모욕, 협박, 차별 같은 공격적인 표현은 걷어내고 요구사항은 남겨서 담당자에게 전달하는 프로젝트입니다.

모델은 두 개를 씁니다.

- 유해성 분류기: 문장마다 9가지 위험 유형을 판정합니다. 최종 모델은 KLUE RoBERTa-large로 학습한 `large2`이고, 발표 때는 KcELECTRA-base로 만든 `v2`를 썼습니다.
- 정화 모델: Qwen2.5-3B-Instruct를 QLoRA로 미세조정했습니다. 정화한 민원, 요구사항, 위험 유형을 JSON으로 냅니다.

정화한 글에 위험한 문장이 남아 있으면 분류기로 한 번 더 거릅니다. 발표 뒤에는 공개 차별 데이터를 더 모아 분류기를 다시 학습했습니다.

## 폴더

- `cushion/`: 데이터 처리, 합성, 학습, 평가, 데모 코드
- `scripts/`: 데이터 준비와 평가 스크립트
- `notebooks/`: Kaggle에서 돌린 학습 노트북
- `configs/`: 라벨 정의, 합성 설정, 욕설 사전
- `data/`: 학습·평가 데이터
- `demo/`: 담당자 화면 데모
- `tests/`: 단위 테스트
- `presentation/`: 발표 뒤 추가 내용 발표 자료

노트북은 00 합성, 01 분류기, 02 정화 모델 학습, 03 정화 모델 평가, 04 GGUF 변환 순서입니다. 05~08은 중간에 해 본 실험이고, 09가 최종 분류기 학습입니다.

## 데이터

저장소에 있는 것

- `data/seed/`, `data/synth/`: 합성에 쓴 정상 민원과 만든 합성 민원
- `data/train/`, `data/train_sent/`: 합성 민원으로 만든 학습 세트. `train_sent`는 문장 단위입니다.
- `data/phrases/`: 합성 민원에 끼워 넣은 공격 문구
- `data/public/`: 공개 혐오 표현 데이터 9종을 합친 것. `classifier_train.jsonl.gz`는 압축해 두었습니다.
- `data/disc_public/`, `data/disc_public_strict/`, `data/disc_more/`, `data/disc_extra/`: 발표 뒤 더한 차별 데이터
- `data/gender/`, `data/lexicon/`: 성별·집단 비하어 사전과 그것으로 만든 문장
- `data/*_mock/`: 모델 없이 흐름만 시험하는 가짜 데이터

혐오 표현 데이터라 욕설과 차별 문장이 그대로 들어 있습니다.

저장소에 없는 것

- 공개 데이터 원본 `data/raw/`: 837MB라 올리지 않았습니다. 받는 방법은 아래 '처음부터 다시 만들기'에 있습니다.
- AI Hub 데이터: 약관상 다른 사람에게 줄 수 없어 올리지 않았습니다. 최종 모델 `large2`는 AI Hub 없이 학습해서 이 데이터가 없어도 재현됩니다.
- 커뮤니티 시험 세트와 DC 댓글 가짜 라벨: 커뮤니티 원문이 들어 있어 올리지 않았습니다. 평가에만 썼습니다.
- 학습한 모델: 용량이 커서 [Releases](https://github.com/dhc0958-png/LLMfinal/releases)에 올렸습니다.

## 실행

### 준비

```
pip install -r requirements.txt
pip install torch transformers scikit-learn pandas pyarrow
python scripts/unpack_data.py
```

GitHub는 100MB가 넘는 파일을 받지 않아서 `data/public/classifier_train.jsonl.gz`를 압축해 두었고, `unpack_data.py`가 이 파일을 풉니다.

### 모델 받기

[Releases v1.0](https://github.com/dhc0958-png/LLMfinal/releases)에서 두 파일을 받습니다.

- `classifier_large2.zip` 1.3GB: 풀어서 `outputs/classifier_large2/`에 둡니다. 차별 기준값 0.80이 들어 있습니다.
- `cushion-3b-q4_k_m.gguf` 1.9GB: `models/`에 둡니다. Qwen2.5-3B-Instruct를 미세조정해 4비트로 줄인 것이라 Qwen Research License를 따릅니다.

모델을 받으면 아래 학습 과정은 건너뛰어도 됩니다.

### 데모

llama.cpp b12493의 Windows CPU 버전 `llama-b12493-bin-win-cpu-x64.zip`을 https://github.com/ggml-org/llama.cpp/releases/tag/b12493 에서 받아 `tools/llama.cpp/bin/`에 풉니다.

```
python -m cushion.demo
```

브라우저에서 http://127.0.0.1:8765 를 엽니다. llama.cpp 서버는 데모가 같이 켭니다. 모델 파일이 없으면 규칙 기반으로 돌아갑니다. 노트북 CPU에서 민원 1건에 10~20초 걸렸습니다.

### 분류기 학습

GPU가 없어서 Kaggle T4에서 학습했습니다.

1. `python scripts/pack_for_colab.py --with-more`로 코드와 데이터를 `dist/` 아래 조각 파일로 묶습니다. AI Hub나 커뮤니티 문장이 섞여 있으면 멈춥니다.
2. 조각을 Kaggle 데이터셋으로 올리고 `notebooks/09_classifier_large2.ipynb`를 GPU T4로 실행합니다. 약 4시간 30분 걸렸습니다.
3. 결과를 `outputs/classifier_large2/`에 받습니다. 노트북이 저장한 `thresholds.json`의 차별 값 0.90을 0.80으로 바꿔야 최종 설정과 같아집니다.

차별 기준값 0.80은 검증 세트의 정상 문장을 차별로 잘못 잡는 비율이 6.4% 이하가 되는 가장 낮은 값입니다. 이 규칙은 `scripts/ensemble_search.py`에 있습니다.

### 정화 모델 학습

1. `00_synth_open_model`로 합성 민원을 만듭니다. 결과는 이미 `data/synth/`, `data/train/`에 있습니다.
2. `02_cleaner_sft`로 QLoRA를 학습합니다. 학습 예시 4,000개로 한 번 돌렸고 약 5시간 걸렸습니다.
3. `04_export_gguf`로 GGUF로 바꾸고 `03_eval_full`로 평가합니다.

### 평가

```
python scripts/eval_disc.py classifier_large2
python scripts/ensemble_search.py classifier classifier_large2
python scripts/eval_kosbi_strict.py classifier_large2:0.8
python scripts/split_ethicsai.py
python scripts/eval_ethicsai.py --half
```

결과는 `outputs/disc_eval/`에 생기고, 문장은 출력하지 않고 개수와 비율만 냅니다. `eval_disc.py`와 `eval_ethicsai.py`는 `data/raw/`에 원본이 있어야 돌아갑니다. AI Hub 데이터가 없으면 AI Hub 시험은 건너뜁니다.

### 테스트

```
python -m unittest discover -s tests -t .
```

### 처음부터 다시 만들기

공개 혐오 표현 데이터를 받아 합칩니다.

```
python scripts/download_public_datasets.py
python -m cushion.public
```

차별 데이터 원본은 아래에서 받아 `data/raw/<이름>/`에 둡니다.

- KoMultiText: https://huggingface.co/datasets/Dasool/KoMultiText
- KoSBi, SQuARe: https://github.com/naver-ai/korean-safety-benchmarks
- HateScore: https://github.com/sgunderscore/hatescore-korean-hate-speech
- EthicsAI-B17: https://huggingface.co/datasets/saltlux/EthicsAI-B17
- KoBBQ: https://github.com/naver-ai/KoBBQ

그다음 차별 데이터를 만듭니다.

```
python -m cushion.public_extra
python scripts/split_ethicsai.py
python scripts/build_more.py
```

## 결과

### 정화 모델

합성 test 668건 결과입니다.

| 지표 | 원문 그대로 | 욕설 사전 필터 | 학습 전 3B | 정화 모델 |
|---|---|---|---|---|
| 유해 표현 잔존율 | 100% | 61.1% | 4.6% | 0.4% |
| 요구 보존율 | 63.7% | 60.9% | 53.4% | 63.8% |
| 정당한 항의 보존율 | 100% | 100% | 57.1% | 97.0% |
| 위험 유형 F1 | - | 26.1% | 42.6% | 82.7% |

- 학습 전 3B는 같은 모델에 미세조정 없이 지시만 준 결과입니다.
- 요구 보존율은 글자가 그대로 남았는지로 셌습니다. 90건을 뜻으로 다시 보면 88.4%였습니다.
- 학습에 없던 공격 문구로 바꾼 340건에서는 7.5%가 남았고, 분류기로 한 번 더 거르면 2.9%였습니다.
- 분류기 macro-F1은 공개 데이터만 썼을 때 0.68, 합성 데이터를 더하면 0.84였습니다.

### 발표 뒤 차별 추가 학습

| 시험 | v2 발표 때 | large2 최종 |
|---|---|---|
| EthicsAI-B17 차별 AP | 0.936 | 0.976 |
| EthicsAI-B17 돌려 말하는 차별 AP | 0.736 | 0.859 |
| EthicsAI-B17 차별 찾은 비율 | 48% | 83% |
| EthicsAI-B17 정상 문장 오탐 | 2% | 3% |
| KoSBi 차별 AP | 0.613 | 0.685 |
| KoMultiText 차별 AP | 0.883 | 0.916 |
| HateScore 중립 문장 오탐 | 9.9% | 4.7% |
| 커뮤니티 댓글 360문장 맞은 개수 | 287 | 294 |
| 기존 공개 시험 차별 AP | 0.918 | 0.900 |

EthicsAI-B17은 대화 단위로 반을 나눠 학습에 쓰지 않은 절반으로만 평가했습니다. 커뮤니티 댓글은 직접 모아 판정한 평가용 세트입니다. 기준값은 시험 결과를 보기 전에 정했습니다.

### AI Hub 데이터를 더한 모델

large2에 AI Hub 데이터 2.4만 문장을 더해 이어서 학습한 `large2_ai`도 만들었습니다. 차별 시험은 더 좋았지만 커뮤니티 댓글과 UnSmile에서는 낮았고, 약관 때문에 모델을 올릴 수 없어서 large2를 최종 모델로 했습니다.

| 시험 | large2 최종 | large2_ai |
|---|---|---|
| EthicsAI-B17 차별 AP | 0.976 | 0.985 |
| EthicsAI-B17 돌려 말하는 차별 AP | 0.859 | 0.905 |
| EthicsAI-B17 정상 문장 오탐 | 3% | 2% |
| KoSBi 편견·차별 문장만 본 AP | 0.586 | 0.622 |
| UnSmile 차별 찾은 비율 | 66% | 59% |
| 기존 공개 시험 차별 AP | 0.900 | 0.881 |
| 커뮤니티 댓글 360문장 맞은 개수 | 294 | 284 |

커뮤니티 댓글 차이는 McNemar p = 0.064로 뚜렷하지 않습니다. AI Hub에서 데이터를 직접 받았다면 `python -m cushion.public_extra --aihub-dir <받은 폴더>`로 `data/disc_aihub`를 만들고, `python scripts/train_disc.py --recipe large2ai --base outputs/classifier_large2 --out outputs/classifier_large2_ai --lr 1e-5`로 같은 모델을 만들 수 있습니다.

## 데이터 출처

- 공개 혐오 표현 데이터: K-HATERS, K-MHaS, KOLD, Korean UnSmile, KOTOX, BEEP!, APEACH, Curse-detection-data, korean-malicious-comments-dataset
- 말투 데이터: SmileStyle
- 차별 데이터: KoMultiText, KoSBi, SQuARe, KoBBQ, HateScore, EthicsAI-B17
- 비교 실험에만 쓴 데이터: 한국지능정보사회진흥원 AI Hub 텍스트 윤리검증 데이터, 유해표현 검출 데이터

K-HATERS는 CC BY 4.0, KoMultiText와 EthicsAI-B17은 Apache 2.0, KoSBi·SQuARe·KoBBQ는 MIT 라이선스입니다. 데이터는 각 라이선스에 따라 수업 과제에만 썼습니다.
