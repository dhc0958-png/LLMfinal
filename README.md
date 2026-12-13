# 민원 쿠션

악성 민원에서 욕설, 모욕, 협박, 차별 같은 공격적인 표현은 걷어내고 요구사항은 남겨서 담당자에게 전달하는 모델입니다.

두 모델을 함께 씁니다.

- 유해성 분류기: 9개 라벨 다중 분류 (무례, 욕설, 모욕, 차별·혐오, 협박, 위협·압박, 개인정보, 성희롱, 공격적 표현)
  - 최종 모델: KLUE RoBERTa-large, 차별 기준값 0.80 (`large2`)
  - 발표 때 모델: KcELECTRA-base (`v2`)
- 정화 모델: Qwen2.5-3B-Instruct를 QLoRA로 미세조정.
  정화된 민원, 요구사항, 위험 유형을 JSON으로 출력

정화 결과에 위험한 문장이 남아 있으면 분류기로 한 번 더 거릅니다.

발표 뒤에는 차별·혐오 표현을 더 잘 잡도록 공개 차별 데이터를 모아 분류기를 다시 학습했습니다.

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `cushion/` | 데이터 처리, 합성, 학습, 평가, 데모 코드 |
| `scripts/` | 데이터 준비, 추가 데이터 만들기, 평가 스크립트 |
| `notebooks/` | Kaggle에서 실행한 학습 노트북 |
| `configs/` | 라벨 정의, 합성 설정, 욕설 사전 |
| `data/` | 학습·평가 데이터 (아래 표) |
| `demo/` | 담당자 화면 데모 |
| `tests/` | 단위 테스트 |
| `presentation/` | 발표 뒤 추가한 내용(차별·혐오 추가 학습) 발표 자료 |

노트북 목록:

| 노트북 | 내용 |
|---|---|
| `00_synth_open_model` | 오픈 모델로 정상 민원을 만들고 강도 0~4의 악성 민원으로 바꾸기 |
| `01_classifier` | 분류기 학습 (KcELECTRA-base) |
| `02_cleaner_sft` | 정화 모델 QLoRA 학습 |
| `03_eval_full` | 정화 모델 평가 |
| `04_export_gguf` | 정화 모델을 GGUF로 변환 (데모용) |
| `05_gen_phrases`, `06_cleaner_v3` | 공격 표현 문구 추가와 정화 모델 추가 실험 |
| `07_base_eval` | 미세조정 전 3B 모델 비교 |
| `08_classifier_large` | 분류기 큰 모델 (RoBERTa-large) |
| `09_classifier_large2` | 최종 분류기: 큰 모델 + 공개 차별 데이터 |

## 데이터

### 저장소에 있는 데이터

| 위치 | 내용 |
|---|---|
| `data/seed/` | 합성에 쓴 정상 민원 예시 |
| `data/synth/` | 합성 민원 (정상 민원 → 강도별 악성 민원) |
| `data/train/` | 합성 민원으로 만든 분류기·정화 모델 학습 세트 (`classifier_*`, `sft_*`) |
| `data/train_sent/` | 합성 민원을 문장 단위로 나눈 분류기 학습 세트 |
| `data/phrases/` | 합성에 쓴 공격 표현 문구와 어려운 정상 예시 |
| `data/public/` | 공개 혐오 표현 데이터 9종을 우리 라벨로 합친 것 (`classifier_train.jsonl.gz`는 압축 파일) |
| `data/disc_public/` | 공개 차별 데이터: KoMultiText, KoSBi, HateScore |
| `data/disc_public_strict/` | 위와 같고, KoSBi 학습 문장은 편견·차별 세부 라벨만 차별로 본 것 |
| `data/disc_more/` | EthicsAI-B17 학습 절반, KoBBQ, SQuARe에서 만든 추가 학습 데이터 |
| `data/disc_extra/kobbq_train.jsonl` | KoBBQ에서 집단을 말하지만 차별은 아닌 문장 (`disc_more`의 재료) |
| `data/gender/` | 성별 비하어 사전으로 만든 민원 말투 문장 |
| `data/lexicon/` | 성별·집단 비하어 사전 |
| `data/*_mock/` | 모델 없이 흐름만 시험하는 가짜 데이터 |

혐오 표현 연구용 데이터라 욕설과 차별 문장이 그대로 들어 있습니다.

### 저장소에 없는 데이터

- 공개 데이터 원본 (`data/raw/`, 837MB): 아래 '처음부터 다시 만들기'의 방법으로 받습니다.
- AI Hub 데이터 (텍스트 윤리검증 558, 유해표현 검출 71833): 이용 약관상 다른 사람에게 줄 수 없습니다. AI Hub에서 직접 신청해서 받아야 합니다.
  - 이 데이터로 학습한 모델(`large2_ai`)은 차별 시험 성능이 더 좋았지만, 데이터 약관 때문에 모델과 학습 데이터를 저장소에 올리지 못했습니다. 아래 '결과'에 비교를 적었습니다.
  - 최종 모델(`large2`)은 AI Hub 없이 학습했기 때문에, 이 데이터가 없어도 최종 결과를 재현할 수 있습니다.
- 커뮤니티 시험 세트와 DC 댓글 가짜 라벨: 커뮤니티 원문이 들어 있어 올리지 않았습니다. 평가에만 썼고 학습에는 쓰지 않았습니다.
- 학습한 모델 파일: 용량 때문에 저장소 대신 [Releases](https://github.com/dhc0958-png/LLMfinal/releases)에 올렸습니다. 아래 '학습한 모델 받기'를 보세요.

## 재현 방법

### 1. 준비

```
pip install -r requirements.txt
pip install torch transformers scikit-learn pandas pyarrow
python scripts/unpack_data.py
```

`unpack_data.py`는 `data/public/classifier_train.jsonl.gz`를 풀어 줍니다. GitHub는 100MB가 넘는 파일을 받지 않아서 압축해 두었습니다.

### 학습한 모델 받기

다시 학습하지 않고 바로 실행하려면 [Releases](https://github.com/dhc0958-png/LLMfinal/releases)에서 모델 파일을 받습니다.

| 파일 | 크기 | 둘 곳 |
|---|---|---|
| `classifier_large2.zip` | 1.3GB | 풀어서 `outputs/classifier_large2/` |
| `cushion-3b-q4_k_m.gguf` | 1.9GB | `models/cushion-3b-q4_k_m.gguf` |

- 분류기는 `klue/roberta-large`를 미세조정한 최종 모델입니다. 차별 기준값 0.80이 이미 들어 있고, AI Hub 데이터는 쓰지 않았습니다.
- 정화 모델은 `Qwen2.5-3B-Instruct`를 미세조정해 4비트로 줄인 것입니다. Qwen Research License(비상업 연구용, https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)를 따릅니다.
- 정화 모델을 데모에서 쓰려면 llama.cpp 서버도 필요합니다. 아래 '5. 데모'를 보세요.

이 모델들을 받으면 2, 3번 학습은 건너뛰어도 됩니다.

### 2. 분류기 학습

GPU가 없어 Kaggle 노트북(T4)에서 학습했습니다.

1. `python scripts/pack_for_colab.py --with-more`를 실행합니다.
   - 코드와 데이터를 `dist/cushion_colab.zip.part00`… 조각으로 묶습니다.
   - AI Hub·커뮤니티 문장이 들어 있으면 멈춥니다.
2. 조각들을 Kaggle 데이터셋으로 올립니다.
3. 노트북을 Kaggle로 가져와 그 데이터셋을 Input에 넣고, GPU T4를 켜서 실행합니다.
   - 최종 분류기: `notebooks/09_classifier_large2.ipynb`, RoBERTa-large 2 epoch, 약 4시간 30분
   - 발표 때 분류기: `notebooks/01_classifier.ipynb`, 약 50분
4. 결과 폴더를 내려받아 `outputs/classifier_large2/`에 둡니다.

최종 분류기의 차별 기준값은 0.80입니다. 검증 세트 '기존 공개'에서 정상 문장을 차별로 잘못 잡는 비율이 6.4% 이하가 되는 가장 낮은 값(0.05 간격)으로 정했습니다. `scripts/ensemble_search.py`의 규칙입니다.

학습 노트북이 저장하는 `thresholds.json`의 차별 값은 0.90입니다. 이 값을 0.80으로 바꿔야 데모가 최종 설정으로 동작합니다.

### 3. 정화 모델 학습

1. `notebooks/00_synth_open_model.ipynb`로 합성 민원을 만듭니다. 결과는 저장소의 `data/synth/`, `data/train/`에 이미 있습니다.
2. `notebooks/02_cleaner_sft.ipynb`로 QLoRA를 학습합니다. 학습 예시 4,000개, 1 epoch, 약 5시간입니다.
3. `notebooks/04_export_gguf.ipynb`로 GGUF로 바꿔 `models/cushion-3b-q4_k_m.gguf`에 둡니다.
4. `notebooks/03_eval_full.ipynb`로 평가합니다.

### 4. 평가

```
python scripts/eval_disc.py classifier_large2
python scripts/ensemble_search.py classifier classifier_large2
python scripts/eval_kosbi_strict.py classifier_large2:0.8
python scripts/split_ethicsai.py
python scripts/eval_ethicsai.py --half
```

- 결과는 `outputs/disc_eval/`에 생깁니다.
- 스크립트는 문장을 출력하지 않고 개수와 비율만 냅니다.
- AI Hub 데이터가 없으면 AI Hub 시험은 건너뜁니다.
- `eval_disc.py`와 `eval_ethicsai.py`는 `data/raw/`의 UnSmile, KoMultiText, HateScore, EthicsAI 원본이 필요합니다.

### 5. 데모

```
python -m cushion.demo
```

브라우저에서 http://127.0.0.1:8765 를 엽니다.

아래 파일이 있으면 데모가 모델을 쓰고, 없으면 규칙 기반으로 동작합니다.

- 정화 모델: `models/cushion-3b-q4_k_m.gguf`
- 분류기: `outputs/classifier_large2/`. 없으면 `outputs/classifier/`를 씁니다.
- llama.cpp 서버: `tools/llama.cpp/bin/llama-server.exe`
  - https://github.com/ggml-org/llama.cpp/releases/tag/b12493 에서 Windows CPU 버전(`llama-b12493-bin-win-cpu-x64.zip`)을 받아 `tools/llama.cpp/bin/`에 풉니다.
  - 데모를 켜면 llama.cpp 서버도 함께 켜집니다.

노트북 CPU(i5-1240P)에서 민원 1건에 10~20초 걸립니다.

### 6. 테스트

```
python -m unittest discover -s tests -t .
```

### 처음부터 다시 만들기 (공개 데이터 원본에서)

1. 공개 혐오 표현 데이터를 받고 합칩니다.

   ```
   python scripts/download_public_datasets.py
   python -m cushion.public
   ```

2. 차별 데이터 원본을 받아 `data/raw/<이름>/`에 둡니다.
   - KoMultiText: https://huggingface.co/datasets/Dasool/KoMultiText
   - KoSBi: https://github.com/naver-ai/korean-safety-benchmarks
   - HateScore: https://github.com/sgunderscore/hatescore-korean-hate-speech
   - EthicsAI-B17: https://huggingface.co/datasets/saltlux/EthicsAI-B17
   - SQuARe: https://github.com/naver-ai/korean-safety-benchmarks
   - KoBBQ: https://github.com/naver-ai/KoBBQ

3. 받은 원본으로 차별 데이터를 만듭니다.

   ```
   python -m cushion.public_extra
   python scripts/split_ethicsai.py
   python scripts/build_more.py
   ```

## 결과

### 정화 모델

합성 test 668건 기준입니다.

| 지표 | 원문 그대로 | 욕설 사전 필터 | 학습 전 3B (지시만) | 정화 모델 |
|---|---|---|---|---|
| 유해 표현 잔존율 (낮을수록 좋음) | 100% | 61.1% | 4.6% | 0.4% |
| 요구 보존율 | 63.7% | 60.9% | 53.4% | 63.8% |
| 정당한 항의 보존율 | 100% | 100% | 57.1% | 97.0% |
| 위험 유형 F1 | - | 26.1% | 42.6% | 82.7% |

- 학습 전 3B는 같은 Qwen2.5-3B-Instruct에 미세조정 없이 같은 지시만 준 결과입니다.
- 분류기 macro-F1: 공개 데이터만 0.68, 합성 데이터 추가 0.84
- 요구 보존율은 글자 일치 기준입니다. 표본 90건을 뜻 기준으로 다시 판정하면 88.4%입니다.
- 학습 때 보지 못한 공격 표현으로 바꾼 340건에서는 유해 표현이 7.5% 남았습니다. 분류기로 한 번 더 거르면 2.9%였습니다.

### 차별·혐오 추가 학습 (발표 때 분류기 → 최종 분류기)

모든 기준값은 시험 세트를 보기 전에 위의 규칙으로 정했습니다.

| 시험 | v2 (발표 때) | large2 (최종) |
|---|---|---|
| EthicsAI-B17 시험 절반 차별 AP | 0.936 | 0.976 |
| 위와 같음, 돌려 말하는 차별 AP | 0.736 | 0.859 |
| 위와 같음, 차별 찾은 비율 | 48% | 83% |
| 위와 같음, 정상 문장 오탐 | 2% | 3% |
| KoSBi 시험 차별 AP | 0.613 | 0.685 |
| KoMultiText 시험 차별 AP | 0.883 | 0.916 |
| HateScore 중립 문장 오탐 | 9.9% | 4.7% |
| 커뮤니티 댓글 360문장 맞은 개수 | 287 | 294 |
| 기존 공개 시험 차별 AP | 0.918 | 0.900 |

- EthicsAI-B17은 대화 단위로 반을 나눠, 학습에 쓰지 않은 절반으로만 평가했습니다.
- 커뮤니티 댓글은 직접 모아 표시한 평가 전용 세트입니다. 학습에는 쓰지 않았습니다.

### AI Hub 데이터를 더한 모델 (올리지 못함)

large2에 AI Hub 데이터 2.4만 문장(유해 1.6만, 정상 0.8만)을 더해 이어서 학습한 모델(`large2_ai`)도 만들었습니다.
차별을 직접 재는 시험에서는 large2보다 좋았습니다.

| 시험 | large2 (최종) | large2_ai |
|---|---|---|
| EthicsAI-B17 차별 AP | 0.976 | 0.985 |
| 위와 같음, 돌려 말하는 차별 AP | 0.859 | 0.905 |
| 위와 같음, 정상 문장 오탐 | 3% | 2% |
| KoSBi 편견·차별 문장만 본 AP | 0.586 | 0.622 |
| UnSmile 차별 찾은 비율 | 66% | 59% |
| 기존 공개 시험 차별 AP | 0.900 | 0.881 |
| 커뮤니티 댓글 360문장 맞은 개수 | 294 | 284 |

- 커뮤니티 댓글의 차이는 통계적으로 뚜렷하지 않습니다 (McNemar p = 0.064).
- AI Hub 데이터는 이용 약관상 다른 사람에게 줄 수 없습니다. 그래서 이 모델과 학습 데이터는 저장소에 올리지 못했습니다.
  - 학습 방법은 `python scripts/train_disc.py --recipe large2ai --base outputs/classifier_large2 --out outputs/classifier_large2_ai --lr 1e-5`입니다.
  - AI Hub에서 데이터를 직접 받아 `python -m cushion.public_extra --aihub-dir <받은 폴더>`로 `data/disc_aihub`를 만들면 재현할 수 있습니다.
- 저장소에 있는 데이터만으로 재현할 수 있도록 large2를 최종 모델로 제출했습니다.

## 데이터 출처

- 공개 혐오 표현 데이터
  - K-HATERS (CC BY 4.0)
  - K-MHaS
  - KOLD
  - Korean UnSmile (Smilegate AI)
  - KOTOX
  - BEEP!
  - APEACH
  - Curse-detection-data
  - korean-malicious-comments-dataset
  - 말투 데이터: SmileStyle
- 차별 데이터
  - KoMultiText (Apache 2.0)
  - KoSBi, SQuARe (NAVER, MIT)
  - KoBBQ (NAVER, MIT)
  - HateScore
  - EthicsAI-B17 (KETI·Saltlux, Apache 2.0)
- 비교 실험에만 사용: AI Hub 텍스트 윤리검증 데이터, 유해표현 검출 데이터 (한국지능정보사회진흥원)

각 데이터의 라이선스를 따르며, 연구·수업 목적으로만 사용했습니다.
