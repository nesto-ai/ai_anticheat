# AI Anti-Cheat

영문 에세이에서 AI 작성 가능성을 추정하는 최종 추론용 저장소입니다. 학습 데이터, EDA 결과, 실험 코드와 로컬 환경 파일은 포함하지 않습니다.

이 모델은 자동 징계 판정용이 아니라 검토 우선순위를 정하기 위한 보조 신호입니다. 새로운 출처나 AI 교정문에서는 성능이 달라질 수 있습니다.

모델의 통계적 메커니즘, 26개 feature 정의, 점수 해석, 검증 범위와 재사용 절차는 [MODEL_CARD.md](MODEL_CARD.md)에 정리했습니다.

## 구성

- `model/`: bundle 로딩, feature 전처리, Bayesian MLP 추론, CLI
- `model/runtime_artifacts/`: 배포용 `fixed26` 모델 bundle과 feature shortlist
- `stylometric_eda/`: 최종 모델이 실제로 사용하는 feature extractor만 유지한 레거시 모듈
- `MODEL_CARD.md`: 데이터 사이언티스트용 모델·feature·평가·재사용 설명
- `requirements.txt`: 런타임 의존성

학습 데이터와 실험 산출물은 모델 bundle에 포함된 추론 상태와 별개이며 이 저장소에서 제외했습니다.

## 설치

Python 3.10 이상을 권장합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab stopwords
```

## 사용

```bash
python -m model.cli \
  --bundle model/runtime_artifacts/model_fixed26_all_trainvalid90_10_seed42/model_fixed26_all_trainvalid90_10_seed42.bundle.pt \
  --text "Student essay text here"
```

파일 입력도 지원합니다.

```bash
python -m model.cli \
  --bundle model/runtime_artifacts/model_fixed26_all_trainvalid90_10_seed42/model_fixed26_all_trainvalid90_10_seed42.bundle.pt \
  --input-file essay.txt
```

출력은 `Human percent`와 `AI percent`입니다.

표시 이름은 percent지만 calibration된 실제 확률은 아닙니다. 운영 threshold를 정하기 전에 [모델 카드의 점수 해석](MODEL_CARD.md#6-점수와-threshold-해석)을 확인하세요.

## 모델 정보

- 입력 feature: 26개
- hidden layers: `64, 32`
- dropout: `0.1`
- 기본 Monte Carlo samples: `30`
- 기본 threshold: `0.5`
- validation ROC-AUC: `0.9842`
- validation F1: `0.8352`

위 수치는 저장된 모델의 내부 90:10 validation 결과이며 외부 데이터 성능을 보장하지 않습니다.
