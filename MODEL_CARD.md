# Fixed26 AI Essay Detector — Model Card

이 문서는 코드를 읽지 않아도 데이터 사이언티스트가 현재 모델의 목적, 입력 신호, 추론 메커니즘, 평가 범위와 재사용 조건을 판단할 수 있도록 작성했습니다.

## 1. 모델이 해결하는 문제

이 모델은 영문 에세이 한 편을 입력받아 다음 두 점수를 반환하는 binary detector입니다.

- `AI score`: 학습 데이터의 AI 작성 패턴과 입력 글의 feature 조합이 얼마나 유사한지 나타내는 모델 점수
- `Human score`: `1 - AI score`

현재 CLI는 두 값을 백분율로 표시하지만, `AI percent`를 “이 글이 실제 AI일 확률”이나 “AI 사용의 증거 강도”로 해석하면 안 됩니다. 이 값은 Bayesian neural network의 Monte Carlo 예측 평균이며, 별도의 확률 보정(calibration)을 거치지 않았습니다.

권장 용도는 자동 판정이 아니라 검토 순서 결정, 추가 확인이 필요한 표본 선별, 집단 수준의 score distribution 모니터링입니다.

## 2. 모델의 핵심 가정

모델은 AI와 사람이 항상 특정 단어나 문법을 사용한다고 가정하지 않습니다. 대신 글 전체에서 관찰되는 다음 통계 패턴의 조합을 학습합니다.

1. 단어와 문장 흐름이 사람 글을 기준으로 얼마나 예측 가능한가
2. 문장 사이의 surprisal 변화가 얼마나 크고 불규칙한가
3. 담화 표지와 문장 시작 방식이 어떻게 분포하는가
4. 단어 길이, 문단, 구두점과 반복 구조가 어떤 형태인가
5. 문장별 정보량과 어휘 빈도 분포가 얼마나 균질한가
6. 가독성 지표가 어떤 조합을 이루는가

각 feature 하나의 방향으로 AI 여부를 결정하지 않습니다. 표준화된 26개 feature 사이의 비선형 상호작용을 MLP가 학습하므로, 개별 feature의 높고 낮음은 다른 feature와 함께 해석해야 합니다.

## 3. 학습 데이터와 평가 범위

현재 artifact 생성 기록의 집계 정보는 다음과 같습니다. 원문 데이터와 row-level split manifest는 이 추론 저장소에 포함하지 않습니다.

| 항목 | 값 |
|---|---:|
| 전체 학습 후보 pool | 229,606 rows |
| Human | 224,406 rows |
| AI | 5,200 rows |
| Train | 206,645 rows |
| Validation | 22,961 rows |
| Test | 없음 |
| Split | 90:10 internal train/validation |
| Seed | 42 |

AI 표본은 `codex`, `claude`, `human_like_ai`, `proofread_ai` source로 구성됐고, human 표본은 여러 에세이 source/domain을 합친 pool이었습니다. 클래스 비율이 크게 불균형하므로 accuracy보다 F1, PR-AUC, source별 false-positive rate가 더 중요한 평가 기준입니다.

### 현재 저장된 validation 결과

| 지표 | 값 | 해석 |
|---|---:|---|
| ROC-AUC | 0.9842 | 내부 validation에서 전체 ranking 분리도 |
| PR-AUC | 0.8862 | 희소한 AI class를 고려한 precision-recall 성능 |
| F1 | 0.8352 | threshold 0.5 기준 precision과 recall의 조화평균 |

이 값들은 동일한 데이터 수집 체계 안의 internal validation 결과입니다. 독립적인 source-held-out test가 아니므로 새로운 학교, 학년, 과제 유형, 생성 모델이나 교정 도구에 대한 일반화 성능을 의미하지 않습니다.

## 4. 입력에서 점수까지의 흐름

```mermaid
flowchart LR
    A["Raw English essay"] --> B["5개 feature family 추출"]
    B --> C["26개 fixed shortlist 정렬"]
    C --> D["저장된 train mean/scale로 표준화"]
    D --> E["Bayesian MLP 26 → 64 → 32 → 1"]
    E --> F["가중치 posterior에서 30회 sampling"]
    F --> G["Sigmoid score 평균"]
    G --> H["AI score / Human score"]
```

### 4.1 Feature 추출

텍스트는 다섯 family에서 feature를 생성합니다. `shortlist.csv`가 최종 26개 feature와 순서를 정의합니다.

| Family | 개수 | 측정 대상 |
|---|---:|---|
| Flow spikes | 8 | 사람 글 기반 language model에서의 surprisal 수준과 변화 |
| Discourse | 6 | 담화 표지, 기능어, 문장 시작 패턴 |
| Stylometric | 5 | 문단, 구두점, 단어 길이, n-gram 반복 |
| Linguistic depth | 4 | 문장·단어 난도를 요약한 readability |
| Information theory | 3 | 문장 정보량, 반복 구간, 어휘 빈도 분포 |

### 4.2 Flow language model

Flow feature는 bundle에 저장된 human-reference interpolated trigram language model을 사용합니다.

- vocabulary size: 27,973
- observed unigrams: 1,604,875
- additive smoothing `alpha`: 0.5
- interpolation: trigram 0.55, bigram 0.30, unigram 0.15

각 token의 조건부 확률 `p`를 구한 뒤 surprisal을 `-log2(p)`로 변환합니다. 평균 surprisal은 전반적인 예측 난도를, 표준편차와 인접 차이는 글 흐름의 변동성을, spike rate는 robust z-score 기준의 국소 급등 빈도를 나타냅니다. Perplexity는 `2^(mean surprisal)`로 계산합니다.

이 language model은 최종 bundle 안에 상태가 저장돼 있으므로 추론 시 원본 학습 데이터가 필요하지 않습니다.

### 4.3 표준화

26개 feature는 bundle에 저장된 training mean과 scale로 다음과 같이 변환합니다.

```text
z_j = (x_j - mean_j) / scale_j
```

재학습할 때 scaler는 반드시 train split에만 fit해야 합니다. validation/test를 포함해 mean과 scale을 계산하면 evaluation leakage가 발생합니다.

### 4.4 Bayesian MLP

모델 구조는 `26 → 64 → 32 → 1`이며 hidden layer에는 ReLU와 dropout 0.1을 사용합니다. 각 Bayesian linear layer는 하나의 고정 weight 대신 정규분포 posterior의 `mu`와 `rho`를 학습합니다.

```text
sigma = softplus(rho)
weight_sample = mu + sigma * epsilon,  epsilon ~ Normal(0, 1)
```

학습 목적함수는 binary cross-entropy와 prior 대비 posterior의 KL penalty를 결합한 variational objective입니다. prior sigma는 1.0입니다.

추론에서는 dropout을 끄고 weight posterior만 반복 sampling합니다. 기본 30회 forward pass의 sigmoid 값을 평균해 `AI score`를 만듭니다. 따라서 동일한 입력도 Monte Carlo sample 수와 random state에 따라 아주 작은 차이가 날 수 있습니다.

## 5. 최종 26개 Feature

### Flow spikes

| Feature | 의미 |
|---|---|
| `token_surprisal_mean` | token 단위 평균 surprisal |
| `token_surprisal_std` | token surprisal의 글 내부 변동성 |
| `token_surprisal_diff_abs_mean` | 인접 token surprisal 변화의 평균 크기 |
| `token_surprisal_diff_abs_max` | 인접 token surprisal 변화의 최대 크기 |
| `token_surprisal_spike_rate` | robust z-score가 1.5 이상인 surprisal 비율 |
| `token_perplexity` | token 평균 surprisal을 perplexity로 변환한 값 |
| `sentence_surprisal_mean` | 문장별 평균 surprisal의 전체 평균 |
| `sentence_perplexity` | 문장 단위 평균 surprisal의 perplexity |

### Discourse

| Feature | 의미 |
|---|---|
| `dm_additive_count` | `also`, `moreover`, `in addition` 등 additive marker 횟수 |
| `dm_additive_ratio` | 전체 discourse marker 중 additive marker 비율 |
| `dm_total_rate` | 문장 수 대비 전체 discourse marker 사용량 |
| `sent_start_pronoun_rate` | 대명사로 시작하는 문장 비율 |
| `sent_start_noun_or_other_rate` | heuristic상 명사·기타 범주로 시작하는 문장 비율 |
| `fw_is` | 전체 단어 중 기능어 `is`의 비율 |

### Stylometric

| Feature | 의미 |
|---|---|
| `paragraph_count` | 빈 줄 기준 문단 수 |
| `comma_rate` | 문장당 쉼표 수 |
| `avg_word_length` | 평균 단어 길이 |
| `word_length_std` | 글 내부 단어 길이 표준편차 |
| `trigram_repeat_rate` | 반복된 word trigram의 비율 |

### Linguistic depth

| Feature | 의미 |
|---|---|
| `avg_syllables_per_word` | heuristic 음절 수의 단어당 평균 |
| `flesch_kincaid_grade` | 단어·문장 길이 기반 미국 학년 수준 근사치 |
| `coleman_liau_index` | 문자 수와 문장 수 기반 가독성 지수 |
| `ari` | Automated Readability Index |

### Information theory

| Feature | 의미 |
|---|---|
| `sent_entropy_min` | 문장별 unigram entropy 중 최솟값 |
| `max_repeated_substr_ratio` | 가장 긴 반복 word sequence 길이 / 전체 단어 수 |
| `word_freq_shapiro_p` | 어휘 빈도 분포에 대한 Shapiro-Wilk 검정 p-value |

`word_freq_shapiro_p`처럼 표본 길이에 민감한 통계량이 포함돼 있으므로, 매우 짧은 글은 학습 분포와 별도로 검증해야 합니다.

## 6. 점수와 Threshold 해석

현재 bundle에는 threshold 0.5가 저장돼 있지만 런타임 API는 threshold를 적용한 label을 반환하지 않습니다. 호출자가 score를 받은 뒤 운영 목적에 맞게 기준을 정해야 합니다.

Threshold는 다음 비용을 함께 고려해 독립 validation set에서 다시 선택해야 합니다.

- human 글을 AI로 flag하는 false positive 비용
- AI 글을 놓치는 false negative 비용
- 사람이 검토할 수 있는 queue 크기
- source, 학년, 글 길이별 허용 가능한 편차

점수를 확률처럼 사용하려면 별도 calibration set에서 Platt scaling, isotonic regression 등의 방법을 비교하고 Brier score, calibration curve, ECE를 확인해야 합니다. 모델을 재학습하거나 데이터 source가 바뀌면 threshold와 calibration도 다시 추정해야 합니다.

## 7. 불확실성

현재 내부 함수는 Monte Carlo 예측의 평균과 분산을 모두 계산하지만, 공개된 `predict_text`는 평균만 반환하고 분산을 버립니다. 따라서 현재 `AI percent`만으로는 높은 score와 높은 epistemic uncertainty가 동시에 발생한 사례를 구분할 수 없습니다.

운영 재사용 시에는 다음 출력을 함께 노출하는 것을 권장합니다.

- `ai_score_mean`
- `ai_score_std` 또는 credible interval
- 사용한 `mc_samples`
- feature extraction 실패 또는 out-of-range flag
- text length와 source metadata

단, Bayesian weight sampling의 분산도 완전한 OOD detector는 아닙니다. 별도의 feature drift와 source-held-out 평가가 필요합니다.

## 8. 알려진 한계

1. 영문 에세이용 feature와 tokenizer를 사용하므로 다른 언어에는 적용할 수 없습니다.
2. internal random validation만 있고 독립 test set이 없습니다.
3. 학습 당시보다 새로운 생성 모델, prompt, 교정 도구에는 score 분포가 달라질 수 있습니다.
4. 사람과 AI source가 topic, 학년, 글 길이에서 다르면 모델이 작성 주체가 아닌 proxy를 학습할 수 있습니다.
5. proofread AI, human-like generation, 의도적인 paraphrase는 일반 생성문보다 어렵습니다.
6. 짧은 글은 entropy, 반복률, readability 통계가 불안정합니다.
7. 출력 score는 calibration되지 않았고 인과적 증거가 아닙니다.
8. feature extractor와 NLP resource 버전이 달라지면 같은 글의 feature가 바뀔 수 있습니다.

## 9. 재사용 시 권장 검증 절차

### 같은 모델을 새 데이터에 적용할 때

1. source, 학년, 과제 유형, 글 길이 분포를 기존 운영 대상과 비교합니다.
2. 사람이 확인한 표본으로 source별 ROC-AUC, PR-AUC, recall, false-positive rate를 계산합니다.
3. 글 길이 band와 source별 score distribution을 확인합니다.
4. training scaler 기준 feature z-score의 극단값 비율을 확인합니다.
5. 목적에 맞는 threshold와 calibration을 새로 정합니다.
6. false positive/negative 사례를 feature family 단위로 분석합니다.

### 재학습할 때

1. raw text의 중복과 파생문 leakage를 제거합니다.
2. 원문과 proofread/paraphrase 파생문은 같은 group으로 묶어 split합니다.
3. source 또는 생성 모델 단위의 held-out test를 별도로 둡니다.
4. flow LM은 train split의 human text로만 fit합니다.
5. scaler와 feature selection도 train split에서만 fit합니다.
6. class imbalance를 반영해 PR-AUC와 class별 오류를 우선 확인합니다.
7. seed 여러 개의 평균과 분산을 함께 보고합니다.
8. 최종 artifact에 feature schema, scaler, flow LM state, model state, split manifest hash와 dependency version을 저장합니다.

### 운영 모니터링

- source별 score 평균과 quantile
- feature별 PSI 또는 KS drift
- review 표본의 precision과 human false-positive rate
- 글 길이 band별 오류율
- Monte Carlo uncertainty 분포
- 새 source/OOD 비율

## 10. Artifact 구성과 코드 매핑

| 구성 요소 | 파일 | 역할 |
|---|---|---|
| Model bundle | `model/runtime_artifacts/.../*.bundle.pt` | model state, scaler, feature names, flow LM state |
| Public metadata | `model/runtime_artifacts/.../*.meta.json` | 구조, seed, 주요 validation metric |
| Feature schema | `model/runtime_artifacts/.../shortlist.csv` | 26개 feature와 순서 |
| Feature assembly | `model/preprocess.py` | family별 추출 결과를 schema 순서로 조합 |
| Scaling and inference | `model/predict.py` | bundle 로딩, 표준화, score 생성 |
| Bayesian network | `model/network.py` | posterior sampling layer와 MLP |
| Feature extractors | `stylometric_eda/*.py` | 실제 통계 feature 계산 |

## 11. 재현성 수준

현재 저장소는 **추론 재현**을 목표로 합니다. bundle, shortlist와 feature extractor가 있어 같은 환경에서 score를 다시 계산할 수 있습니다.

반면 **학습 재현**에는 충분하지 않습니다. 원본 데이터, row-level split manifest, feature-selection 실행 기록과 학습 pipeline이 제외돼 있기 때문입니다. 모델을 장기적으로 재학습할 계획이라면 이 자료를 접근 제한된 별도 저장소나 artifact registry에 보존해야 합니다.
