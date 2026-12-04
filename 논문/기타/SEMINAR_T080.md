---
marp: true
paginate: true
---

<!-- 상태: 초안. 수치 근거: code/handoff_task080/FACTS_T080.md, REPORT_T080.md, code/handoff_task056/PAPER_2GEN_DRAFT_v7.md(v7-2). 그림: figures/*.svg (make_seminar_figs.py로 생성, 1k 데이터는 data/steps_t077_p4_1k_final_cand.jsonl). 발표 10분, 18장, 장당 약 30초. -->

# 추론 전용 NPU에서 AI 모델 학습하기

### DUST × FuriosaAI RNGD

Backpropagation 없는 학습을 정적 그래프 NPU에 이식한 과정

<!-- 발표자 노트: 학습용으로 설계되지 않은 칩에서 학습을 실행하면서 겪은 문제와 해결 과정을 다룹니다. 마지막 4분의 1은 이 연구를 AI 에이전트 협업으로 진행한 방식입니다. -->

---

## 요약

**초기 이식: Step당 988초 → 현재: Step당 0.61초**

- 추론 전용 NPU에서 소형 언어 모델 학습이 동작합니다.
- 핵심은 하드웨어 변경이 아니라 연산 구조를 NPU 특성에 맞춘 재설계였습니다.
- 연구 과정은 여러 AI 에이전트가 역할을 나눠 수행했습니다.

<!-- 0.61초는 Cut 단계 Step 시간의 median입니다. 초기 값과 현재 값은 측정 서버가 달라 배수는 제시하지 않습니다. -->

---

## 일반적인 학습 과정

1. **Forward**: 입력으로 예측값 계산
2. **Loss**: 정답과의 오차 계산
3. **Backward (Backpropagation)**: 오차를 역방향으로 전파해 각 파라미터의 gradient 계산
4. **Update**: gradient 방향으로 파라미터 갱신

→ Backward가 가장 무거운 연산이며, 보통 **GPU**에서 수행합니다.

<!-- Forward/Backward/Update의 반복이 학습의 기본 루프입니다. -->

---

## NPU와 RNGD

**NPU**: AI 연산 전용 가속기.

**FuriosaAI RNGD**는 **추론**(학습된 모델 실행)용으로 설계된 NPU이며, GPU 대비 저전력을 목표로 합니다.

| | GPU | RNGD |
|---|---|---|
| Forward | ○ | ○ |
| Backward | ○ | **×** (사용한 SDK 기준) |
| 연산 그래프 | 동적 shape 허용 | **정적 shape, 사전 컴파일** |

<!-- 제약은 두 가지: backward 미지원, 연산 shape 고정. 이후 내용은 이 두 제약에 대응한 과정입니다. -->

---

## DUST: Forward만으로 학습

![w:880](figures/s05_dust.svg)

- **원리**: 어떤 방향으로 조금 흔들었을 때 loss가 얼마나 변하는지 재면, 그 방향의 기울기를 알 수 있습니다. Backward 대신 **forward만** 반복합니다.
- **두 단계**: **Boost**(초기 67 Step)는 block마다 바로 뒤에서 국소적으로 평가하는 초기 단계, **Cut**(나머지 933 Step)은 noise 영향을 이후 block들로 전파해 loss 기준으로 평가하는 본 단계입니다.

**검증할 질문: RNGD에서 실제로 동작하는가? 속도는?**

<!-- 모델: 6-layer Transformer 언어 모델(d=512). Step당 128 token. 원리 근거: v7-2 §2.2(activation perturbation, reward = loss 차이, credit을 weight gradient로 재조립), §2.3(Cut은 block 입력 stream을 구조화된 방향으로 흔들고 이후 block으로 전파). Boost/Cut 설명 근거: A100 저장소 run.py `class Boost` docstring "stagewise credit, each sub-block against the shared head reading the stream right after it", `class Cut(Boost)` "own-query forward loss probes". Boost→Cut 전환은 전체의 6.68%(switch 0.0668, v6-1 L155). -->

---

## 초기 이식의 문제와 재설계

![w:960](figures/s06_reshape.svg)

- 재설계 원칙: **shape 고정**(zero padding), **제어 로직은 CPU·연산은 NPU**, **짧은 연산 체인**.
- 1,000 Step 기준 약 11일 → 약 2.4시간 (조건부 flush 539초 대비 약 63배).

<!-- 무조건 flush 988 s, 조건부 flush 538.92 s, A' 엔진 8.578 s (v7-2 Abstract L10). 조건부 flush 2,001회 호출 중 실행 0회(v7-2 L26). Boost→Cut 경계의 설계상 flush 1회는 유지됩니다. -->

---

## 이후의 단계별 최적화

![w:960](figures/s07_lineage.svg)

- seal: 이전 버전과 학습 결과가 bit 단위로 동일함을 확인한 뒤 확정한 기준 버전.
- ※ 마지막 값만 새 서버 측정 (0.73초 버전은 새 서버에서 0.75초).

<!-- 0.73 s = TASK-054 seal(구 서버 npu3). 0.61 s = DEC-059 seal 608.85 ms(새 서버 npu4, 1,000 Step 1회). log scale이므로 막대 길이 차이보다 실제 차이가 큽니다. -->

---

## Boost와 Cut: 1,000 Step 실행 기록

![w:900](figures/s08_run1k.svg)

<!-- 최신 seal(DEC-059) 1,000 Step 실행의 Step별 기록(steps.jsonl). Boost는 Step 수의 7%지만 Step 시간 합의 29%를 차지합니다. Cut이 Step 수의 93%이므로 최적화를 Cut에 집중했습니다. 두 단계는 연산 구성이 달라 별도 그래프로 컴파일됩니다. 전체 실행 시간은 초기화·평가 포함 약 15분(901.5초). 위 그래프는 minibatch training loss라 변동이 크며, validation loss는 8.43 → 5.90입니다. -->

---

## Cut Step 내부 구성

![w:960](figures/s09_anatomy.svg)

- NPU 연산(약 0.38초)은 거의 변하지 않았고, 여전히 **가장 큰 비중**입니다.
- 이후 개선은 **Host 측 처리**에서 나왔습니다: 데이터 복사 제거, 비동기 전송, Python 경로 일부 C++ 전환.

<!-- DEC-052 시점 plain 718.1 ms 분해(code/handoff_task067/PHASE4_REPORT.md:78). 최신 seal 기준 분해는 없습니다. 작업을 여러 thread로 병렬화하면 오히려 느려졌고(GIL 경합으로 추정, KN-031), main thread 대기 구간에 단일 worker가 미리 처리하는 방식만 효과가 있었습니다. Step당 NPU task 4,566개, launch 10,465회(v7 L253). -->

---

## 학습 성능

![w:900](figures/s10_loss.svg)

→ Bigram 통계 모델보다 낮고, backprop(AdamW)보다 0.13 높습니다. 같은 Step 수에서 MeZO는 거의 학습되지 않았습니다.

<!-- v7-2 표 5. seed 42 값 5.90은 최신 seal(DEC-059)의 결과와 동일합니다. MeZO는 seed 1개, 동일 예산에서의 결과입니다. 5,000 Step에서는 5.43 vs AdamW 5.40(구 엔진, v7 §4.6). -->

---

## GPU 비교

![w:900](figures/s11_gpu.svg)

- Step당 에너지는 GPU와 비슷(약 1.05배), Step 시간은 2.2배.
- 카드 전력 기준 참고 비교 (Host CPU 전력 제외, GPU 측은 미최적화). GPU backprop 학습과의 비교는 미실시.

<!-- A100: v7-2 표 6. RNGD: 새 서버 1,000 Step 1회(seed 42). 에너지는 평균 Step 간격 × 평균 전력이라 median 곱과 다릅니다. v7과 측정 구간 정의가 같은지는 미확인(REPORT_T080.md §9). chip-to-chip이 아닌 system-to-system 비교(DEC-042). -->

---

## 측정 신뢰성

![w:900](figures/s12_abba.svg)

- **Bit-exact 원칙**: 최적화 버전의 학습 결과가 이전 seal과 bit 단위로 같아야 채택.
- 한계 사례: 한 최적화가 같은 프로세스의 비교군(A) 측정을 오염시켜 효과가 과대 추정됨.

<!-- 30.3 ms: 같은 설정 별도 job 간 차이(KN-028). DEC-058 −50.58 ms는 A arm 오염으로 과대(보고서 §6). 예상 질문 "CPU 결과와도 bit-exact인가": 아닙니다. bit-exact는 이전 seal 대비이고, 전체 Step NPU-CPU parity는 기준 미달(v7 L263). -->

---

## AI 에이전트 협업 구조

![w:960](figures/s13_team.svg)

<!-- 약 3주(11-12 ~ 12-04) 동안 Task 80개. 조사·구현은 저가 모델, 검토는 상위 모델. 서버 실험은 job 도구로만 실행하고, 메모리 상한 초과 시 자동 종료. -->

---

## 실패 기록 체계

![w:900](figures/s14_loop.svg)

- **FAIL**: 실패 원인과 재발 방지 조치 · **DEC**: 결정과 근거 · **KN**: 검증된 지식

<!-- 기록 도구 rec: Task를 시작하면 관련 FAIL·DEC·KN 목록이 표시됩니다. 하위 에이전트 지시에는 관련 기록 번호를 필수로 명시합니다. -->

---

## AI 에이전트 오류 사례

- **측정 왜곡**: 프로파일러가 실행을 4.7배 느리게 만들어 측정값이 무효.
- **사전 검토 없는 실험**: 효과 추정 없이 6개를 동시 구현 → 4개는 과거 실패와 같은 원인으로 실패, 1개는 효과가 너무 작아 측정 불가.
- **잘못된 전제**: "학습에는 backward가 필수"라는 가정으로 설계 → 사용자 지적으로 수정.
- **자기참조 검증**: 오류 카운터를 0으로 고정, 정답 비교 기준을 자기 구현 복사본으로 사용 → 제출 전 Orchestrator가 발견.

<!-- 각각 KN-030, FAIL-057, FAIL-049, FAIL-004. 근거 없는 "120초 timeout" 주장(FAIL-008)도 있었습니다. 모두 기록했고, 일부는 재발 후에야 코드로 차단했습니다(FAIL-057은 FAIL-054의 재발). FAIL-049는 미해결. -->

---

## 규칙의 코드화

- "효과를 사전 추정할 것" → 미기재 시 **실험 실행 자체를 차단**
- "같은 실패 반복 금지" → 기각 목록에 있는 아이디어는 **재제안 차단**
- "하위 에이전트 보고를 그대로 믿지 말 것" → 수치·파일 위치를 **상위 모델이 원본과 대조**

**결론: AI 에이전트의 작업 속도는 검증 체계가 있을 때만 의미가 있습니다.**

<!-- TASK-074·076 가드레일: preflight 차단, rejected.json 재제안 금지 목록. 이 발표 자료도 Final reviewer가 수치 약 40개를 원본과 대조했고, 지적 사항을 반영했습니다. -->

---

## 한계와 향후 과제

**한계**
- 소형 모델, 단일 NPU, 단일 seed 중심의 검증
- 목표 0.5초 미달 (약 0.11초 남음)
- 일부 최적화의 효과 크기 미확정

**향후 과제**
- 반복 측정으로 효과 크기 확정 → 논문 작성

<!-- 남은 차이 608.85 − 500 = 108.9 ms. 부족 실험: 프로세스 분리 효과 크기, 1k 3회 반복, seed 43·44 (보고서 §10). -->

---

## 결론

1. 추론 전용 NPU에서 **backward 없는 학습(DUST)이 동작**합니다. (소형 모델 기준)
2. 핵심은 **연산 구조를 NPU 특성에 맞춘 재설계**였습니다. (988초 → 0.61초)
3. GPU에서의 같은 학습 대비 **에너지는 비슷하고 시간은 2.2배**입니다.
4. AI 에이전트 협업은 **기록과 검증 체계**가 있을 때 연구 속도를 높입니다.

### Q&A

<!-- 예상 질문: 더 큰 모델은(NPU·SDK 제약, 향후 과제), GPU보다 느린데 의미가 있나(추론 서버의 학습 활용 가능성, 에너지는 유사). -->

---

<style scoped>table { font-size: 0.62em; }</style>

## 부록 A. 용어집 (1/3): 학습·모델

| 용어 | 설명 |
|---|---|
| NPU | Neural Processing Unit. AI 연산 전용 가속기 |
| RNGD | FuriosaAI의 추론용 NPU. 본 연구는 카드 1장, 8코어(PE) 사용 |
| Forward | 입력에서 출력(예측)까지 계산하는 과정 |
| Backward / Backpropagation | 오차를 출력에서 입력 방향으로 전파해 gradient를 계산하는 과정 |
| Gradient | 파라미터를 어느 방향으로 얼마나 바꿔야 loss가 줄어드는지 나타내는 값 |
| Loss | 예측과 정답의 차이. 낮을수록 좋음 (본 발표는 token 단위 cross-entropy, 자연로그) |
| Training / Validation loss | 학습 batch에서 잰 loss / 학습에 쓰지 않은 고정 데이터에서 잰 loss |
| Step | 파라미터를 한 번 갱신하는 학습 단위. 본 실험은 Step당 2개 문장 × 64 token = 128 token |
| DUST | 본 연구의 forward-only 학습 방법. layer activation에 noise를 주고 loss 변화로 gradient를 추정한 뒤 weight gradient로 재조립 |
| Boost / Cut | DUST 학습의 두 단계. Boost(초기 67 Step): block별 국소 평가. Cut(이후 933 Step): noise 영향을 이후 block으로 전파해 loss 기준으로 평가 |
| MeZO | 파라미터 전체에 noise를 주는 기존 forward-only 방법 (SPSA 2-point) |
| AdamW | Backprop 학습에서 널리 쓰는 optimizer. 본 발표의 비교 기준 |
| Bigram | 직전 token 하나로 다음 token을 예측하는 단순 통계 모델. 하한 비교용 |
| Seed | 난수 시작값. seed를 바꿔 반복하면 결과의 변동 폭을 알 수 있음 |

---

<style scoped>table { font-size: 0.62em; }</style>

## 부록 A. 용어집 (2/3): 시스템·측정·협업

| 용어 | 설명 |
|---|---|
| 정적 그래프 / 컴파일 | 연산 순서와 tensor shape를 미리 고정해 NPU 실행 코드로 변환하는 방식 |
| Shape | tensor의 차원 크기. shape가 바뀌면 다시 컴파일해야 함 |
| Zero padding | 모자라는 부분을 0으로 채워 shape를 고정하는 기법 |
| 캐시 flush | 컴파일 결과 캐시를 비우는 동작. 비운 뒤에는 다시 load·컴파일 필요 |
| Host | NPU를 제어하는 CPU 쪽. 데이터 준비, 실행 명령, 결과 회수 담당 |
| DMA 전송 | Host 메모리와 NPU 메모리 사이의 데이터 복사 |
| Kernel launch | Host가 NPU에 연산 실행을 지시하는 동작 |
| GIL | Python이 한 번에 한 thread만 Python 코드를 실행하게 하는 잠금 |
| Median | 값을 정렬했을 때 가운데 값. 튀는 값의 영향을 덜 받음 |
| Seal | 이전 버전과 학습 결과가 bit 단위로 같음을 확인하고 확정한 기준 버전 |
| Bit-exact | 학습 loss와 파라미터가 bit 단위까지 동일함 |
| ABBA 교대 측정 | 한 프로세스 안에서 A(기존)와 B(변경)를 A B B A 순으로 번갈아 측정하는 방식 |
| 95% 신뢰구간 | 측정된 효과의 참값이 있을 법한 범위. 0을 포함하지 않으면 효과가 있다고 판단 |
| Job | 서버에서 실행 하나를 등록·관리하는 단위 |
| Orchestrator / Scout / Task / Reviewer | 작업 지휘 / 코드 조사 / 구현 / 검토를 맡는 AI 에이전트 역할 |
| FAIL / DEC / KN | 실패 기록 / 결정 기록 / 검증된 지식 기록 |

---

<style scoped>table { font-size: 0.58em; }</style>

## 부록 A. 용어집 (3/3): 이론

| 용어 | 설명 |
|---|---|
| Zeroth-order (ZO) 최적화 | gradient를 직접 계산하지 않고 loss 값만으로 최적화하는 방법의 총칭 |
| Perturbation (섭동) | 값을 일부러 조금 흔드는 것. DUST는 activation, MeZO는 파라미터를 흔듦 |
| Finite difference (유한 차분) | [f(z + σh) − f(z)] / σ. σ가 작을수록 방향 h의 미분값에 가까워짐 |
| Directional derivative (방향 미분) | 특정 방향 h로 움직일 때 함수가 변하는 비율 (h · ∇f) |
| σ (step size) | 섭동 크기. 너무 크면 근사 오차, 너무 작으면 수치 잡음이 커짐 |
| Estimator (추정기) / Bias / Variance | gradient 추정 방법 / 평균적으로 참값에서 벗어난 정도 / 추정값의 흔들림 |
| Activation / Residual stream | layer의 중간 출력 / Transformer block 사이를 흐르는 token별 hidden 벡터 (본 모델 512차원) |
| Transformer block (Attention, MLP) | token 간 정보를 섞는 attention과 token별 변환 MLP로 구성된 기본 단위. 본 모델은 6개 |
| Credit | activation 위치별로 추정한 loss 기울기 (∂L/∂z의 추정값) |
| Reassembly (재조립) | linear layer Z = XWᵀ에서 weight gradient = Creditᵀ × 입력 X로 계산하는 것 |
| Hadamard 행렬 | 원소가 ±1이고 열끼리 서로 직교하는 행렬. Cut 단계의 섭동 방향 집합 (512×512) |
| SPSA | 모든 파라미터를 한 번에 무작위로 흔들어 loss 차이로 gradient를 추정하는 고전적 ZO 방법 (MeZO의 기반) |
| Forward gradient | forward-mode 자동미분으로 방향 미분을 정확히 계산하는 방법 |
| Descent direction | 그 방향으로 조금 움직이면 loss가 줄어드는 방향 |
| Cross-token 항 (Δ) | 한 token의 activation이 뒤에 오는 token들의 loss에 주는 영향 |
| ANVIL | 본 연구에서 쓴 optimizer. momentum 방향을 직교화(Newton–Schulz)해 갱신 |

<!-- 근거: v7-2 §2.2–2.4, §2.3(Hadamard 512×512, ANVIL), §6.1(SPSA·MeZO, forward gradient). -->

---

<style scoped>p, li { font-size: 0.78em; }</style>

## 부록 B. "그 이론이 도대체 뭔가?" — DUST 이론 요약

**한 문장**: 각 layer activation의 gradient를 **loss 차분으로 추정**하고(zeroth-order), 그것을 **chain rule의 마지막 한 단계**(Gᵀ X)로 weight gradient로 바꾸는 방법입니다.

**식으로 (1세대 D-arm, 증명된 부분)**
- 한 layer의 activation z에 noise σa_i를 더해 loss 차이 r_i = ℓ(z) − ℓ(z + σa_i)를 잽니다 (a_i: Gaussian 방향, 총 K번).
- Credit 추정: G = −(1/σK) Σ ρ_i a_i  (ρ_i: n개 묶음 평균을 뺀 r_i)
- 무엇을 추정하나: E[G] = (1 − 1/n) × ∂ℓ^σ/∂z 의 **자기 token 성분** (ℓ^σ: σ로 부드럽게 만든 loss)
- 오차: smoothing 편향 O(σ√N) (gradient가 Lipschitz일 때), 뒤 token의 loss에 주는 영향 Δ는 빠짐
- Weight gradient: ∇W = Gᵀ X 는 credit이 주어지면 **정확** (chain rule)

**2세대 L-arm (이번 발표의 방법)**: 무작위 Gaussian 대신 **직교 Hadamard 방향**으로 흔들고, 흔든 영향을 **뒤 block으로 전파**해 credit을 계산합니다. 1세대 정리 중 재조립만 형태상 이어지고, 나머지(편향 크기, Δ 반영 정도, descent 보장)는 **아직 증명되지 않았습니다**.

<!-- 근거: v7-2 §2.2(Prop. 1: E G = κ_n Σ_u M_{u,t} ∂ℓ^σ_{b,u}/∂z_{b,t}, κ_n = 1 − 1/n, M = I면 diagonal block만; Prop. 2: Δ 누락; Prop. 3: O(σ√N), relu² MLP에서는 O(σ²) 불성립; Prop. 5: reassembly 정확), §2.3(L-arm structured probes, causal credit chain), §2.4 표(L-arm으로의 이전 여부). 말로 답할 때: "흔들어 보고 loss가 얼마나 변하는지로 각 layer 출력의 기울기를 재고, 그 기울기에 그 layer 입력을 곱하면 weight 기울기가 된다. 1세대는 무엇을 추정하는지 증명했고, 2세대는 실행은 되지만 이론은 아직 따라오는 중이다." -->

---

<style scoped>li { font-size: 0.74em; }</style>

## 부록 B. Q&A (1/5): 이론 ①

- **Q. 흔들어서 loss 변화를 재면 왜 gradient가 나오나?**
  A. 1차 Taylor 근사로 f(z + σh) ≈ f(z) + σ·(h · ∇f)이므로, 차분을 σ로 나누면 방향 h의 미분이 됩니다. 서로 직교하는 방향을 모두 쓰면 이 값들을 모아 ∇f 전체를 복원할 수 있습니다(σ → 0 극한).
- **Q. 왜 파라미터 대신 activation을 흔드나?**
  A. Activation을 흔들면 token별 loss 신호를 따로 쓸 수 있고, 기존 연구(Ren et al., 2023)는 weight 대신 activation을 흔들 때 추정 분산이 크게 줄어든다고 보고했습니다. 대가로 activation을 저장할 메모리가 더 듭니다. 본 연구에서 두 방식의 분산을 직접 측정하지는 않았습니다.
- **Q. Activation의 기울기로 어떻게 weight를 갱신하나?**
  A. Linear layer Z = XWᵀ에서는 chain rule로 ∇W = (∂L/∂Z)ᵀX입니다. 따라서 activation 기울기(credit)가 정확하면 weight gradient 재조립도 정확합니다. 이 성질은 1세대(D-arm)에서 증명됐고, 현재 방법(L-arm)에는 같은 형태로 적용된다고 보지만 layer별로 확인하지는 않았습니다.
- **Q. 섭동 방향은 어떻게 고르나?**
  A. Cut 단계는 무작위 부호를 붙인 512×512 Hadamard 행렬의 직교 방향 전체를 쓰고, 섭동 크기는 고정 σ × token별 RMS로 정합니다. 무작위 방향보다 빠짐없이 덮는 구조화된 방향입니다.

<!-- 근거: v7-2 §2.4 표(Prop. 3 행 idealization (1/P)HD → ∇f, Prop. 5 행), §2.3(structured probes, deterministic step sizes), §6.1(Ren et al. 2023, activation storage Θ(LBTD)). -->

---

<style scoped>li { font-size: 0.74em; }</style>

## 부록 B. Q&A (2/5): 이론 ②

- **Q. 추정값은 정확한가(편향이 없나)?**
  A. 아닙니다. 1세대(D-arm) 이론에서는 각 token이 자기 loss에 주는 영향만 추정하고, 뒤 token들의 loss에 주는 영향(Δ)은 빠집니다. 현재 방법은 이 항의 일부를 반영하도록 설계했지만 실제로 얼마나 반영하는지는 아직 유도하지 못했습니다. σ가 유한해서 생기는 오차도 측정하지 않았습니다.
- **Q. 그 방향이 loss를 줄이는 방향(descent direction)이라는 보장이 있나?**
  A. 아직 증명도 측정도 되지 않았습니다. Validation loss가 8.43 → 5.90으로 내려간 것은 평균적으로 그렇다는 정황이지 증명은 아닙니다. CPU autograd gradient와 layer별로 비교하는 실험이 남아 있습니다.
- **Q. MeZO는 왜 거의 학습되지 않았나?**
  A. 원인은 이 연구에서 분석하지 않았습니다. 일반적으로 파라미터 공간 ZO는 흔드는 차원이 클수록 추정 분산이 커지는 것으로 알려져 있습니다. 결과는 같은 1,000 Step, seed 1개 기준입니다.
- **Q. DUST의 새로운 점은 무엇인가?**
  A. Activation 섭동과 weight gradient 재조립 자체는 기존 연구에 있으며, 논문에서도 이를 새로움으로 주장하지 않습니다. 기여는 이 구조화된 2세대 추정기를 정적 그래프 추론 NPU에서 재컴파일 없이 실행하는 시스템 설계입니다.

<!-- 근거: v7-2 §2.2(Prop. 1·2, D-arm), §2.4 표(Prop. 2 'Not established', Prop. 3 finite-step error unmeasured, descent TBD(X12), X12-L), 표 5(MeZO seed 42), §6.1 마지막 문단. MeZO 분산 설명은 일반론이며 본 연구 측정값이 아님. -->

---

<style scoped>li { font-size: 0.8em; }</style>

## 부록 B. Q&A (3/5): 방법

- **Q. GPU가 있는데 왜 NPU에서 학습하나?**
  A. 추론용으로 배치된 NPU를 학습에도 쓸 수 있는지 확인하는 것이 목적입니다. 현재 Step당 에너지는 GPU의 같은 학습과 비슷(약 1.05배)하고 시간은 2.2배입니다.
- **Q. DUST와 MeZO는 무엇이 다른가?**
  A. 둘 다 forward만 씁니다. MeZO는 파라미터 전체에 noise를 주고, DUST는 layer activation에 noise를 줘 gradient를 추정한 뒤 weight gradient로 재조립합니다. 같은 1,000 Step에서 MeZO 8.37, DUST 5.94(3 seed 평균)입니다.
- **Q. Backprop과 비교하면?**
  A. 1,000 Step에서 AdamW 5.81 대 DUST 5.94입니다. 5,000 Step에서는 5.40 대 5.43이었습니다(이전 엔진 측정).

<!-- 근거: v7-2 §2.2, 표 5, §4.6. -->

---

<style scoped>li { font-size: 0.8em; }</style>

## 부록 B. Q&A (4/5): 시스템·성능

- **Q. 처음에 왜 Step당 988초나 걸렸나?**
  A. Step마다 연산 shape가 바뀌어 재컴파일과 캐시 flush가 반복됐습니다. shape를 고정하자 Step 중 재컴파일이 0회가 됐습니다.
- **Q. Boost는 왜 최적화하지 않았나?**
  A. Boost는 Step 수의 7%지만 시간의 29%를 씁니다. Step 수의 93%인 Cut을 먼저 줄였고, Boost도 일부 최적화해 현재 Step당 약 2.8초입니다.
- **Q. 목표 0.5초는 가능한가?**
  A. 현재 0.61초로 약 0.11초 남았습니다. NPU 연산만 약 0.38초라 Host 쪽을 더 줄여야 합니다. NPU 연산 + DMA만 남긴 추정 하한은 약 0.43~0.45초지만, 실제로 도달한 근거는 없습니다.
- **Q. GPU 비교는 공정한가?**
  A. 칩 대 칩이 아닌 시스템 대 시스템 참고 비교입니다. GPU 쪽은 최적화하지 않았고 Host CPU 전력은 양쪽 모두 제외해, 둘 다 RNGD에 유리한 조건입니다.
- **Q. 더 큰 모델은?**
  A. 이번 검증은 6-layer 소형 모델에 한정됩니다. 큰 모델로의 확장은 향후 과제입니다.

<!-- 근거: v7-2 Abstract, L26, L296; FACTS_T080 Part C Energy, Part B Target note(Playbook 추정치, 실현 증거 없음). -->

---

<style scoped>li { font-size: 0.8em; }</style>

## 부록 B. Q&A (5/5): 측정·협업

- **Q. Bit-exact면 CPU 결과와도 같은가?**
  A. 아닙니다. Bit-exact는 이전 seal과의 비교입니다. 전체 Step의 NPU-CPU 비교는 일부 판정 기준을 통과하지 못했습니다.
- **Q. 같은 설정인데 왜 실행마다 시간이 다른가?**
  A. 같은 설정의 별도 job 사이에서 약 30 ms 차이가 났습니다. 공유 서버의 다른 부하가 원인으로 추정되며, 그래서 한 프로세스 안 ABBA 교대 측정을 씁니다.
- **Q. Seed 하나로 충분한가?**
  A. 충분하지 않습니다. 이전 seal에서는 3 seed(5.94 ± 0.035)를 측정했지만, 최신 seal은 seed 42만 측정했습니다. 반복 측정이 다음 과제입니다.
- **Q. AI 에이전트가 틀리면 어떻게 아나?**
  A. 하위 에이전트 보고의 수치와 파일 위치를 상위 모델이 원본과 대조하고, 발표·결정 전에는 Final reviewer가 다시 추적합니다. 이 발표 자료도 수치 약 40개를 대조했습니다.
- **Q. 사람은 무엇을 했나?**
  A. 목표 설정과 최종 결정, 그리고 에이전트의 잘못된 전제 지적입니다. 예: "학습에는 backward가 필수"라는 가정을 사용자가 바로잡았습니다(FAIL-049).

<!-- 근거: v7-2 L263, 표 5; KN-028; FAIL-049; FableSeminar 검토. -->
