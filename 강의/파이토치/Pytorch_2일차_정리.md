# PyTorch 2일차 정리

> 녹취 기반 정리 · 핵심: **Windows에 torch 설치 → 선형회귀로 train/evaluate 함수 완성 → GPU(CUDA)로 옮기기**
> 오후: 팀 프로젝트(POC) 1차 발표 → 기술 키워드만 따로 정리

---

## 0. 오늘의 한 줄 요약

| 구분 | 반드시 외울 것 |
|---|---|
| 학습(train) | `model.train()` → `optimizer.zero_grad()` → `forward` → `loss` → `loss.backward()` → `optimizer.step()` |
| 평가(evaluate) | `model.eval()` → `with torch.no_grad():` → `forward` → `loss.item()` |
| GPU | `DEVICE` 상수 하나 정하고 **데이터(X, y)와 모델 모두** `.to(DEVICE)` |

> 강사 강조: "좋은 암기 놔두고 왜 이해하려고 해?" → 위 3줄은 **문법처럼 통째로 암기**. 이해는 그 다음에 따라온다.

---

## 1. Windows 환경에 PyTorch 설치 (conda)

어제는 WSL(리눅스)에서 설치했고, 오늘은 **Windows 명령 프롬프트(cmd)** 에도 설치만 해 봄.
이후 실습은 계속 **WSL**에서 진행 (회사에서는 대부분 리눅스 환경이기 때문).

```bat
:: 1) 현재 가상환경 목록 확인
conda env list

:: 2) 새 가상환경 생성 (이름 예: torch215w, 파이썬 3.11)
conda create -n torch215w python=3.11

:: 3) 활성화
conda activate torch215w

:: 4) pytorch.org → Get Started 에서 OS=Windows, Package=pip, Language=Python,
::    Compute Platform=CUDA 버전 선택 후 나오는 명령어 복사해서 실행
pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX
```

**포인트**
- 설치 실패가 입문자가 포기하는 1순위 이유 → "Hello World까지 가는 게 제일 어렵다".
- 요즘 PyTorch pip 휠에는 **CUDA 런타임이 포함**되어 있어서, 예전처럼 CUDA Toolkit / cuDNN 버전을 일일이 맞출 필요가 거의 없어짐 (그래픽 드라이버만 최신이면 대부분 동작).
- 다운로드 용량이 커서 오래 걸림 → 설치 걸어 두고 다른 작업.

**Windows cmd vs 리눅스 터미널 차이**

| 동작 | Windows cmd | Linux / WSL |
|---|---|---|
| 화면 지우기 | `cls` | `clear` |
| 붙여넣기 | **마우스 우클릭** (Ctrl+V 대신) | Ctrl+Shift+V |
| 셸 종류 | 오늘은 PowerShell 아닌 **cmd** 사용 | bash |

설치 확인 (VS Code에서 해당 인터프리터 선택 후):

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())   # True 면 GPU 사용 가능
```

---

## 2. 텐서 형태 복습 — `unsqueeze`

- `nn.Linear` 같은 레이어는 입력을 **2차원 `(샘플 수, 특성 수)`** 로 받는다.
- 케라스에서는 1차원 벡터를 넣어도 됐지만, 토치는 shape를 직접 맞춰야 함.

```python
x = torch.tensor([1., 2., 3.])   # shape: (3,)
x.unsqueeze(1)                   # shape: (3, 1)  → 차원을 하나 '늘림'
x.unsqueeze(0)                   # shape: (1, 3)
```

- `unsqueeze(dim)` : 지정 위치에 크기 1짜리 차원을 추가 (reshape 없이 차원 늘리기)
- 반대는 `squeeze()` : 크기 1인 차원 제거

---

## 3. 모델 · 손실함수 · 옵티마이저 (케라스 ↔ 토치 대응)

| 단계 | Keras | PyTorch |
|---|---|---|
| #2 모델 구성 | `Dense(1)` | `nn.Linear(1, 1)` → **y = wx + b** |
| #3 컴파일 – loss | `loss='mse'` | `criterion = nn.MSELoss()` |
| #3 컴파일 – optimizer | `optimizer='adam'` | `optimizer = optim.SGD(...)` / `optim.Adam(...)` |
| #3 훈련 | `model.fit()` | **train 함수 직접 작성** |
| #4 평가 | `model.evaluate()` | **evaluate 함수 직접 작성** |
| #4 예측 | `model.predict()` | `model(x_new)` |

- `nn` = PyTorch의 neural network 모듈.
- `nn.Linear` 를 만드는 순간 **weight(작은 랜덤 실수)와 bias(보통 0 근처)** 가 자동 생성됨 → 직접 만들 필요 없음.
- **용어**: 토치 코드에서는 loss 함수를 관례적으로 **`criterion`(판단 기준)**, 예측값을 **`hypothesis`(= y_hat, y_predict)** 라고 부르는 경우가 많음. TensorFlow 1.x 시절부터 쓰던 용어가 이어진 것.

---

## 4. 경사하강법(Gradient Descent) 핵심 개념

### 4-1. 순전파 / 역전파
- **순전파(forward)**: `y_hat = w·x + b` 계산
- **역전파(backward)**: 가중치 갱신이 목적

$$
w \leftarrow w - \text{lr} \times \frac{\partial \text{Loss}}{\partial w}
$$

- **기울기(gradient) = Loss를 weight로 미분한 값**. 이 정의를 헷갈리지 말 것.
- NPU 추론에서는 **순전파만** 수행 → 가중치는 고정, 입력 x만 바뀜.

### 4-2. 왜 MSE Loss는 2차함수(포물선)인가?

$$
\text{MSE} = \frac{1}{n}\sum (y - \hat y)^2 = \frac{1}{n}\sum (y - wx)^2 \quad(\text{bias 생략})
$$

- 기준(변수)이 **x가 아니라 w** 이다. x, y는 데이터로 고정된 값.
- 따라서 Loss는 **w에 대한 2차함수** → 그래프: **X축 = weight, Y축 = loss**
- 최적점 = **기울기(∂Loss/∂w)가 0이 되는 지점** = 포물선의 꼭짓점 → 여기로 가는 것이 "훈련"

---

## 5. train 함수 — 1 epoch 동안 일어나는 일

```python
def train(model, criterion, optimizer, x, y):
    model.train()                       # 훈련 모드 (기본값이라 생략 가능)
    optimizer.zero_grad()               # ① 기울기 초기화
    hypothesis = model(x)               # ② 순전파: y = wx + b
    loss = criterion(hypothesis, y)     # ③ 손실 계산 (MSE)
    loss.backward()                     # ④ 기울기 '계산'까지만
    optimizer.step()                    # ⑤ 가중치 '갱신'
    return loss.item()                  # 텐서 → 파이썬 숫자

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print(f'epoch: {epoch}, loss: {loss}')   # = 케라스 verbose 출력
```

| 줄 | 역할 | 주의 |
|---|---|---|
| `loss.backward()` | **기울기 계산** (∂Loss/∂w) | 가중치를 바꾸지 않음! "가중치 갱신"이라고 착각하기 쉬움 |
| `optimizer.step()` | **가중치 갱신** (w = w − lr·grad) | 실제로 w가 바뀌는 곳 |
| `loss.item()` | `tensor(0.123, grad_fn=...)` → `0.123` | 사람이 읽을 수 있는 숫자로 변환 |

> 함수 한 번 실행 = **1 epoch의 순전파 + 역전파**

---

## 6. ⭐ 왜 `optimizer.zero_grad()` 가 필요한가?

**PyTorch는 기본적으로 gradient를 누적(accumulate)한다.**

```
grad = grad + new_grad      # PyTorch 기본 동작 (누적)
grad = new_grad             # TensorFlow 방식 (덮어쓰기)
```

- 초기화 안 하면 → 기울기가 계속 쌓임 → 점점 커짐 → **gradient exploding(기울기 폭주)**
- `zero_grad()` = 매 스텝 시작 전에 기울기를 0(또는 None)으로 비워서 깨끗한 상태로 시작

**그럼 왜 누적이 기본값으로 설계됐을까?**
- 데이터가 크면 **배치 단위로 쪼개서** 학습한다 (예: 100개 → 10배치).
- 초창기(Meta가 만들 당시)에는 컴퓨팅 파워가 약했기 때문에, 여러 배치의 gradient를 **모았다가 한 번에** 업데이트할 수 있도록 누적을 기본으로 둔 것.
- 지금은 대부분 배치마다 초기화 → 거의 모든 코드 맨 위에 `zero_grad()`가 들어가는 **"꼬리뼈 같은 레거시"** (강사 개인 의견).

**응용 (수강생 질문)**
- 매 스텝이 아니라 N 배치마다 초기화 → 사실상 **Gradient Accumulation** 기법. 큰 배치 효과를 작은 GPU 메모리로 낼 때 실제로 쓰임.
- 즉 `zero_grad` 위치/빈도도 일종의 **하이퍼파라미터 튜닝 요소**가 될 수 있음.

> 결론: **`zero_grad` → `backward` → `step` 3종 세트는 무조건 같이 쓴다.**

---

## 7. evaluate 함수 — 평가/예측

```python
def evaluate(model, criterion, x, y):
    model.eval()                         # 평가 모드
    with torch.no_grad():                # 기울기 계산 끔 (안전빵)
        y_predict = model(x)
        loss = criterion(y, y_predict)
    return loss.item()

final_loss = evaluate(model, criterion, x, y)
print('최종 loss :', final_loss)
```

**왜 optimizer가 없나?**
→ 평가는 **순전파만** 하면 된다. 가중치 갱신이 필요 없으니 optimizer도 필요 없음.

**`with torch.no_grad():`**
- `with` 블록 안에서는 gradient를 추적/계산하지 않음 → 메모리 절약 + 실수로 가중치가 바뀌는 것 방지.

**`model.train()` vs `model.eval()`**

| 레이어 | 훈련 모드 | 평가 모드 |
|---|---|---|
| **Dropout** | 노드를 랜덤으로 "이빨 빼듯" 끔 | **전부 다시 켜서** 사용 |
| **BatchNorm** | 현재 배치의 평균/분산으로 정규화 | 학습 중 저장된 통계값 사용 (배치 통계로 다시 정규화하면 원데이터 왜곡) |

- `model.train()`이 **기본값**이라 생략해도 학습은 됨.
- Dropout/BatchNorm이 없는 모델이면 `eval()`을 빼도 결과는 같지만, **습관적으로 넣는 것을 권장**. (강사: "여러분은 개발자다, 판단은 본인이")

---

## 8. 새로운 값 예측

```python
x_pred = torch.tensor([[4.]])            # 반드시 2차원! (1, 1)
# 또는 torch.tensor([4.]).unsqueeze(1)

result = model(x_pred)
print('4의 예측값 :', result.item())     # 약 3.99 ~ 4.01
```

- 그냥 `4`를 넣으면 안 되고, **torch 텐서 + 2차원 shape** 으로 넣어야 함.
- 출력 텐서 → `.item()` 으로 숫자 변환.
- 텐서 생성 시 `torch.FloatTensor(...)` 도 되지만 요즘은 `torch.tensor(..., dtype=torch.float32)` 형태를 더 많이 씀.

**하이퍼파라미터 튜닝 실습**: epoch, learning rate, SGD↔Adam 바꿔가며 예측값 **4.0** 만들기.

---

## 9. GPU(CUDA)로 옮기기

TensorFlow는 GPU 버전만 설치하면 자동으로 GPU를 쓰지만, **PyTorch는 직접 명시**해야 한다.

```python
import torch

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)

# 데이터 → GPU (numpy 단계에서는 필요 없음, torch 텐서로 바꿀 때)
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)

# 모델(= weight, bias) → GPU
model = nn.Linear(1, 1).to(DEVICE)

# 예측용 새 데이터도 → GPU
x_pred = torch.tensor([[4.]]).to(DEVICE)
```

**자주 나는 에러**

```
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!
```

- 원인: X, y는 GPU인데 **모델(w, b)은 CPU** → "GPU × CPU + CPU" 연산 시도
- 해결: 연산에 참여하는 **4가지(X, y, W, b) 모두** 같은 device로. W·b는 `model.to(DEVICE)` 한 번으로 해결.
- 예측/평가에 넣는 **새 데이터도** 빠뜨리지 말 것.

**`.to(DEVICE)` 방식 권장 이유**: PyTorch 2.x에 다른 방법(기본 device 설정 등)도 있지만, 1.x 코드와 섞여 있어도 어디서 GPU를 쓰는지 명시적으로 보이는 `.to(DEVICE)` 방식이 가장 안전.

**파이썬 네이밍 관례 — 왜 `DEVICE`, `USE_CUDA`는 대문자?**
- 강제 문법은 아님. 개발자 관례상 **대문자 = 상수(고정값)**.
- 파일 상단에 설정값을 대문자로 모아두면 가독성 ↑.

---

## 10. 전체 코드 (GPU 버전)

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 DEVICE :', DEVICE)

#1. 데이터
x = np.array([1, 2, 3])
y = np.array([1, 2, 3])
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)

#2. 모델
model = nn.Linear(1, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)   # 또는 optim.Adam

def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()
    return loss.item()

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print(f'epoch: {epoch}, loss: {loss}')

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()
    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)
    return loss2.item()

loss2 = evaluate(model, criterion, x, y)
print('최종 loss :', loss2)

x_pred = torch.tensor([[4.]]).to(DEVICE)
result = model(x_pred)
print('4의 예측값 :', result.item())
```

> 이것으로 케라스 `01_` 기본 예제를 토치로 완성.

---

## 11. 📝 오늘의 과제

- 위 **GPU 버전 전체 코드를 손코딩으로 2번** 작성 (주석·print문 생략 OK, 조금 틀려도 OK)
- 구성: import → 데이터 → 모델 / criterion / optimizer → train 함수 → epoch 루프 → evaluate → 예측
- **내일 아침까지 제출**
- 강사: "어제 쉽다고 했는데 오늘 다 새로워졌잖아. 손코딩하면 실력이 확 는다."

---

## 12. 팀 프로젝트(POC) 발표에서 나온 기술 키워드

공부할 거리 위주로만 정리.

### 🖼 이미지 분류 + 온디바이스 (영유아 영어학습 앱)
- **EfficientNet-Lite0**: 모바일용 경량 분류 모델 (SE 블록 제거, ReLU6 사용). 탐지(YOLO)가 아닌 **분류** 모델을 쓴 이유 = 아이가 화면 박스를 터치하기 어려움 + 경량화
- 파이프라인 4단계: ① 데이터 리사이즈(224×224×3)·흑백→3채널 복제·라벨 통합·증강 → ② **전이학습(Transfer Learning)**: head만 교체 → 상위 블록 → 점차 백본까지 unfreeze → ③ **ONNX export** (PyTorch vs ONNX Runtime 출력 오차 검증) → ④ **INT8 PTQ 양자화** (calibration set으로 범위 결정, FP32 대비 Top-1 정확도 하락 1~2%p 이내, 실패 시 QAT)
- **INT8** = 8비트 정수, 범위 −128 ~ 127 (256단계)
- CIFAR-100(32×32)은 224 입력과 맞지 않아 결국 사용 안 함 → **데이터 해상도와 모델 입력 규격 확인** 중요
- 지표: Accuracy, Precision, Recall, F1
- ⚠️ **YOLO(Ultralytics)는 AGPL 라이선스** → 상업적 이용 제약 주의
- 재현성 요구(seed, 패키지 버전, 데이터 분할 관리) → **MLflow / W&B** 같은 실험관리 도구 도입 권장

### 📖 어르신 자서전 생성 (LLM + RAG)
- STT → 구조화(누가/어디서/무엇을) → **벡터 DB 저장** → 다음 대화 때 불러오기(RAG) → 파트별 생성
- **OpenRouter**로 상용 LLM 사용 → 추후 로컬 LLM으로 교체 가능하게 설계(종속성 낮추기)
- 할루시네이션 방지: "어르신이 하지 않은 말은 기록하지 않기"
- 기억 상충 처리 질문 → 증거가 확실한 쪽 우선, 없으면 최근 발화 신뢰
- 실시간 대화(말 끊기, barge-in) UX가 큰 난제

### 🛒 쇼핑몰 운영 AI Agent (GCP)
- ERP 파일 누락 감지 = **규칙 기반(LLM 불필요)** → Slack 알림
- 1:1 문의 = 개인정보 마스킹 → 긴급도 분류 모델 → FAQ **임베딩 유사도 검색** → LLM 답변 초안
- FAQ 마크다운 변경분만 **청킹 단위로 증분 임베딩** (생성/수정/삭제) → Chroma 검토
- 한국어 특화·경량 임베딩 모델 비교 / 관리자 페이지(모델 성능 트래킹) 추가 권장

### 🏭 제조 공정(저항 점용접) 이상 진단 Agent
- 데이터가 없어 **물리 모델 기반 합성 데이터** 생성 → 논문 데이터와 경향성 비교로 신뢰성 확보
- 모델 단계: **LightGBM**(파생 피처) → **LSTM/RNN**(원시 시계열) → Transformer/TCN
- 데이터 분할: 무작위가 아닌 **시나리오 비율 기반 분할**
- 피드백: "합성 데이터를 규칙으로 만들었으면 룰베이스로 충분하지 않나?" / **최종 산출물(뭘 파는지)을 명확히** 보여줄 것

### 🎨 광고 브로셔 생성 (멀티모달 + 이미지 생성)
- **LiteLLM 프록시**로 여러 모델을 하나의 OpenAI 호환 API 뒤에 서빙, Vercel AI SDK, Supabase
- NPU 한 장에 멀티모달 LLM + 이미지 모델 동시 서빙 → 메모리/자원 분배 문제
- 피드백: 기존 ChatGPT/Claude + 스킬·프롬프트로 하는 것과의 **차별점**을 설명할 수 있어야 함

### ⚖️ 생성형 AI 저작권 (강사 설명)
- **사람이 만든 것만 저작물** → AI가 단독 생성한 결과물 자체는 저작권이 인정되기 어려움
- 사람이 손을 대서 수정·편집하면 그 부분부터 저작권 발생 가능
- 저작권은 **등록 시점이 아니라 창작 시점**에 발생
- AI 생성물 표시 의무(AI 기본법)는 현재 **AI 사업자 대상** → 앞으로 범위 확대 가능성
- 초상권 등 분쟁 가능 → **기업에 가이드라인을 요청해 받아둘 것**
- 포트폴리오 사용 권한도 기업과 반드시 확인

---

## 13. 기타 공지
- 발표 Q&A는 **팀장만 답변** (질문받은 팀원만 예외), 다음 발표부터는 **기술적 질문만**
- 다음 주 이력서 컨펌 → 팀원별 **본인 이름이 맨 앞인 포트폴리오 PPT 버전** 관리
  - 포함할 것: 논문 3개, 미니 프로젝트, 팀 프로젝트, 공모전(참가/본선/결선)
- 다음 주 중간 발표 때는 **이번보다 진척된 기술 내용**이 있어야 함
- 발표 연습 여부는 바로 티 난다 → 미리 리허설
