# PyTorch 4일차 정리

> 오늘의 흐름
> 1. **이진분류(유방암 데이터)를 PyTorch로 바꾸기**: 텐서 변환 → 모델 → BCELoss → 학습/평가 → accuracy
> 2. **회귀(캘리포니아, 당뇨), 산탄데르 실습**과 **배치 학습** 구조
> 3. **역전파의 원리**: 미분, 편미분, 체인룰을 손으로 계산하기
>
> 녹취 음성인식 오류가 많아서 용어와 숫자는 수업 맥락에 맞게 바로잡았습니다.

---

## 0. 지난 시간 복습: `detach()`와 `torch.no_grad()`

- 둘 다 **그래디언트(gradient) 추적을 끊는 것**이다.
  - `torch.no_grad()`: 블록 안의 연산을 **처음부터** 추적하지 않는다(앞에서 뺌).
  - `.detach()`: 이미 만들어진 텐서에서 **나중에** 그래디언트를 떼어낸다(뒤에서 뺌).
- 앞에서 빼든 뒤에서 빼든 큰 차이는 없다. 다만 코드에서 처음 보면 막히기 쉬우니 둘 다 알아둔다.
- 평가 단계에서 `no_grad()`로 감쌌다면 굳이 `detach()`를 또 할 필요는 없다(목적이 같다).

```python
with torch.no_grad():          # 앞에서 빼기
    y_pred = model(x_test)

y_pred = model(x_test).detach() # 뒤에서 빼기
```

---

## 1. 작업 환경 정리 (WSL 리눅스)

- `torch` 폴더를 따로 만들고, 기존 데이터셋 파일을 복사해 넣는다(Shift+클릭으로 여러 파일 선택 후 드래그).
- 지금 작업하는 곳은 **리눅스(WSL)** 다. 처음에 경로만 잡아주면 윈도우와 똑같이 쓴다.
- 리눅스 쪽 파일은 VS Code로 받아도 되고, **윈도우 파일 탐색기**에서 리눅스 경로로 바로 접근해서 꺼내와도 된다.
- 가상환경(인터프리터)은 VS Code 오른쪽 아래에서 선택한다.

---

## 2. 이진분류: 유방암 데이터 → PyTorch

### 2-1. 데이터 준비 (#1 데이터)

`train_test_split`과 스케일링은 지금까지 하던 것과 똑같다. **차이는 split과 스케일링을 끝낸 뒤 4개 데이터를 모두 torch 텐서로 바꾸는 것뿐이다.**

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

x, y = load_breast_cancer(return_X_y=True)   # x: (569, 30), y: 0/1

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, shuffle=True, random_state=42,
    stratify=y,               # 이진분류이므로 클래스 비율 유지
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# ★ numpy → torch 텐서 + GPU로 보내기
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test  = torch.tensor(x_test,  dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)  # (N,) → (N,1)
y_test  = torch.tensor(y_test,  dtype=torch.float32).unsqueeze(1).to(DEVICE)
```

| 확인할 것 | 코드 | 메모 |
|---|---|---|
| 데이터 타입 | `x_train.dtype` | `torch.float32` |
| 모양 | `x_train.shape` 또는 `x_train.size()` | `shape`는 속성, `size()`는 메서드(괄호 필요) |
| 타입 | `type(x_train)` | `torch.Tensor` |

- `torch.tensor(..., dtype=torch.float32)`가 요즘 방식이다. 예전 방식은 `torch.FloatTensor(...)`이다.
- `.to(DEVICE)`는 데이터마다 붙여준다. 위에서 한 번에 정리하는 방법도 있지만 **당분간은 데이터마다 붙여서 쓴다.**
- **shape는 항상 찍어서 확인하는 습관**을 들인다. `BCELoss`는 예측값과 정답의 shape가 같아야 해서 `y`를 `(N, 1)`로 맞춰준다.

### 2-2. 모델 구성 (#2 모델)

회귀 모델과 다른 점은 두 가지뿐이다. **마지막에 `Sigmoid`, 손실함수는 `BCELoss`.**

```python
model = nn.Sequential(
    nn.Linear(30, 64),   # 입력 피처 30개
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
    nn.Sigmoid(),        # 출력을 0~1 사이로
).to(DEVICE)             # ★ 모델도 GPU로
```

- TensorFlow의 `Sequential` + `model.add(Dense(..., activation=...))`과 같은 구조다. PyTorch에서는 **활성화 함수도 하나의 층처럼 따로 넣는다.**
- **모델에도 `.to(DEVICE)`가 필요하다.** 연산에는 X, y뿐 아니라 **가중치(weight)와 편향(bias)** 도 쓰이는데, 이것들은 모델 안에 있다. 그래서 모델 전체를 GPU로 보내야 한다.

### 2-3. 컴파일 (#3 손실함수, 옵티마이저)

```python
criterion = nn.BCELoss()        # 회귀: nn.MSELoss() → 이진분류: nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)  # SGD를 써도 된다
```

| 문제 | 마지막 활성화 | 손실함수 |
|---|---|---|
| 회귀 | 없음(linear) | `nn.MSELoss()` |
| 이진분류 | `nn.Sigmoid()` | `nn.BCELoss()` (Binary Cross Entropy) |

### 2-4. 학습 함수 (회귀 때 쓰던 것 그대로)

```python
def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()           # 1. 기울기 초기화
    hypothesis = model(x)           # 2. 순전파
    loss = criterion(hypothesis, y) # 3. 손실 계산
    loss.backward()                 # 4. 역전파(기울기 계산)
    optimizer.step()                # 5. 가중치 갱신
    return loss.item()

EPOCHS = 100
for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f'epoch: {epoch}, loss: {loss:.8f}')
```

- 이진분류로 바뀌어도 `zero_grad → forward → loss → backward → step` 흐름은 **완전히 같다.**
- 이제 출력되는 loss는 MSE가 아니라 **Binary Cross Entropy loss** 다.

> ⚠️ **수업 중 발생한 에러**
> 예전 코드를 복사해 오면서 `train()`에 **numpy 상태의 x, y**를 넣어서 에러가 났다.
> torch 텐서로 바꾼 건 split 뒤의 `x_train, x_test, y_train, y_test` 네 개뿐이다. 반드시 **변환된 텐서**를 넣어야 한다.

### 2-5. 평가 함수

```python
def evaluate(model, criterion, x, y):
    model.eval()                     # 평가 모드
    with torch.no_grad():
        y_pred = model(x)
        loss = criterion(y_pred, y)
    return loss.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print('최종 loss :', last_loss)
```

- 함수 정의는 코드 위쪽으로 올려두는 게 좋다.

### 2-6. Accuracy 계산 (오늘의 핵심 포인트)

```python
with torch.no_grad():
    y_pred = model(x_test)

print(y_pred[:5])   # tensor([[0.98], ...], device='cuda:0') → device 정보 등이 붙어 있음

# 1) 그래디언트 제거 → 2) CPU로 → 3) numpy로
y_pred = y_pred.detach().cpu().numpy()
# 4) 반올림: sigmoid 출력은 0~1 사이 '확률'이라 0/1로 바꿔야 함
y_pred = np.round(y_pred)

# ★ 정답 y_test도 torch(GPU) 상태 → numpy로 바꿔야 sklearn에 넣을 수 있음
y_true = y_test.detach().cpu().numpy()

acc = accuracy_score(y_true, y_pred)
print('accuracy :', acc)
```

정리:

1. 그냥 출력하면 **grad, device 정보**가 붙어 나온다. 값이 하나(스칼라)라면 `.item()`으로 꺼내면 되지만 여러 개면 `.detach().cpu().numpy()`를 쓴다.
2. 왜 0과 1이 아니라 0.98, 0.003 같은 값이 나올까? **Sigmoid는 0과 1을 출력하는 게 아니라 0~1 사이 값을 출력한다.** 그래서 `round` 처리가 필요하다.
3. `accuracy_score`에 **torch 텐서를 넣으면 에러**가 난다. `y_test`도 `.cpu().numpy()`로 바꿔야 한다. 손실 계산할 때는 torch여야 하고, sklearn 지표에 넣을 때는 numpy여야 한다.

| 상황 | 필요한 형태 |
|---|---|
| `criterion(y_pred, y)` 손실 계산 | torch 텐서(같은 device) |
| `accuracy_score`, `r2_score` 등 sklearn 지표 | numpy 배열(CPU, grad 없음) |

---

## 3. 추가 실습

### 3-1. 산탄데르(이진분류)
- 바꿀 것은 **데이터를 torch 텐서로 바꾸는 부분**뿐이다. 모델(#2)은 레이어 구성만 데이터에 맞춰 바꾸면 된다(입력 피처 수 확인).

### 3-2. 회귀: 캘리포니아, 당뇨(diabetes)
- 마지막 `Sigmoid` 없이 `MSELoss`를 쓰고 평가는 `r2_score`로 한다.
- 결과가 나왔다고 끝이 아니다. **항상 이전에 했던 가장 좋은 점수와 비교한다.**

### 3-3. 배치(batch) 학습 구조
- 지금까지는 한 epoch에 전체 데이터를 한 번에 넣었다.
- 배치 사이즈(예: 32)로 나누려면 **epoch for문 안에 배치 for문을 하나 더 넣으면 된다.**

```python
BATCH_SIZE = 32
for epoch in range(1, EPOCHS + 1):
    perm = torch.randperm(x_train.size(0))   # 매 epoch마다 섞기
    epoch_loss = 0
    for i in range(0, x_train.size(0), BATCH_SIZE):
        idx = perm[i:i + BATCH_SIZE]
        loss = train(model, criterion, optimizer, x_train[idx], y_train[idx])
        epoch_loss += loss
    print(epoch, epoch_loss)
```
> 나중에는 `DataLoader`로 이 과정을 자동화한다.

---

## 4. 왜 PyTorch가 나왔나? (TensorFlow와 비교)

- PyTorch는 **초기 TensorFlow(1.x)가 너무 어려워서** 나온 측면이 있다.
- TF 1.x에서는 레이어 한 줄마다 **행렬 연산과 가중치 행렬의 shape를 직접 계산해서 명시**해야 했다.

예) 입력 X가 (4, 3)이면 (샘플 4개, 피처 3개):

| 층 | 가중치 W shape | 출력 shape |
|---|---|---|
| 1층 | (3, 10) | (4, 10) |
| 2층 | (10, 8) | (4, 8) |
| 출력층 | (8, 1) | (4, 1) |

- 행렬곱이 되려면 **앞 행렬의 열 = 뒤 행렬의 행**이어야 한다. 바이어스도 직접 만들어야 했다.
- CNN(Conv)은 입력이 **4차원 텐서**라서 가중치도 4차원으로 준비해야 한다. 더 복잡하다.
- PyTorch는 `nn.Linear(in, out)` 한 줄로 끝난다. 지금까지 해보니 **"케라스를 조금 길게 쓰는 느낌"**이다.

> 💡 **프로젝트 아이디어(수업 중 언급)**: 에이전트로 TensorFlow 코드를 PyTorch 코드로 자동 변환해 주는 시스템. `.to(device)` 같은 문법 차이를 에이전트가 알아서 처리해 준다. 포트폴리오용으로 괜찮다는 평가.

---

## 5. 역전파의 원리: 미분, 편미분, 체인룰

> 목표: **가중치가 왜, 어떻게 갱신되는지** 손으로 계산해서 원리를 이해한다.
> 실제 계산은 기계가 하지만, 원리를 아는 사람과 AI가 시키는 대로만 하는 사람은 실무에서 차이가 난다.

### 5-1. 미분 = 기울기 = gradient

- 미분은 **그래프의 한 점에서 그은 접선의 기울기**를 구하는 것이다.
- 이 기울기를 **그래디언트(gradient)** 라고 한다.
- 손실(loss) 그래프에서 **기울기가 0인 지점**이 손실이 가장 작은 곳이다. 기울기를 따라 조금씩 내려가서 그 지점을 찾는 방법이 **경사하강법(Gradient Descent)** 이다. 모든 딥러닝에는 경사하강법이 들어간다.

**빠른 미분 공식(거듭제곱)**: 지수를 앞으로 내리고 지수에서 1을 뺀다.

$$ y = x^2 + 3x \;\Rightarrow\; y' = 2x + 3 $$

(상수항은 미분하면 0)

### 5-2. 가중치 갱신 공식

$$ w \leftarrow w - lr \times \frac{\partial L}{\partial w} $$

- $\frac{\partial L}{\partial w}$ : **loss를 weight로 미분한 값**(그 지점의 기울기)
- 읽는 법: ∂는 "라운드", "델", "디" 등으로 편하게 읽으면 된다.

**왜 앞에 빼기(−)가 있을까?**

| 현재 위치 | 기울기 | `w - lr × 기울기` | 결과 |
|---|---|---|---|
| 최저점 왼쪽 | 음수(−) | 빼기 × 음수 = 더하기 | w 증가 → 오른쪽으로 이동 |
| 최저점 오른쪽 | 양수(+) | 그대로 빼기 | w 감소 → 왼쪽으로 이동 |

→ 어느 쪽에 있든 **기울기가 0인 최적 지점 쪽으로** 움직인다. 학습률이 너무 크면 최저점을 넘어 양쪽을 왔다 갔다(진동)한다.

### 5-3. 편미분(Partial Derivative)

> **"미분하는 변수 하나만 변수로 보고, 나머지는 전부 상수(그냥 숫자)로 본다."**

- $L = (y - xw)^2$ 에는 변수가 y, x, w 세 개다.
- $\frac{\partial L}{\partial w}$ : **w만 변수**, y와 x는 숫자로 취급한다.
- 예: $y = x^2 + x + 1$ 을 x로 미분하면 상수 1은 사라진다. 다른 변수도 상수처럼 사라진다.

### 5-4. 체인룰(Chain Rule)

> **"미분의 미분은 미분 × 미분이다."** (겉미분 × 속미분)

**예제**: $y = (2x + 3)^2$

① 전개해서 미분하기
$$ y = 4x^2 + 12x + 9 \;\Rightarrow\; y' = 8x + 12 $$

② 체인룰: $h = 2x + 3$, $y = h^2$ 으로 나누기
$$ \frac{dy}{dx} = \frac{dy}{dh} \times \frac{dh}{dx} = 2h \times 2 = 2(2x+3) \times 2 = 8x + 12 $$

→ **결과가 같다.** 식이 복잡해져도(BCE, YOLO loss 등) 나눠서 미분하고 곱하면 된다.

**MSE loss에 적용** (바이어스는 생략):

$$ \hat{y} = xw, \quad L = (y - xw)^2 $$

$h = y - xw$ 로 두면 $L = h^2$:

$$ \frac{\partial L}{\partial w} = \frac{\partial L}{\partial h} \times \frac{\partial h}{\partial w} = 2h \times (-x) = 2(y - xw)(-x) $$

- 겉미분: $2(y - xw)$
- 속미분: $(y - xw)$를 w로 미분하면 y는 상수라서 0이 되고, $-xw$에서 $-x$만 남는다.

> 실제 MSE는 $\frac{1}{n}\sum$ 이 붙지만, 계산 편의를 위해 Σ와 1/n은 빼고 계산했다. 나중에 평균만 내면 된다.

---

## 6. 손계산 실습

### 문제 1. 단층, 입력 1개 (1 epoch)

조건: $x = 1,\; y = 1,\; w = 0.1,\; b = 0,\; lr = 0.1$

| 단계 | 계산 | 값 |
|---|---|---|
| 순전파 | $\hat{y} = xw = 1 \times 0.1$ | **0.1** |
| 기울기 | $2(y - \hat{y})(-x) = 2(1 - 0.1)(-1)$ | **−1.8** |
| 갱신 | $w = 0.1 - 0.1 \times (-1.8) = 0.1 + 0.18$ | **0.28** |

### 문제 2. 단층, 입력 2개 (가중치 2개)

조건: $x_1 = 1,\; x_2 = 2,\; y = 1,\; w_1 = w_2 = 0.1,\; lr = 0.1$

**순전파**
$$ \hat{y} = x_1 w_1 + x_2 w_2 = 0.1 + 0.2 = 0.3 $$

**손실과 편미분**
$$ L = (y - x_1 w_1 - x_2 w_2)^2 $$

- 가중치가 2개이므로 **그래디언트도 2개** 다. 각각 따로 편미분한다.

$$ \frac{\partial L}{\partial w_1} = 2(y - \hat{y}) \times (-x_1) = 2(0.7)(-1) = -1.4 $$
$$ \frac{\partial L}{\partial w_2} = 2(y - \hat{y}) \times (-x_2) = 2(0.7)(-2) = -2.8 $$

(속미분할 때 $w_1$로 미분하면 $x_2 w_2$ 항은 상수라서 사라지고 $-x_1$만 남는다.)

**갱신**
$$ w_1 = 0.1 - 0.1 \times (-1.4) = \mathbf{0.24} $$
$$ w_2 = 0.1 - 0.1 \times (-2.8) = \mathbf{0.38} $$

**2 epoch에서 loss가 0이 된 이유**
- 갱신된 가중치로 다시 순전파하면 $\hat{y} = 1 \times 0.24 + 2 \times 0.38 = 1.0$
- 정답 $y = 1$과 같으므로 $L = (1 - 1)^2 = 0$. 그래서 손계산에서 두 번째 epoch의 loss가 0이 나왔다.
- 주의: **1 epoch의 loss는 역전파 전, 순전파 직후에 계산한다.** 1 epoch의 loss는 $(1 - 0.3)^2 = 0.49$다.

**epoch이 반복될 때**
- x, y, lr은 그대로 두고 **w(가중치)와 ŷ(예측값)만 계속 갱신**되면서 정답 y로 다가간다.

### 다음 시간 예고: 은닉층이 있는 경우

```
x1 ─┬─(w1, w2)─▶ h1 ─┐
    │                ├─(w5, w6)─▶ ŷ
x2 ─┴─(w3, w4)─▶ h2 ─┘
```

- 입력 x1, x2 → 은닉 h1, h2 → 출력 ŷ, 가중치 W1~W6
- 앞쪽 가중치(W1~W4)의 기울기를 구하려면 **출력에서 거꾸로 체인룰을 따라** 올라가야 한다. 이게 역전파(backpropagation)의 실체다.

---

## 7. 오늘의 핵심 요약

1. **torch 변환은 split과 스케일링이 끝난 뒤**, 4개 데이터 모두 `torch.tensor(..., dtype=torch.float32).to(DEVICE)`로 바꾼다.
2. **모델도 `.to(DEVICE)`**: 가중치와 바이어스가 모델 안에 있기 때문이다.
3. 이진분류는 **마지막 층 `Sigmoid` + `BCELoss`**. 나머지 학습 흐름은 회귀와 같다.
4. sklearn 지표에 넣기 전에 **`.detach().cpu().numpy()`**. 정답 `y_test`도 똑같이 바꾼다. 스칼라는 `.item()`.
5. Sigmoid 출력은 확률(0~1)이라서 accuracy 계산 전에 **`round`** 한다.
6. 가중치 갱신: $w = w - lr \times \frac{\partial L}{\partial w}$. 빼기가 있어서 기울기 0 지점으로 이동한다.
7. **편미분**: 나 빼고 나머지는 전부 상수. **체인룰**: 미분의 미분은 미분 × 미분(겉미분 × 속미분).

---

## 8. 공지 및 일정 메모

- 남은 수업일 **16일**. 지각하지 않도록 조금 일찍(8시 50분쯤) 오는 습관을 들인다. 차가 막히는 상황도 미리 감안하고, 1분만 늦어도 지각 처리된다.
- 면접을 보러 가면 **면접 확인서**를 꼭 받아 온다.
- **다음 날**: 논문 발표(논문 1편당 5분 안팎, PPT는 제목과 핵심만 간단히). 지각자가 있으면 11시까지 진도를 나간 뒤 바로 발표한다.
- YOLO 발표자는 YOLO v1 loss의 미분까지 다뤄볼 것.
- 다음 시간에는 은닉층이 있는 역전파 손계산을 이어서 한다.
