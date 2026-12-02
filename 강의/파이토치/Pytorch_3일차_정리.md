# PyTorch 3일차 정리

> 주제: 학습 루프 직접 구성(train / evaluate) · GPU 연산 · 스케일링 · `no_grad` / `detach` · 딥 레이어(MLP) · 다차원 입력·출력 · Train/Test 분리

---

## 0. 오늘의 흐름 한눈에 보기

| 순서 | 내용 | 핵심 키워드 |
|---|---|---|
| 1 | 손실함수·옵티마이저 준비 | `criterion = nn.MSELoss()`, `optim.Adam / SGD` |
| 2 | 훈련 함수 직접 만들기 | `zero_grad → forward → loss → backward → step` |
| 3 | 평가 함수 만들기 | `model.eval()`, `torch.no_grad()` |
| 4 | GPU 연산 | `DEVICE`, `.to(DEVICE)` |
| 5 | 스케일링 적용 | StandardScaler 직접 구현, 예측 데이터도 같은 기준으로 변환 |
| 6 | 딥 레이어 구성 | `nn.Sequential`, `nn.Linear` 여러 층 |
| 7 | 다차원 X / 다차원 Y | 입력 3개 → 출력 2개 |
| 8 | 예측값 꺼내기 | `.detach().cpu().numpy()` |
| 9 | Train / Test 분리 | `train(x_train, y_train)`, `evaluate(x_test, y_test)` |

> 💡 **Keras와의 관계**: Keras의 `model.compile()` + `model.fit()`이 해주던 일을 PyTorch에서는 **직접 풀어서 쓴다**. 그래서 코드는 길지만 튜닝을 더 세밀하게 할 수 있고, 요즘 현업에서는 TensorFlow보다 PyTorch를 더 많이 쓴다.

---

## 1. compile 단계: 손실함수(criterion)와 옵티마이저

```python
import torch
import torch.nn as nn
import torch.optim as optim

criterion = nn.MSELoss()                              # 손실함수 = MSE
optimizer = optim.Adam(model.parameters(), lr=0.01)  # 또는 optim.SGD(...)
```

- **criterion** = 그냥 **loss(손실함수)**. "판단 기준"이라는 뜻으로 PyTorch 쪽에서 관습적으로 쓰는 이름일 뿐이다.
- 회귀 문제이므로 현재는 **MSE(평균제곱오차)** 사용.
- **optimizer**: Adam, SGD 등 원하는 것 사용. 함께 **learning rate(lr)** 를 정해준다.
- `model.parameters()` → 모델의 **가중치(W)와 편향(b)** 을 옵티마이저에게 넘겨서, 역전파 때 옵티마이저가 알아서 갱신하도록 한다.

> 📌 기울기(gradient)와 가중치(weight)는 다른 것!
> 가중치 갱신 공식: `W = W - lr × (∂Loss / ∂W)`

---

## 2. 훈련 함수 `train()` — 순전파·역전파 1 사이클

PyTorch에는 `model.fit()`이 없으므로 **훈련 1회를 함수로 만들고 for문으로 반복**한다.

훈련에 필요한 4가지: **모델, 손실함수(criterion), 옵티마이저, 데이터(x, y)**

```python
def train(model, criterion, optimizer, x, y):
    model.train()                       # 훈련 모드 (Dropout/BatchNorm 동작)
    optimizer.zero_grad()               # ① 기울기 초기화

    hypothesis = model(x)               # ② 순전파: y = xW + b
    loss = criterion(hypothesis, y)     # ③ 손실 계산 (MSE)

    loss.backward()                     # ④ 역전파: 기울기 계산
    optimizer.step()                    # ⑤ 가중치 갱신

    return loss.item()                  # 숫자(스칼라)만 반환


epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print(f'epoch: {epoch}, loss: {loss}')
```

### 2-1. 각 단계 정리

| 단계 | 코드 | 의미 |
|---|---|---|
| ① | `optimizer.zero_grad()` | 이전 배치의 기울기를 0으로 초기화 |
| ② | `model(x)` | 순전파 → 예측값(가설, hypothesis) |
| ③ | `criterion(pred, y)` | 예측값과 정답 비교 → loss |
| ④ | `loss.backward()` | loss를 각 가중치로 미분 → 기울기 계산 |
| ⑤ | `optimizer.step()` | `W = W - lr × 기울기` 로 가중치 갱신 |

→ ①~⑤까지가 **1 epoch(한 바퀴)**.

### 2-2. 왜 `zero_grad()`를 해야 하나?

- PyTorch는 **설계 당시부터 기울기가 누적(accumulate)되는 방식**으로 만들어져 있다.
- 초기화를 안 하면 이전 기울기가 계속 더해져서 잘못된 방향으로 학습된다.
- TensorFlow(Keras)는 이 작업을 자동으로 해줬기 때문에 신경 쓸 필요가 없었다.
- 결론: **훈련 루프 맨 앞에 무조건 붙인다.**

### 2-3. 거의 바뀌지 않는 "공식" 코드

`zero_grad()`, `loss.backward()`, `optimizer.step()` 은 어떤 코드를 봐도 거의 그대로다(예외는 극소수).
→ **외워두면 된다.** 순전파·역전파 흐름이 명확하게 드러나는 구조.

### 2-4. `loss.item()` 을 쓰는 이유

- `loss`를 그대로 출력하면 `tensor(0.123, device='cuda:0', grad_fn=<MseLossBackward0>)` 처럼 **device, grad_fn 등 불필요한 정보까지** 같이 나온다.
- `.item()` → **순수 파이썬 숫자 하나**만 꺼낸다.
- ⚠️ `.item()`은 **값이 1개인 텐서에만** 사용 가능하다.

---

## 3. 평가 함수 `evaluate()`

```python
def evaluate(model, criterion, x, y):
    model.eval()                        # 평가 모드
    with torch.no_grad():               # 기울기 계산 끔
        y_predict = model(x)
        loss = criterion(y_predict, y)
    return loss.item()

last_loss = evaluate(model, criterion, x, y)
print('최종 loss:', last_loss)
```

### train vs evaluate 비교

| 구분 | train | evaluate |
|---|---|---|
| 모드 | `model.train()` | `model.eval()` |
| 옵티마이저 | 필요 | **불필요** (가중치 갱신 안 함) |
| 역전파 | 함 | **안 함** (순전파만) |
| 기울기 | 계산 | `torch.no_grad()` 로 끔 |
| 반복 횟수 | epochs 만큼 | **1번** |

### `model.train()` / `model.eval()` 의 의미

- `model.train()`은 사실 기본값이라 생략해도 동작하지만 명시해 주는 것이 좋다.
- **Dropout**: 훈련 시에는 일부 노드를 끄고(이를 "빼고") 학습하지만, 평가 시에는 **모든 노드를 다시 채워서** 사용한다.
- **BatchNormalization**도 훈련/평가 시 동작이 다르다.
- → 평가·예측 전에는 반드시 `model.eval()`.

### `torch.no_grad()` 를 쓰는 이유

- 평가·예측 시에는 기울기 계산이 필요 없다(비용만 든다).
- 역전파에서는 핵심이지만, 평가 때는 **불필요하게 기울기를 대기(저장)시킬 이유가 없다**.
- 안 써도 결과는 나오지만, **메모리·속도 측면에서 안전빵**으로 붙인다.

---

## 4. 예측(predict)

```python
x_pred = torch.FloatTensor([[4]]).to(DEVICE)
result = model(x_pred)
print('4의 예측값:', result.item())
```

- 학습이 끝난 모델에는 **최종 가중치와 편향**이 들어 있으므로 그냥 모델에 넣으면 된다.
- 기본 단층 모델(y = xW + b)에서 3.4 정도 → 튜닝 후 **약 3.99 ~ 4.001** 까지 맞춤.

---

## 5. GPU 연산

```python
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch:', torch.__version__, '사용 DEVICE:', DEVICE)

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

model = nn.Linear(1, 1).to(DEVICE)
```

- 연산에 쓰이는 **모든 데이터와 모델(가중치·편향)** 을 GPU로 올려야 한다.
  - 순전파 `y = xW + b` → **x, y** 와 **W, b(=model)** 모두 `.to(DEVICE)`
  - 예측 데이터도 `.to(DEVICE)`
- 하나라도 CPU에 남아 있으면 **device 불일치 에러** 발생.
- 💡 데이터가 아주 작을 때는 GPU로 옮기는 비용 때문에 **CPU가 오히려 더 빠를 수 있다.** GPU는 데이터·모델이 커질수록 이득.

---

## 6. 스케일링 (Scaling)

### 6-1. StandardScaler 직접 구현

> StandardScaler = **(x − 평균) / 표준편차**
> MinMaxScaler = **(x − 최솟값) / (최댓값 − 최솟값)** → 0 ~ 1 범위

```python
x_mean = torch.mean(x)
x_std  = torch.std(x)

x = (x - x_mean) / x_std            # 학습 데이터 스케일링
```

- sklearn의 `StandardScaler`를 가져와 써도 되고, 위처럼 직접 구현해도 결과는 같다. 원하는 방식 사용.
- (참고) `torch.std()`는 기본이 표본표준편차(n−1), sklearn은 모표준편차(n)라서 값이 아주 미세하게 다를 수 있다.

### 6-2. ⚠️ 가장 많이 한 실수: 예측 데이터는 스케일링 안 함

```python
# ❌ 틀린 예 — 학습은 스케일링된 데이터로 했는데 예측은 원본 4를 넣음
x_pred = torch.FloatTensor([[4]]).to(DEVICE)

# ✅ 맞는 예 — 학습 데이터의 평균·표준편차로 똑같이 변환
x_pred = (torch.FloatTensor([[4]]).to(DEVICE) - x_mean) / x_std
```

- 학습 데이터 [1, 2, 3]은 스케일링 후 대략 [-1, 0, 1]로 바뀌었는데, 예측에 원본 `4`를 넣으면 엉뚱한 값이 나온다.
- **모든 X 데이터(train / test / predict)는 동일한 기준으로 변환**해야 한다.
- 이때 평균·표준편차는 **학습 데이터(1, 2, 3)의 것**을 사용한다. 1, 2, 3, 4의 평균이 아니다!
  - 예측·평가 데이터는 학습 범위를 조금 벗어나도 상관없다.
- 스케일링 방식이 바뀌면 결과가 틀어질 수 있으므로 **다시 튜닝**한다.

### 6-3. 스케일링을 하는 이유 & 왜 "컬럼별"인가

예시: 몸무게·나이·연봉으로 **키**를 예측한다고 하자.

```
y = x1·w1 (몸무게) + x2·w2 (나이) + x3·w3 (연봉) + b
```

| 컬럼 | 대략적 범위 |
|---|---|
| 몸무게 | 0 ~ 150 |
| 나이 | 0 ~ 100 |
| 연봉 | 수백만 ~ 수천만 (화폐 단위에 따라 더 커짐) |

- 스케일링을 안 하면 값이 압도적으로 큰 **연봉 컬럼에 결과가 종속**되어 버린다 → 몸무게·나이가 있으나 마나.
- 스케일링하면 세 컬럼 모두 비슷한 구간(예: 0~1)으로 맞춰져 **골고루 반영**된다.
- 그래서 스케일링은 **항상 컬럼별로** 한다. (전체 데이터를 하나로 묶어서 하면 안 됨)
- `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `MaxAbsScaler` 등은 모두 **자동으로 컬럼별 처리**한다.

```python
# 다차원 X를 직접 스케일링할 때는 dim=0 (컬럼 방향)
x_mean = torch.mean(x, dim=0)
x_std  = torch.std(x, dim=0)
x = (x - x_mean) / x_std
```

---

## 7. 딥 레이어 구성 (MLP)

Keras의 `Sequential` + `Dense` 와 같은 구조를 PyTorch에서는 `nn.Sequential` + `nn.Linear` 로 만든다.

```python
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)
```

| Keras | PyTorch |
|---|---|
| `Sequential()` | `nn.Sequential(...)` |
| `Dense(5, input_dim=1)` | `nn.Linear(1, 5)` (입력 수, 출력 수) |
| 다음 층의 입력 자동 | 다음 층 입력 = **이전 층 출력과 직접 맞춤** |

- `nn.Linear(in, out)` 에서 **앞 층의 out = 다음 층의 in** 이 되어야 한다.
- 레이어를 늘려 차원을 키우고 쌓는 것이 MLP(다층 퍼셉트론).
- 이전에 만든 코드(스케일링까지 된 버전)를 복사해서 **모델 부분만 바꾸면 된다**.
- 모델도 GPU 연산이므로 `.to(DEVICE)` 필수.
- 참고: 층 사이에 활성화 함수(`nn.ReLU()` 등)가 없으면 여러 층을 쌓아도 결국 선형 변환 하나와 같다. 비선형성이 필요하면 활성화 함수를 넣는다.

---

## 8. 다차원 입력 / 다차원 출력

### 8-1. 입력 여러 개 (MLP 2-1 유형)

- 기존 Keras 실습 데이터(로컬 study 폴더)를 그대로 복사해서 사용.
- 바뀌는 부분은 **입력 shape** 과 **예측 데이터** 뿐.
- 예측 데이터에 따라 기대값(예: 10)이 나오는지 확인.

### 8-2. 입력 3개 → 출력 2개 (MLP 3-1 유형)

```python
model = nn.Sequential(
    nn.Linear(3, 10),
    nn.Linear(10, 8),
    nn.Linear(8, 2),     # 출력 2개
).to(DEVICE)

# 마지막 행 데이터로 예측 → [10, 1] 근처가 나와야 함
x_pred = torch.FloatTensor([[10, 31, 211]]).to(DEVICE)   # 실습 데이터의 다음 값
```

- 핵심: **입력층 = 컬럼 수**, **출력층 = 맞추려는 y 컬럼 수**.
- 예측 데이터도 학습 때와 **같은 스케일링**을 적용해야 한다.

---

## 9. 예측값 꺼내기: `.item()` 에러와 `.detach().cpu().numpy()`

### 9-1. 왜 에러가 날까?

- 출력이 여러 개(다차원)가 되면 `.item()` 사용 불가 → **`.item()`은 값 1개짜리 전용**.
- 그냥 출력하면 값 옆에 `grad_fn`(기울기 정보)과 `device='cuda:0'`가 붙어 나온다.

### 9-2. 해결 방법 2가지

```python
# 방법 1: 결과를 만든 뒤 기울기 정보만 떼어냄
result = model(x_pred).detach().cpu().numpy()

# 방법 2: 애초에 기울기 계산 없이 예측
with torch.no_grad():
    result = model(x_pred).cpu().numpy()
```

| 메서드 | 하는 일 |
|---|---|
| `.detach()` | 계산된 텐서에서 **기울기(grad) 정보 제거** |
| `torch.no_grad()` | 계산 **전에** 기울기 추적을 끔 |
| `.cpu()` | GPU 텐서 → CPU 텐서 |
| `.numpy()` | CPU 텐서 → NumPy 배열 |

- `detach` vs `no_grad`: **하기 전에 배제하냐(no_grad), 한 다음 떼어내냐(detach)** 의 차이. 예측은 1번이라 결과는 동일.
- **NumPy는 GPU 텐서를 바로 변환할 수 없으므로** 반드시 `.cpu()` 를 거쳐야 한다.

---

## 10. Train / Test 분리

```python
# 훈련: train 데이터
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)

# 평가: test 데이터
last_loss = evaluate(model, criterion, x_test, y_test)

# 예측: test 데이터
results = model(x_test).detach().cpu().numpy()
```

- 이전 Keras 실습(train/test로 나눈 버전)의 데이터를 복사해 사용.
- **train → train 데이터 / evaluate·predict → test 데이터**.
- 이번 단계는 지금까지 배운 것만으로 충분히 만들 수 있는 수준.

---

## 11. 전체 템플릿 코드 (오늘 내용 종합)

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 1. 디바이스
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 데이터
x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

# 스케일링 (StandardScaler 직접 구현)
x_mean, x_std = torch.mean(x), torch.std(x)
x = (x - x_mean) / x_std

# 3. 모델
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 1),
).to(DEVICE)

# 4. 컴파일
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 5. 훈련
def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()
    return loss.item()

for epoch in range(1, 101):
    loss = train(model, criterion, optimizer, x, y)
    print(f'epoch: {epoch}, loss: {loss:.6f}')

# 6. 평가
def evaluate(model, criterion, x, y):
    model.eval()
    with torch.no_grad():
        y_pred = model(x)
        loss = criterion(y_pred, y)
    return loss.item()

print('최종 loss:', evaluate(model, criterion, x, y))

# 7. 예측 (같은 기준으로 스케일링!)
x_pred = (torch.FloatTensor([[4]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_pred).cpu().numpy()
print('4의 예측값:', result)
```

---

## 12. 핵심 요약 체크리스트

- [ ] criterion = loss. 회귀는 `nn.MSELoss()`
- [ ] 훈련 1회 = `zero_grad → model(x) → criterion → backward → step`
- [ ] PyTorch는 기울기가 **누적**되므로 `zero_grad()` 필수
- [ ] `loss.item()` 은 값 1개짜리 텐서에서 숫자만 꺼낼 때
- [ ] 평가·예측 시 `model.eval()` + `torch.no_grad()`, 옵티마이저 불필요, 1번만 실행
- [ ] GPU 사용 시 **데이터·모델·예측 데이터 모두** `.to(DEVICE)`
- [ ] 스케일링은 **컬럼별**, 예측·테스트 데이터도 **학습 데이터 기준**으로 동일하게 변환
- [ ] `nn.Sequential` + `nn.Linear(in, out)` 로 레이어 쌓기 (앞 out = 뒤 in)
- [ ] 다차원 출력은 `.detach().cpu().numpy()` 또는 `no_grad` 후 `.cpu().numpy()`
- [ ] train 데이터로 훈련, test 데이터로 평가·예측

---

## 💬 기타 (수업 중 조언)

- 채용 공고의 **경력·나이·학력 제한에 너무 얽매이지 말고 일단 지원**해 볼 것. 기업이 원하는 건 결국 "일할 수 있는 사람"이며, 열심히 하려는 태도와 인성이 중요하다.
- 코드는 Keras에서 했던 것과 대응시켜 보면 빠진 것 없이 다 들어 있다 → `compile`/`fit` 이 어떻게 풀어 쓰였는지 비교하며 복습하기.
