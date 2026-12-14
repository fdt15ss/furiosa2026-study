# PyTorch 7일차 정리

> 주제: **TensorDataset + DataLoader로 배치 학습하기** (유방암 데이터 이진분류)
>
> 오늘의 핵심 키워드 두 가지
> 1. **`TensorDataset`** → X와 Y를 하나로 **합친다**
> 2. **`DataLoader`** → 합친 데이터를 **배치 단위로 나눈다**

---

## 1. 복습: 클래스형 모델 구조

실무 PyTorch 코드는 90% 이상이 `nn.Module`을 상속받은 **클래스**로 작성된다.

```python
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # self.변수 : 사용할 레이어를 여기서 모두 정의
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 16)
        self.linear4 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):          # nn.Module의 forward → 순전파 정의
        x = self.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.relu(self.linear2(x))
        x = self.relu(self.linear3(x))
        x = self.linear4(x)
        return x

model = Model(4, 3).to(DEVICE)     # 인스턴스화 시점에 __init__ 실행
```

| 구분 | 설명 |
|---|---|
| `__init__` | 인스턴스를 만들 때 실행. 레이어(`self.~`)를 정의 |
| `forward` | `model(x)` 호출 시 실행되는 순전파. `nn.Module`을 상속받았기 때문에 동작 |
| `input_dim`, `output_dim` | `__init__`의 입력 매개변수 → 모델 재사용 가능 |

- `x`를 계속 같은 이름으로 덮어써도 된다 (`h1`, `h2`로 나눌 필요 없음). 함수형 모델처럼 흐름만 맞추면 된다.
- 모델 클래스는 별도 파일(패키지)로 분리하면 더 깔끔하게 재사용할 수 있다.

### 다중분류에서 마지막 레이어에 Softmax가 없는 이유
- `nn.CrossEntropyLoss` = **Softmax + Categorical CrossEntropy**가 합쳐져 있다.
- 라벨도 정수 그대로 받으므로 **원핫 인코딩이 필요 없다** (sparse 방식).

---

## 2. 복습: train / evaluate 함수

### train 함수의 흐름

```python
def train(model, criterion, optimizer, x, y):
    model.train()
    optimizer.zero_grad()          # ① 기울기 초기화 (PyTorch는 기울기가 누적되기 때문)
    hypothesis = model(x)          # ② 순전파 (y = wx + b)
    loss = criterion(hypothesis, y)# ③ loss 계산
    loss.backward()                # ④ 역전파: loss를 weight로 미분 → 기울기 계산
    optimizer.step()               # ⑤ 가중치 갱신: w = w - lr * ∂loss/∂w
    return loss.item()
```

> 핵심 공식: **w = w − lr × (∂loss / ∂w)**
> - `loss.backward()` → `∂loss/∂w` 계산까지
> - `optimizer.step()` → 실제 가중치 갱신

### evaluate 함수에서 빠지는 것

| train에 있는 것 | evaluate에서 |
|---|---|
| `optimizer` | 필요 없음 (가중치 갱신 X) |
| `zero_grad()`, `backward()`, `step()` | 필요 없음 |
| `model.train()` | `model.eval()`로 변경 (Dropout, BatchNorm 비활성화) |
| — | `with torch.no_grad():` 추가 (기울기 계산 차단, **안전빵**) |

- `torch.no_grad()`는 없어도 돌아가긴 하지만, 코드가 길어지면 반드시 필요해지므로 습관적으로 넣는다.
- 평가는 가중치 갱신이 없으므로 **한 번만** 돌리면 된다.

### 예측 후처리
- **다중분류**: `argmax` 적용
- **이진분류**: `round` 처리 (Sigmoid 출력 0~1 → 0 또는 1)
- 결과가 GPU 텐서이고 기울기 정보가 남아 있을 수 있으므로 → `.detach().cpu().numpy()`

---

## 3. 이진분류 실습 준비 (Breast Cancer)

`iris` 코드를 복사해서 이진분류(`load_breast_cancer`)로 수정한다.

### 바꿔야 할 부분

```python
from sklearn.datasets import load_breast_cancer
datasets = load_breast_cancer()
x, y = datasets.data, datasets.target        # x.shape = (569, 30)

# train_test_split(train_size=0.9), StandardScaler는 그대로 사용

x_train = torch.FloatTensor(x_train).to(DEVICE)
x_test  = torch.FloatTensor(x_test).to(DEVICE)

# ★ 이진분류의 y는 float32 + 2차원으로!
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)   # (N,) → (N, 1)
y_test  = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)
```

| 문제 유형 | y 자료형 | 이유 |
|---|---|---|
| 회귀 | `float32` | 연속값 |
| 이진분류 | `float32` | Sigmoid 출력이 0~1 사이 값이고, BCELoss가 float을 요구 |
| 다중분류 | `long`(int64) | CrossEntropyLoss가 클래스 인덱스를 요구 |

> 💡 에러가 날 때 `warnings`를 무시하는 코드로 지워버리기 전에, **경고 메시지를 먼저 읽고 원인을 확인하는 습관**을 들이자.

---

## 4. ⭐ TensorDataset — X와 Y 합치기

### 왜 합치는가?
- 지금까지는 `x_train`, `y_train`을 따로 넘겼지만, **PyTorch의 보편적인 방식은 X와 Y를 하나의 데이터셋으로 묶는 것**이다.
- MNIST 같은 공식 데이터셋도 X와 라벨 Y가 묶인 형태로 제공된다 (TensorFlow도 비슷한 구조).

```
기존:  x_train, x_test, y_train, y_test
변경:  train_set = (x_train + y_train),  test_set = (x_test + y_test)
```

### 사용법

```python
from torch.utils.data import TensorDataset, DataLoader

train_set = TensorDataset(x_train, y_train)   # X, Y 합치기 끝!
test_set  = TensorDataset(x_test, y_test)

print(train_set)        # <torch.utils.data.dataset.TensorDataset object at ...> → 객체(래핑되어 내부가 안 보임)
print(type(train_set))  # <class 'torch.utils.data.dataset.TensorDataset'>
print(len(train_set))   # 512  (569 × 0.9)
print(len(test_set))    # 57
```

### 내부 구조 들여다보기

```python
print(train_set[0])
# (tensor([...30개 값...]), tensor([1.]))   ← 튜플 (X, Y)

print(train_set[0][0])  # 첫 번째 샘플의 X → 30개 (feature 수)
print(train_set[0][1])  # 첫 번째 샘플의 Y → 라벨
print(train_set[511])   # 마지막 샘플 (인덱스 0 ~ 511)
```

- `TensorDataset`은 **(X, Y) 튜플**이 512개 들어 있는 **리스트처럼 인덱싱 가능한 구조**다.
- X가 30개인 이유 → 데이터의 **컬럼(feature, 열, 속성) 개수**가 30이기 때문.

> 📌 행무시 열우선! 데이터에서 가장 중요한 건 **열(feature) 개수**다.

---

## 5. ⭐ DataLoader — 배치 단위로 나누기

### 왜 배치가 필요한가?
- 데이터가 2억 5천만 개라면 한 번에 메모리(GPU)에 올릴 수 없다.
- Keras에서는 `fit(batch_size=32)`로 넣었는데, 지금까지 PyTorch 코드는 **전체 데이터를 통째로(풀배치)** 학습하고 있었다 → 실무에서 그대로 쓸 수 없음.

### TensorFlow vs PyTorch 배치 처리 차이

| 프레임워크 | 배치를 정하는 위치 |
|---|---|
| TensorFlow / Keras | **훈련(`fit`) 시점**에 `batch_size` 지정 |
| PyTorch | **데이터 단계(DataLoader)** 에서 미리 배치 단위로 잘라 준비 |

### 사용법

```python
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=100, shuffle=False)
```

| 파라미터 | 설명 |
|---|---|
| `batch_size` | 몇 개씩 자를지. **train과 test를 동일하게** 맞추는 게 일반적 |
| `shuffle` | train은 `True`(섞기), test는 `False`(있는 그대로). 섞어도 큰 문제는 없지만 필요가 없음 |

### 배치 개수 계산

```python
print(len(train_loader))  # 6
```

- 512개를 100개씩 → `100, 100, 100, 100, 100, 12` → **6개 배치**
- `batch_size=5`라면 512 / 5 = 102.4 → **103개 배치**
- test는 57개라 batch 100이면 **1개 배치** (57개)

### 배치 하나의 shape (batch_size=100)

| | X | Y |
|---|---|---|
| 배치 1~5 | `(100, 30)` | `(100, 1)` |
| 배치 6 (마지막) | `(12, 30)` | `(12, 1)` |
| test 배치 | `(57, 30)` | `(57, 1)` |

→ 즉 DataLoader는 **배치 크기만큼 잘린 TensorDataset 6개가 준비된 것**과 같다.

---

## 6. Iterable vs Iterator

```python
print(train_loader[0])   # ❌ TypeError: 'DataLoader' object is not subscriptable
```

- `DataLoader`는 **Iterator가 아니라 Iterable 객체**다 → 인덱싱(`[0]`)도, `next()`도 직접 안 된다.
- 어렵게 생각하지 말고 **"Iter~ 가 나오면 무조건 for문"** 으로 꺼내면 된다.

### 방법 1: for문 (실제로 쓰는 방식)

```python
for aaa in train_loader:
    print(aaa)        # [X 배치(100,30), Y 배치(100,1)]
    break             # 첫 번째 배치만 확인
```

### 방법 2: `iter()`로 강제 변환 후 `next()` (확인용)

```python
bbb = iter(train_loader)   # Iterable → Iterator 강제 변환
aaa = next(bbb)            # 첫 번째 배치
```

> ⚠️ 예전 코드의 `bbb.next()`는 **Python 3에서 동작하지 않는다**.
> 반드시 내장함수 **`next(bbb)`** 형태로 쓴다. (수업 환경: Python 3.11)
> 이 방법은 출력 모양을 보기 위한 것일 뿐, 암기할 필요는 없다.

---

## 7. 모델 수정 (이진분류)

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 16)
        self.linear4 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.sigmoid = nn.Sigmoid()      # ★ 이진분류 → Sigmoid를 __init__에 먼저 정의

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.dropout(x)
        x = self.relu(self.linear2(x))
        x = self.relu(self.linear3(x))
        x = self.sigmoid(self.linear4(x))
        return x

model = Model(30, 1).to(DEVICE)   # 입력 30 (feature 수), 출력 1

criterion = nn.BCELoss()          # ★ Binary Cross Entropy
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

> 참고: Sigmoid를 모델에서 빼고 `nn.BCEWithLogitsLoss()`를 쓰는 방식도 많이 쓰인다 (수치적으로 더 안정적).

---

## 8. ⭐ 배치 학습 train 함수

```python
def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:      # 배치 수만큼 반복 (여기선 6번)
        optimizer.zero_grad()
        hypothesis = model(x_batch)      # x 대신 x_batch
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()        # 배치별 loss 누적

    return total_loss / len(loader)      # 배치 loss의 평균 (len(loader) = 배치 개수)
```

- `for x_batch, y_batch in loader` → 각 배치가 `(X, Y)` 묶음이므로 언패킹하면 사이좋게 나눠 들어간다.
- **train 함수 1번 실행 = 1 epoch** (그 안에서 배치 6번 학습)
- 6 배치를 도는 것은 결국 "작은 데이터로 6번 훈련"하는 것과 같은 원리. 배치마다 `zero_grad → 순전파 → loss → backward → step` 반복.

### 훈련 루프

```python
epochs = 200
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)   # x_train, y_train 대신 train_loader
    print(f'epoch: {epoch}, loss: {loss}')
```

> 기존 코드와의 차이는 **train 함수 안에 배치 for문이 하나 추가**된 것뿐이다.

### 💡 loss를 꼭 배치 수로 나눠야 할까?
- loss는 **절대적 기준이 아니라 상대적 기준**이다.
- 6배치 합계 0.6이든 평균 0.1이든, **같은 방식으로 계산한 결과끼리 비교**한다면 의미는 같다.
- 그래서 평균을 안 내는 코드도 많다. 단, **실험마다 방식은 반드시 통일**해야 한다.
- loss 값이 너무 커지는 경우 등을 고려하면 통상적으로 **평균을 내는 쪽이 낫다**.

---

## 9. ⭐ 배치 평가 evaluate 함수 (예측값까지 반환)

테스트 데이터도 실무에서는 배치가 여러 개가 되므로, **배치별 예측값과 정답을 리스트에 모은 뒤 합쳐야** 한다.

```python
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0
    y_predict_list = []
    y_true_list = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()

            y_predict_list.append(y_pred)    # 배치별 예측값 누적
            y_true_list.append(y_batch)      # 배치별 정답 누적

    y_predict = torch.cat(y_predict_list, dim=0)   # 리스트 → 하나의 텐서로 이어붙이기
    y_true    = torch.cat(y_true_list, dim=0)

    return total_loss / len(loader), y_predict, y_true
```

- `torch.cat(리스트, dim=0)` → 텐서 리스트를 **0번 축(행) 방향으로 사슬처럼 이어 붙임** (= concatenate)
- 리턴값이 3개 → 받을 때도 3개로 언패킹

### 최종 평가

```python
from sklearn.metrics import accuracy_score

last_loss, y_predict, y_true = evaluate(model, criterion, test_loader)
print('최종 loss :', last_loss)

# GPU → CPU → numpy, 그리고 이진분류이므로 round
y_predict = np.round(y_predict.detach().cpu().numpy())
y_true    = np.round(y_true.cpu().numpy())         # 안전빵으로 round

acc = accuracy_score(y_true, y_predict)
print('acc :', acc)
```

> ⚠️ 수업 중 `acc = 1.0`이 나왔는데, 강사도 "뭔가 싸하다"고 언급했다.
> 이렇게 너무 잘 나오면 **데이터 누수, 라벨/예측 shape, round 위치 등을 한 번 점검**해 보는 습관을 갖자.
> 또한 test 배치가 1개뿐이라 `append` 없이도 돌아가지만, **배치 크기를 줄이면(예: 50 이하) 바로 문제가 드러난다** → 위처럼 리스트 + `torch.cat`으로 처리하는 것이 정석.

---

## 10. 전체 흐름 요약

```
[데이터 준비]
  load → split → scaler → torch.FloatTensor (y: 이진/회귀는 float + 2D, 다중은 long)
        ↓
  TensorDataset(x, y)      ← X, Y 합치기
        ↓
  DataLoader(batch_size, shuffle)   ← 배치 나누기

[모델]
  class Model(nn.Module): __init__ / forward

[컴파일]
  criterion (BCELoss / CrossEntropyLoss / MSELoss), optimizer

[훈련]
  for epoch:
      for x_batch, y_batch in train_loader:
          zero_grad → forward → loss → backward → step

[평가·예측]
  model.eval() + torch.no_grad()
  for x_batch, y_batch in test_loader: 예측값 append
  torch.cat → cpu → numpy → round/argmax → accuracy
```

### PyTorch에서 다들 포기하는 지점 (= 오늘까지 배운 것)
1. `zero_grad` ~ `optimizer.step()` 의 훈련 구조
2. 평가 시 `model.eval()` + `torch.no_grad()`
3. 클래스형 모델
4. **TensorDataset + DataLoader 적용**

→ 이것만 넘기면 나머지는 TensorFlow 때 배운 딥러닝 개념과 동일하다.

---

## 11. 과제

`06_cancer`를 DataLoader 버전으로 만든 것처럼, 나머지도 DataLoader 버전으로 변환하기 (**batch_size는 32 정도로**)

| 파일 | 문제 유형 | 수정 포인트 |
|---|---|---|
| `california` | 회귀 | `MSELoss`, 출력층 활성화 없음, y는 float + 2D, round 대신 `r2_score` |
| `iris` | 다중분류 | `CrossEntropyLoss`, y는 `LongTensor`(1D), Softmax 없이 **`argmax`** 후 accuracy |
| `cancer` | 이진분류 | 오늘 실습 (Sigmoid + BCELoss + round) |

> 반드시 복습하기! 설명을 들으면 쉬워 보여도 혼자 다시 짜보면 막힌다.

### 다음 시간 예고
- **MNIST** 들어감 (TensorFlow에서 딥러닝 개념을 이미 배웠으니, 차이점 위주로 빠르게 진행)
