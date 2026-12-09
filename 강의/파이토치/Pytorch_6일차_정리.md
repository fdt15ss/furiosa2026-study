# Pytorch 6일차 정리 — 클래스로 모델 만들기 (`nn.Module`, `__init__`, `forward`)

> 실습 파일: `torch14_class00_iris.py`, `torch14_class01_california.py`, `torch14_class06_cancer.py`, `torch14_class08_wine.py`
> 오늘의 핵심: **`nn.Sequential` 대신 클래스로 모델을 직접 정의하기.** 파이토치 코드는 대부분 이 형식으로 되어 있어서, 이 구조를 이해하는 게 독학하다 포기하는 지점을 넘는 열쇠입니다.

---

## 1. 오늘 배운 흐름 한눈에 보기

```
#1. 데이터      → load → split → scaling → torch.tensor(...).to(DEVICE)
#2. 모델구성    → class Model(nn.Module): __init__ (정의) + forward (실행 순서)
#3. 컴파일/훈련 → criterion, optimizer, train() 반복
#4. 평가/예측   → model.eval() + torch.no_grad() → 지표 계산 (acc / r2)
```

| 파일 | 데이터 | 문제 유형 | 출력층 | Loss | y dtype / shape |
|---|---|---|---|---|---|
| class00 | iris (150, 4) | 다중분류 (3클래스) | `Linear(16, 3)` | `CrossEntropyLoss` | `long`, `(N,)` |
| class01 | california (20640, 8) | 회귀 | `Linear(8, 1)` | `MSELoss` | `float32`, `(N, 1)` |
| class06 | breast_cancer (569, 30) | 이진분류 | `Linear(8, 1)` + `Sigmoid` | `BCELoss` | `float32`, `(N, 1)` |
| class08 | wine (178, 13) | 다중분류 (3클래스) | `Linear(16, 3)` | `CrossEntropyLoss` | `long`, `(N,)` |

---

## 2. 클래스 기본 개념 (파이썬 복습)

### 2-1. 용어 정리

| 용어 | 의미 | 오늘 코드에서 |
|---|---|---|
| 클래스(class) | 설계도 | `class Model(nn.Module)` |
| 인스턴스(instance) | 설계도로 만든 실제 객체 | `model = Model(4, 3)` |
| 메서드(method) | 클래스 안에 있는 함수 | `__init__`, `forward` |
| 상속 | 부모 클래스의 기능·데이터를 그대로 물려받기 | `(nn.Module)` |
| `self` | **인스턴스 자기 자신** | `self.linear1 = ...` |

> 강의 포인트: 클래스 안의 함수는 정식 명칭이 **메서드**. 편하게 "함수"라고 불러도 되지만, 면접이나 교수님과 이야기할 때는 메서드라고 하는 게 좋습니다.

### 2-2. `__init__` — 초기화(initialize)

- 언더바 두 개(`__xxx__`)로 둘러싸인 메서드는 **매직 메서드(던더 메서드)**: 파이썬이 특정 시점에 자동으로 불러주는 특별한 메서드입니다.
- `__init__`은 **인스턴스를 만드는 순간 자동 실행**됩니다.

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        ...
        print("메롱")

model = Model(4, 3)   # ← 이 줄만 실행해도 "메롱"이 출력됨
```

수업에서 `print("메롱")`을 넣고 `exit()`으로 멈춰본 이유가 이것이었습니다. 인스턴스화만 했는데 출력이 나온다면 `__init__`이 자동으로 실행된 것이고, 이 시점에 `linear1~5`, `relu`, `dropout`이 메모리에 올라가 준비된 상태가 됩니다.

### 2-3. `self` — 인스턴스 자기 자신

- **클래스 안에서 만든 변수(속성)는 앞에 반드시 `self.`를 붙입니다.**
- `self.`를 붙여야 다른 메서드(`forward`)에서도 꺼내 쓸 수 있습니다.

```python
self.linear1 = nn.Linear(input_dim, 64)   # O: forward에서 self.linear1로 사용 가능
linear1 = nn.Linear(input_dim, 64)        # X: __init__이 끝나면 사라지는 지역변수
```

### 2-4. `super().__init__()` — 부모 초기화

- `super()` = **부모 클래스**(여기서는 `nn.Module`)
- `super().__init__()` = 부모의 `__init__`을 먼저 실행해서, 상속받은 기능을 쓸 수 있게 준비하는 것.
- 강의 비유: "아빠는 슈퍼맨" → `super`는 아빠(부모), 상속받은 재산을 쓸 수 있게 해주는 **꼬리뼈** 같은 한 줄.

아래 세 가지는 모두 같은 개념입니다. 코드마다 다르게 쓰여 있어서 헷갈릴 수 있습니다.

```python
super().__init__()                    # 파이썬 3 방식 (권장)
super(Model, self).__init__()         # 파이썬 2 시절 방식, 지금도 동작
super().__init__(*args, **kwargs)     # 추가 인자를 부모에게 그대로 넘기는 방식 (cancer, wine)
```

> ⚠️ 수업 중 "주석해도 되나?"라는 질문이 있었는데, **`nn.Module`을 상속할 때는 지우면 안 됩니다.**
> `super().__init__()` 없이 `self.linear1 = nn.Linear(...)`를 하면
> `AttributeError: cannot assign module before Module.__init__() call` 에러가 납니다.
> 파이토치가 레이어와 파라미터를 등록하는 공간이 부모 `__init__`에서 만들어지기 때문입니다.

### 2-5. `*args`, `**kwargs` — 개수 제한 없는 인자

| 문법 | 받는 형태 | 예 |
|---|---|---|
| `*args` (별 하나) | 위치 인자들을 **튜플**로 | `f(1, 2, 3)` → `args = (1, 2, 3)` |
| `**kwargs` (별 두 개) | 키워드 인자들을 **딕셔너리**로 | `f(a=1, b=2)` → `kwargs = {'a': 1, 'b': 2}` |

```python
def __init__(self, input_dim, output_dim, *args, **kwargs):
    super().__init__(*args, **kwargs)
```
VS Code 자동완성이 이 형태로 만들어주는 경우가 많습니다. 의미는 "내가 쓰지 않는 나머지 인자는 부모에게 그대로 전달".

### 2-6. 매개변수 이름은 자유

```python
class Model(nn.Module):
    def __init__(self, aaa, bbb):   # 이름은 아무거나 가능
        ...
model = Model(4, 3)                 # 대신 인스턴스화할 때 개수는 맞춰야 함
```
- 입력·출력 차원을 매개변수로 빼두면 **다른 데이터셋에 재사용**하기 쉽습니다 (iris → `Model(4, 3)`, wine → `Model(13, 3)`).
- 레이어마다 노드 수를 바꾸고 싶으면 `__init__(self, input_dim, output_dim, h1, h2, h3)`처럼 매개변수를 늘리면 됩니다.

---

## 3. 파이토치 클래스 모델의 구조

### 3-1. 기본 템플릿

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # ① 정의 — 사용할 레이어(재료)를 준비만 함
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # ② 실행 순서 — 진짜 모델 구성(데이터가 흐르는 순서)
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        return x

model = Model(4, 3).to(DEVICE)   # ③ 인스턴스화 + device 이동
```

| 구분 | `__init__` | `forward` |
|---|---|---|
| 역할 | 레이어 **정의**(재료 준비) | 레이어 **연결 순서**(요리 순서) |
| 실행 시점 | 인스턴스화할 때 1번 | `model(x)`를 호출할 때마다 |
| 비유 | 재료를 냉장고에 넣어둠 | 재료를 꺼내 순서대로 조리 |

> ⚠️ 강의 강조: `__init__` 안의 `self.linear1~5`는 **정의만 한 것, 실행이 아닙니다.**

### 3-2. 재사용 가능한 레이어 vs 재사용하면 안 되는 레이어

```python
self.relu = nn.ReLU()        # 하나만 정의하고 forward에서 여러 번 사용 OK (가중치 없음)
self.dropout = nn.Dropout()  # 여러 번 사용 OK (가중치 없음)
self.linear1, self.linear2   # 각각 따로 정의해야 함 (가중치가 있음!)
```
`nn.Linear`는 각자 가중치(W, b)를 갖고 있으므로, 같은 `self.linear1`을 두 번 쓰면 **같은 가중치를 공유**하게 됩니다. 파라미터가 없는 `ReLU`, `Dropout`, `Sigmoid`만 재사용하세요.

### 3-3. `forward`는 왜 꼭 있어야 하나?

`forward`를 빼고 실행하면 이런 에러가 납니다.

```
NotImplementedError: Module [Model] is missing the required "forward" function
```

- 우리 코드 어디에도 `model.forward(x)`라고 직접 부른 곳은 없습니다.
- 그런데 에러가 나는 이유는 **부모(`nn.Module`, 아빠)가 `forward`를 찾기 때문**입니다.
- `model(x)`를 하면 → `nn.Module.__call__`이 실행되고 → 그 안에서 `self.forward(x)`를 호출합니다.

```python
hypothesis = model(x)          # O 권장: 내부적으로 forward 실행 + hook 등 부가 처리
hypothesis = model.forward(x)  # 동작은 하지만 비권장 (hook이 무시됨)
```

> 💡 **에러 메시지를 그대로 따라가면 해결된다.** "forward가 없다" → forward를 만든다. 강의에서 말한 "에러 뜨면 행복하라"의 의미.

### 3-4. `nn.Sequential`과 비교

```python
# Sequential 방식 (iris 주석 부분)
model = nn.Sequential(
    nn.Linear(4, 64), nn.ReLU(),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 32), nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3),
).to(DEVICE)
```

| | `nn.Sequential` | `class Model(nn.Module)` |
|---|---|---|
| 작성 | 짧고 간단 | 조금 길다 |
| 흐름 | 위에서 아래로 일직선만 | 분기, 합치기, 조건문 등 자유 |
| 비슷한 Keras | `Sequential` | 함수형 API / Subclassing |
| 실무·논문 코드 | 가끔 | **대부분 이 방식** |

드롭아웃 위치 하나만 빼면 두 방식은 같은 모델입니다.

---

## 4. 수업 중 만난 에러 정리

| 에러 | 원인 | 해결 |
|---|---|---|
| `missing the required "forward" function` | `forward` 메서드 없음 | `def forward(self, x):` 작성 |
| `Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` | 데이터는 GPU, 모델은 CPU(기본값) | `model = Model(4, 3).to(DEVICE)` |
| `cannot assign module before Module.__init__() call` | `super().__init__()` 누락 | 부모 초기화를 맨 앞에 |
| `Can't call numpy() on Tensor that requires grad` | 그라디언트 추적 중인 텐서를 numpy로 변환 | `.detach().cpu().numpy()` 또는 `torch.no_grad()` |

> 💡 데이터와 모델은 반드시 **같은 device**에 있어야 합니다. 텐서와 모델 모두 `.to(DEVICE)`를 습관처럼 붙이세요.

---

## 5. 데이터셋별 코드 핵심

### 5-1. 공통: 시드 고정 + device

```python
SEED = 333
random.seed(SEED)           # 파이썬 random
np.random.seed(SEED)        # numpy
torch.manual_seed(SEED)     # torch CPU
torch.cuda.manual_seed(SEED)# torch GPU

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
가중치 초기값과 드롭아웃 마스크가 매번 같아져서 실험 결과를 재현할 수 있습니다.

### 5-2. 공통: 스케일링은 train에만 fit

```python
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)  # train으로 평균·표준편차 학습 + 변환
x_test  = scaler.transform(x_test)       # test는 변환만 (데이터 누수 방지)
```

### 5-3. 다중분류 — iris, wine

```python
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)    # (N,)
y_test  = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)    # long == int64
criterion = nn.CrossEntropyLoss()
```
- `torch.long`과 `torch.int64`는 **같은 타입**입니다.
- `CrossEntropyLoss` = `LogSoftmax` + `NLLLoss`. 내부에 소프트맥스가 들어있어서 **모델 마지막에 Softmax를 넣지 않습니다** (iris의 `# nn.Softmax()` 주석 이유).
- 정답은 원핫이 아니라 **클래스 번호(0, 1, 2)** 그대로 → Keras의 `sparse_categorical_crossentropy`와 같은 개념.

예측값 → 정확도:
```python
y_predict = model(x_test)               # (N, 3) 로짓
y_predict = torch.argmax(y_predict, 1)  # dim=1(열 방향)에서 가장 큰 값의 인덱스 → (N,)
acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
```

wine에서는 `np.unique_counts(y)`로 클래스 분포를 확인했습니다 (NumPy 2.0+ 신규 함수, 예전 방식은 `np.unique(y, return_counts=True)`).
```
values=[0, 1, 2], counts=[59, 71, 48]
```
분포가 고르지 않으므로 `stratify=y`로 train/test 비율을 맞췄습니다.

### 5-4. 회귀 — california

```python
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)  # (N,) → (N, 1)
criterion = nn.MSELoss()
...
r2 = r2_score(y_test, y_pred)
```
- 모델 출력이 `(N, 1)`이므로 y도 `unsqueeze(1)`로 `(N, 1)`을 맞춰줍니다. 안 맞추면 브로드캐스팅으로 `(N, N)`이 되어 loss가 틀어집니다(경고 발생).
- 회귀는 stratify를 쓰지 않습니다 (연속값이라 클래스가 없음).

### 5-5. 이진분류 — cancer

```python
self.sigmoid = nn.Sigmoid()          # 마지막에 sigmoid → 0~1 확률
criterion = nn.BCELoss()             # Binary Cross Entropy
...
y_pred = torch.round(y_pred)         # 0.5 기준으로 0/1
acc = accuracy_score(y_test, y_pred) # acc : 0.9649
```
- 이진분류 y도 `float32` + `unsqueeze(1)`.
- 💡 실무 팁: `Sigmoid + BCELoss` 대신 **`BCEWithLogitsLoss`**(sigmoid 내장, 수치적으로 더 안정적)를 많이 씁니다. 이 경우 모델 끝의 Sigmoid를 빼고, 예측할 때만 `torch.sigmoid()`를 적용합니다.

### 5-6. 문제 유형별 치트시트

| 유형 | 마지막 활성화 | Loss | y dtype | y shape | 예측 후처리 |
|---|---|---|---|---|---|
| 회귀 | 없음 | `MSELoss` | float32 | (N, 1) | 그대로 |
| 이진분류 | Sigmoid | `BCELoss` | float32 | (N, 1) | `torch.round` |
| 다중분류 | 없음 | `CrossEntropyLoss` | long | (N,) | `torch.argmax(…, 1)` |

---

## 6. 훈련/평가 함수 정리

```python
def train(model, criterion, optimizer, x, y):
    model.train()                 # (권장) 드롭아웃 켜기
    optimizer.zero_grad()         # ① 기울기 초기화
    hypothesis = model(x)         # ② 순전파 (forward)
    loss = criterion(hypothesis, y)  # ③ 손실 계산
    loss.backward()               # ④ 역전파: 그라디언트 계산
    optimizer.step()              # ⑤ 가중치 갱신
    return loss.item()            # 텐서 → 파이썬 숫자

def evaluate(model, criterion, x, y):
    model.eval()                  # 드롭아웃·배치정규화를 평가 모드로
    with torch.no_grad():         # 그라디언트 계산 안 함 (메모리·속도 절약)
        y_pred = model(x)
        loss = criterion(y_pred, y)
    return loss.item()
```

| | `model.train()` | `model.eval()` |
|---|---|---|
| Dropout | 켜짐 (무작위로 노드 끔) | 꺼짐 (전부 사용) |
| BatchNorm | 배치 통계 사용 | 학습된 이동평균 사용 |

| | `model.eval()` | `torch.no_grad()` |
|---|---|---|
| 하는 일 | 레이어 **동작 방식** 변경 | **그라디언트 추적** 끔 |
| 둘 중 하나만? | ❌ 평가할 때는 **둘 다** 쓰는 게 정석 | |

> ⚠️ 오늘 코드에서 `train()` 안의 `model.train()`이 주석 처리되어 있습니다. 모듈은 기본이 train 모드라 지금은 문제가 없지만, **훈련 → 평가 → 다시 훈련** 구조(epoch마다 검증)로 바꾸면 eval 모드가 유지되어 드롭아웃이 꺼진 채 학습됩니다. 주석을 풀어두는 습관을 들이세요.

---

## 7. Dropout: 텐서플로 vs 파이토치

```python
self.dropout = nn.Dropout(0.2)   # 20%를 끄고 80%를 남김
```
- 숫자 = **버리는(drop) 비율**. `0.2`면 노드의 20%를 0으로 만들고, 남은 값은 `1/(1-0.2)`배로 키워 기대값을 맞춥니다.
- 📌 보충: 강의에서 "텐서플로와 반대"라는 말이 나왔는데, 정확히는 **TF1의 `tf.nn.dropout(keep_prob=0.7)`**이 "남길 비율"이었습니다. **Keras `Dropout(0.2)`와 PyTorch `nn.Dropout(0.2)`는 둘 다 버리는 비율**로 같습니다. 옛날 TF1 코드를 볼 때만 헷갈리지 않으면 됩니다.

---

## 8. 텐서 → numpy 변환

```python
y_pred = model(x_test)                       # requires_grad=True, cuda
y_pred = y_pred.detach().cpu().numpy()       # 그래프 분리 → CPU → numpy
```

| 메서드 | 하는 일 |
|---|---|
| `.detach()` | 계산 그래프에서 분리 (그라디언트 추적 끊기) |
| `.cpu()` | GPU → CPU (numpy는 CPU 메모리만 다룸) |
| `.numpy()` | 텐서 → ndarray |
| `.item()` | 원소 1개짜리 텐서 → 파이썬 숫자 (loss 출력용) |

- iris에서 `argmax` 결과는 `.detach()` 없이 `.numpy()`가 됐습니다. **argmax는 미분 불가능한 연산이라 결과에 그라디언트가 붙지 않기 때문**입니다. 반면 california처럼 출력값을 그대로 변환할 때는 `.detach()`가 필요합니다.
- 가장 깔끔한 방법은 예측도 `with torch.no_grad():` 안에서 하는 것 (wine 방식).

---

## 9. 코드 리뷰 — 개선 포인트

1. **iris: `output_dim`을 받는데 안 씀**
   `self.linear5 = nn.Linear(16, 3)` → `nn.Linear(16, output_dim)`으로 바꿔야 재사용 의미가 살아납니다 (cancer, wine은 올바르게 사용).

2. **iris: `linear4 → linear5` 사이에 활성화 함수 없음**
   활성화 없이 Linear 두 개를 이으면 수학적으로 Linear 하나와 같습니다. 의도한 게 아니면 `relu`를 넣으세요.

3. **`accuracy_score` 인자 순서**
   시그니처는 `accuracy_score(y_true, y_pred)`. iris는 `(y_predict, y_test)`로 반대지만 정확도는 대칭이라 결과가 같습니다. 다만 `precision`, `recall`, `f1`에서는 결과가 달라지므로 **항상 `(정답, 예측)` 순서**로 쓰는 습관을 들이세요.

4. **평가 밖에서 예측할 때 `no_grad` 없음**
   iris·california·cancer는 `evaluate()` 이후 `model(x_test)`를 다시 호출합니다. eval 모드는 유지되지만 그라디언트 추적은 켜져 있으므로 `with torch.no_grad():`로 감싸는 게 좋습니다.

5. **학습률 차이 체감하기**
   iris·california는 `lr=0.01`, cancer·wine은 `lr=0.0001`. lr이 작으면 epoch을 더 늘려야 수렴합니다. 결과가 다르면 lr과 epochs를 같이 조정해보세요.

---

## 10. 오늘의 결과

| 파일 | 지표 | 결과 |
|---|---|---|
| cancer | acc | 0.9649 |
| wine | acc / loss | 0.9722 / 0.2835 |
| iris | acc | 실행 결과 확인 |
| california | r2 | 실행 결과 확인 |

---

## 11. 핵심 요약 (복습 체크리스트)

- [ ] `class Model(nn.Module)` → `nn.Module`을 **상속**해서 파이토치 기능을 모두 물려받는다
- [ ] `__init__`은 **인스턴스화할 때 자동 실행**, 레이어를 **정의만** 한다
- [ ] 클래스 안의 변수는 `self.`를 붙인다 (`self` = 인스턴스 자신)
- [ ] `super().__init__()`은 부모 초기화, `nn.Module` 상속 시 **필수**
- [ ] `forward`가 **실제 모델 구성**, `x`를 받아 순서대로 통과시키고 `return x`
- [ ] `model(x)` → 부모의 `__call__` → `forward` 자동 호출
- [ ] 모델도 데이터도 `.to(DEVICE)`
- [ ] 다중분류: `long` + `CrossEntropyLoss` + `argmax` / 이진: `float (N,1)` + `Sigmoid` + `BCELoss` + `round` / 회귀: `float (N,1)` + `MSELoss`
- [ ] 평가는 `model.eval()` + `torch.no_grad()` 둘 다
- [ ] numpy 변환은 `.detach().cpu().numpy()`
