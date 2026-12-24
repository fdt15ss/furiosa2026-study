# PyTorch 11일차 정리

> 주제: **CSV 시계열 데이터(넷플릭스 주가)를 커스텀 데이터셋으로 만들고 LSTM에 넣기**
>
> 오늘의 핵심
> 1. 판다스로 CSV를 읽고 → **넘파이 float32**로 바꾼 뒤 → 커스텀 데이터셋에 넣는다
> 2. 커스텀 데이터셋 안에서 **X·Y 합치기 + 전처리(스케일링) + 시계열 자르기(split)** 까지 한 번에 한다
> 3. `__len__` = **전체 개수 − timesteps**, `__getitem__` = **`x[idx : idx+timesteps]`, `y[idx+timesteps]`**
> 4. 이 틀을 한 번 잡아두면 다른 시계열 데이터에도 그대로 재활용할 수 있다

---

## 0. (수업 초반) WSL 배포판 하나 더 설치하기

이전에 Hermes Agent를 설치했던 것과 비슷한 방식으로 새 배포판을 하나 더 깔았다.

```powershell
# 설치된 배포판 목록 확인
wsl -l -v

# Ubuntu 24.04를 새 이름으로 하나 더 설치
wsl --install -d Ubuntu-24.04 --name openclaw02
```

- `--name`으로 이름을 다르게 주면 **같은 Ubuntu를 여러 개** 설치할 수 있다.
- 디스크 용량이 부족하면 설치가 안 되니 미리 확인한다.
- 강사 말로는 몇 달 전보다 설치 과정이 훨씬 쉬워졌다고 한다 (예전엔 단계마다 에러가 났음).

---

## 1. 실습 준비

- 23_5(커스텀 데이터셋 MNIST) 파일을 복사해서 **24번 파일**로 시작한다.
- import, 시드 고정, CUDA 설정은 그대로 쓰고 **데이터 부분부터** 바꾼다.

### 판다스 설치 (가상환경 확인 필수)
```bash
pip install pandas
```
- import에 노란 줄이 뜨면 설치가 안 된 것이다.
- 설치 전에 **터미널이 지금 쓰는 가상환경인지 꼭 확인**한다.

---

## 2. 데이터 불러오기와 확인

```python
import pandas as pd
import numpy as np

path = './_data/netflix/'
train_csv = pd.read_csv(path + 'train.csv')
test_csv  = pd.read_csv(path + 'test.csv')

print(train_csv)            # (967, 6)
print(train_csv.info())     # 결측치 확인
print(train_csv.describe()) # 평균, 분위수, 최솟값·최댓값
```

### 데이터 구조

| 컬럼 | 의미 |
|---|---|
| `Date` | 날짜 (0번 컬럼) |
| `Open` | 시가 |
| `High` | 고가 |
| `Low` | 저가 |
| `Volume` | 거래량 |
| `Close` | 종가 ← **예측 대상 (y)** |

- `info()`: 967개 모두 non-null → **결측치 없음**
- `describe()`: 특별한 이상치는 없어 보임 → 바로 모델링 가능

> 📌 토치로 코드를 짜더라도 데이터는 결국 **판다스로 불러와서** 가공한다.

---

## 3. 판다스 → 넘파이 → 토치

### 판다스 자료형 복습
| 형태 | 판다스 자료형 |
|---|---|
| 행렬 (2차원) | **DataFrame** |
| 벡터 (1차원) | **Series** |

### PyTorch는 판다스를 직접 받지 못한다
```python
x = train_csv.iloc[:, 1:4].to_numpy().astype(np.float32)
```

해석:
- `iloc[:, 1:4]` → 모든 행, **1~3번 컬럼** (Open, High, Low). `iloc`은 위치(integer location) 기반 인덱싱이다.
- `.to_numpy()` → DataFrame을 **넘파이 배열로** (`.values`도 같은 기능)
- `.astype(np.float32)` → 토치는 보통 **float32로 연산**하므로 맞춰준다

> 이 시점의 X는 **넘파이**다 (판다스도, 토치 텐서도 아님).

---

## 4. MinMax 스케일링 직접 구현

주가는 값의 범위가 크므로 스케일링을 한다. 이번에는 scikit-learn 없이 **공식으로 직접** 한다.

> **MinMax 공식: (x − 최솟값) / (최댓값 − 최솟값)**
> MNIST에서 `/255.`만 했던 이유: 최솟값 0, 최댓값 255이기 때문.

```python
x = (x - np.min(x, axis=0)) / \
    (np.max(x, axis=0) - np.min(x, axis=0))
```

- `axis=0` → **컬럼(열)별로** 최솟값·최댓값을 구한다
- 줄이 길어지면 `\`(백슬래시)로 줄을 바꿀 수 있다

> ⚠️ 원래는 **train / test를 먼저 나누고, train 기준으로만 스케일링**해야 한다 (데이터 누수 방지).
> 수업에서는 시간 관계상 train 데이터 하나로만 진행했다.

### y (종가)
```python
y = train_csv.iloc[:, -1].to_numpy().astype(np.float32)   # 마지막 컬럼 Close
```
- `iloc[:, -1]`처럼 **컬럼 하나만** 고르면 Series(1차원)가 된다.

---

## 5. ⭐ 시계열 자르기: 길이 계산

### timesteps로 자르면 몇 개가 나오나?

데이터 5개를 timesteps 3으로 자르는 예:

```
데이터: [1, 2, 3, 4, 5]

x               y
[1, 2, 3]   →   4
[2, 3, 4]   →   5
```

| 상황 | 샘플 개수 |
|---|---|
| y 없이 x만 자를 때 | **N − timesteps + 1** (5 − 3 + 1 = 3개) |
| 다음 값을 y로 쓸 때 | **N − timesteps** (5 − 3 = 2개) ← 오늘 방식 |

- 오늘 데이터: 967개, timesteps 30 → **937개 샘플**
- 결과 shape: X `(937, 30, 3)`, y `(937,)`

---

## 6. ⭐ 시계열 커스텀 데이터셋

```python
import torch
from torch.utils.data import Dataset, DataLoader

class CustomDataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.df = df
        # X: Open, High, Low → float32 넘파이
        self.x = df.iloc[:, 1:4].to_numpy().astype(np.float32)
        # MinMax 스케일링
        self.x = (self.x - np.min(self.x, axis=0)) / \
                 (np.max(self.x, axis=0) - np.min(self.x, axis=0))
        # y: Close
        self.y = df.iloc[:, -1].to_numpy().astype(np.float32)
        self.timesteps = timesteps

    def __len__(self):
        return len(self.x) - self.timesteps     # 967 - 30 = 937

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]  # 30일치 (30, 3)
        y = self.y[idx + self.timesteps]        # 바로 다음 날 종가
        return torch.tensor(x), torch.tensor(y)

train_set = CustomDataset(train_csv, timesteps=30)
train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
```

### `__getitem__` 인덱스 해석

| idx | x (입력 30일) | y (정답) |
|---|---|---|
| 0 | 0 ~ 29번째 | 30번째 |
| 1 | 1 ~ 30번째 | 31번째 |
| … | … | … |
| 936 | 936 ~ 965번째 | 966번째 (마지막) |

- 슬라이싱 `[idx : idx + 30]`은 끝 인덱스를 포함하지 않으므로 **30개**가 나온다.
- `__len__`을 `len - timesteps`로 둬야 마지막 idx에서도 `y[idx + 30]`이 범위를 벗어나지 않는다.

### ⚠️ 수업 중 막힌 부분: 반환값은 텐서로
- `__getitem__`에서 넘파이를 그대로 반환하면 원하는 형태로 나오지 않아 문제가 생겼다.
- **X, Y를 텐서로 바꿔서 return**해주면 해결된다.

> 📌 커스텀 데이터셋 문법 정리 (10일차 복습)
> - `__init__`: 데이터 정리 (받기, 전처리)
> - `__len__`: 데이터 전체 개수
> - `__getitem__`: 한 번에 반환할 (x, y)

### 배치 확인
```python
for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
    print(batch_idx, x_batch.shape, y_batch.shape)
    break
# 0 torch.Size([32, 30, 3]) torch.Size([32])
```

- `(batch_size, timesteps, input_dim)` = `(32, 30, 3)` → **RNN/LSTM 입력 형태 그대로**

---

## 7. LSTM 모델 연결

8일차 LSTM 코드(#2 모델 부분)를 그대로 가져와서 **입력 크기만** 바꾼다.

```python
import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=3,        # ★ feature 3개 (Open, High, Low)
            hidden_size=64,
            batch_first=True,
        )
        self.fc1 = nn.Linear(64, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _ = self.lstm(x)      # (N, 30, 64), hidden state는 사용 안 함
        x = x[:, -1, :]          # 마지막 타임스텝만 → (N, 64)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)          # 회귀 → 활성화 없음
        return x

model = LSTM().to(DEVICE)

from torchinfo import summary
summary(model, (10, 30, 3))      # 배치 크기는 아무 숫자나 OK
```

- `input_size`는 데이터 shape의 **마지막 차원(3)** 이다.
- timesteps(30)는 명시하지 않는다. 데이터에 맞춰 자동으로 처리된다.
- `x, _`의 `_`(hidden state): 따로 풀어서 쓸 수도 있지만 지금 수준에서 성능이 크게 좋아지지 않고, Keras에서도 기본적으로 쓰지 않는다.

> y가 `(32,)`이므로 학습할 때는 `y_batch.unsqueeze(1)` 또는 데이터셋에서 `.view(-1, 1)`로 **2차원**을 맞춰 줘야 MSELoss에서 shape 경고가 나지 않는다.

이후 train / evaluate 코드는 앞에서 만든 것을 그대로 쓰면 된다.

---

## 8. 더 좋은 코드로 바꾸려면

지금 코드는 `__getitem__`에서 **매번 슬라이싱 + 텐서 변환**을 한다. 10일차에 배운 대로 **`__init__`에서 미리 다 끝내두는 것**이 더 효율적이다.

```python
class CustomDataset(Dataset):
    def __init__(self, df, timesteps=30):
        x = df.iloc[:, 1:4].to_numpy().astype(np.float32)
        x = (x - x.min(axis=0)) / (x.max(axis=0) - x.min(axis=0))
        y = df.iloc[:, -1].to_numpy().astype(np.float32)

        # ★ 시계열 자르기도 __init__에서 한 번에
        xs = np.array([x[i:i + timesteps] for i in range(len(x) - timesteps)])
        ys = y[timesteps:]

        self.x = torch.tensor(xs)                 # (937, 30, 3)
        self.y = torch.tensor(ys).view(-1, 1)     # (937, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]           # 잘라서 던지기만
```

---

## 9. 오늘 정리

```
CSV
 ↓ pd.read_csv → info / describe 확인
 ↓ iloc로 X(Open, High, Low), y(Close) 선택
 ↓ to_numpy().astype(np.float32)
 ↓ MinMax 스케일링 (axis=0)
 ↓ 시계열 split (timesteps=30)
CustomDataset (__init__ / __len__ / __getitem__)
 ↓
DataLoader(batch_size=32, shuffle=True)  →  (32, 30, 3)
 ↓
LSTM(input_size=3, hidden_size=64, batch_first=True) → Linear → 회귀 출력
```

- 커스텀 데이터셋이 하는 일 = **X·Y 합치기 + 전처리 + split**
- DataLoader가 하는 일 = **배치 나누기**
- 처음 보면 복잡하지만, **틀을 한 번 잡아두면 그대로 재활용**할 수 있다.
- 코드는 앞 시간 내용 위에 계속 쌓이므로, 이해가 안 되면 **앞 코드부터 다시** 보자.

---

## 부록. 과정 마무리 안내

- 정규 수업은 오늘로 끝.
- 실습 PC는 포맷을 안 할 수도 있으니 **중요한 데이터는 백업**하고, **브라우저 로그인, 개인정보는 전부 삭제**한다.
- 마지막으로 첫날 봤던 테스트를 다시 풀어 본다.
