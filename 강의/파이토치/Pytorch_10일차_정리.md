# PyTorch 10일차 정리

> 주제: **커스텀 데이터셋(Custom Dataset) 만들기** → MNIST에 적용
>
> 오늘의 핵심
> 1. 실무 PyTorch 코드는 `TensorDataset`보다 **직접 만든 `MyDataset` 클래스**가 훨씬 많다
> 2. 커스텀 데이터셋에는 **`__init__`, `__len__`, `__getitem__`** 세 개만 있으면 된다
> 3. `__len__`, `__getitem__`은 **PyTorch 문법이 아니라 파이썬 기본 문법**이다
> 4. 텐서 변환은 `__getitem__`이 아니라 **`__init__`에서 한 번만** 한다

---

## 1. 복습: 지금까지의 데이터 준비 흐름

| 순서 | 할 일 | 도구 |
|---|---|---|
| ① | 토치 텐서로 바꾼다 | `torch.tensor(...)` |
| ② | X와 Y를 합친다 | `TensorDataset` → **오늘은 커스텀 `Dataset`으로** |
| ③ | 배치를 나눈다 | `DataLoader` |

- 오늘 바꾸는 건 **②번**뿐이다. `DataLoader`는 그대로 쓴다.
- 실무 코드를 보면 `MyDataset`, `CustomDataset` 같은 클래스가 갑자기 나오는데, 오늘 배우는 게 바로 그것이다.

---

## 2. ⭐ 커스텀 데이터셋 기본형 (22_1)

```python
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):            # torch의 Dataset을 상속
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
        self.y = [0, 1, 0, 1, 0]

    def __len__(self):                # 전체 데이터 개수
        return len(self.x)

    def __getitem__(self, idx):       # idx번째 데이터 하나를 (x, y)로 반환
        return self.x[idx], self.y[idx]

dataset = MyDataset()                 # 인스턴스 생성 → __init__ 실행
loader = DataLoader(dataset, batch_size=2, shuffle=True)

for batch_idx, (x_batch, y_batch) in enumerate(loader):
    print(f'{batch_idx}번째 배치')
    print('x :', x_batch)
    print('y :', y_batch)
```

### 세 메서드의 역할

| 메서드 | 언제 실행되나 | 하는 일 |
|---|---|---|
| `__init__` | **인스턴스를 만들 때** 바로 | 데이터를 받아서 `self.x`, `self.y`에 저장 (가장 중요한 부분) |
| `__len__` | DataLoader가 호출 | "전체 데이터가 몇 개인지" 알려줌 → `len(dataset)` |
| `__getitem__` | DataLoader가 호출 | "idx번째 데이터는 이런 형태다" 알려줌 → `dataset[idx]` |

- 클래스 안에 있는 함수는 **메서드(method)** 라고 부른다.
- `__len__`, `__getitem__`을 주석 처리하고 실행하면 에러가 난다 → **DataLoader가 데이터를 꺼내려면 반드시 필요**하다.

### 💡 언더바 두 개(`__xxx__`)는 파이썬 문법
- `__len__`, `__getitem__`은 Dataset 클래스가 만든 게 아니라 **파이썬 기본 문법(매직 메서드)** 이다.
  - `len(obj)` → 내부적으로 `obj.__len__()` 호출
  - `obj[0]` → 내부적으로 `obj.__getitem__(0)` 호출

```python
print(dataset[1])        # __getitem__(1) → ([2.0], 1)
print(len(dataset))      # __len__()      → 5
print(dataset.__len__()) # 위와 동일
```

> 📌 "PyTorch 코드에서 갑자기 나온 `__len__`, `__getitem__`이 뭐지?" 하고 찾는 사람은 **파이썬 공부가 부족한 것**이다.

### `__getitem__`의 인자 이름은 자유
```python
def __getitem__(self, index):     # idx, index, i 무엇이든 OK
    return self.x[index], self.y[index]
```
- X와 Y가 **같은 인덱스**로 꺼내지기만 하면 된다.
- `__len__`에서 `len(self.x)`만 반환하는 이유: **X와 Y의 길이가 같기 때문**.

---

## 3. `enumerate`로 배치 번호까지 출력

```python
for batch_idx, (x_batch, y_batch) in enumerate(loader):
```

- `enumerate`를 쓰지 않으면 `for x_batch, y_batch in loader:` → 데이터만 나옴
- `enumerate`를 쓰면 **인덱스(몇 번째 배치인지)까지** 같이 나옴

### 몇 번 도는가?
- 전체 데이터 5개, `batch_size=2` → `2, 2, 1` → **3번**
- `shuffle=True`이므로 배치에 들어가는 순서는 섞인다.

---

## 4. TensorDataset과 결과는 같다 (22_2)

같은 데이터를 `TensorDataset`으로 만들어도 결과는 **동일**하다.

```python
import torch
from torch.utils.data import TensorDataset, DataLoader

x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([0, 1, 0, 1, 0])

dataset = TensorDataset(x, y)                       # MyDataset 대신
loader = DataLoader(dataset, batch_size=2, shuffle=True)
```

| | TensorDataset | 커스텀 Dataset |
|---|---|---|
| 결과 | 동일 | 동일 |
| 언제 쓰나 | 단순한 데이터 | **이미지, 시계열 등 복잡한 데이터** (파일 경로 읽기, 전처리 등이 필요할 때) |

> 둘 중 편한 걸 쓰면 된다. 다만 실무 코드에서 커스텀 데이터셋이 나와도 놀라지 말 것.
> "커스텀 데이터셋은 TensorDataset과 차이가 없고, `__len__`·`__getitem__`만 형식대로 써주면 된다."

---

## 5. 데이터를 밖에서 받도록 바꾸기 (22_3)

데이터를 클래스 안에 하드코딩하지 않고, **인스턴스를 만들 때 인자로 받는다.**

```python
x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

class MyDataset(Dataset):
    def __init__(self, x, y):         # ★ 받아들이는 인자는 __init__ 옆에
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

dataset = MyDataset(x, y)             # ★ 실제 데이터는 여기서 전달
```

- 클래스 정의는 "이렇게 하겠다"고 **준비만** 한 것이다 (함수 정의와 같음). 실제 실행은 인스턴스를 만들 때.

### ⚠️ 문제점: 리스트 그대로 반환하면?
- 출력 shape이 이상하게 나온다. X가 2차원 텐서로 안 묶이고 **벡터(리스트 묶음)** 처럼 나온다.
- 원인: 지금 `__getitem__`이 **리스트**를 반환하고 있기 때문 → **텐서로 던져줘야 한다.**

### 방법 A: `__getitem__`에서 텐서로 변환 (비효율)

```python
def __getitem__(self, idx):
    return torch.tensor(self.x[idx]), torch.tensor(self.y[idx])
```

- shape은 좋아지지만 **효율이 나쁘다.**
- `__getitem__`은 데이터를 꺼낼 때마다 호출된다 → 데이터가 20만 개면 **20만 번 텐서 변환**을 한다.
- 🍜 라면 20개를 한 번에 끓이는 것 vs 하나씩 20번 끓이는 것

---

## 6. ⭐ 텐서 변환은 `__init__`에서 한 번만 (22_4, 권장)

```python
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)            # ★ 한 번만 변환
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1) # 이진분류 → 2차원

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]    # 이미 텐서 → 잘라서 던지기만
```

- 이미 변환된 텐서를 **잘라서 보내기만** 하면 되므로 훨씬 빠르다.

### y는 문제 유형에 맞게

| 문제 유형 | y 처리 |
|---|---|
| 이진분류 (BCELoss) | `float32` + **2차원** → `.view(-1, 1)` 또는 `.unsqueeze(1)` |
| 다중분류 (CrossEntropyLoss) | `long` (int64) + **1차원 그대로** |

- 이 데이터(0/1)는 이진분류지만 **다중분류(클래스 2개)로 풀어도 된다.** 이진분류는 다중분류의 특수한 경우이기 때문. 그 경우 `dtype=torch.long`으로 두면 된다.
- PyTorch는 TensorFlow와 다르게 **회귀·이진분류의 y를 2차원으로** 잡아줘야 한다는 점을 기억하자.

### 결과
- 5개짜리 X와 Y를 받아서 **둘 다 2차원 텐서로 반환**하는 커스텀 데이터셋 완성.
- 이 형태를 만들어 두면 이진분류, 다중분류, 회귀 어떤 모델이든 **데이터 모양만 맞춰서** 바로 학습시킬 수 있다.

---

## 7. ⭐ MNIST에 커스텀 데이터셋 적용 (23_x)

### 배경
- 기존 MNIST 실습(16_2)은 torchvision 데이터를 **DataLoader에 바로** 넣었다 (이미 Dataset 형태로 구현돼 있음).
- 실무에서는 **X와 Y가 분리된 데이터**를 받는 경우가 훨씬 많다 → 분리된 X, Y를 **커스텀 데이터셋으로 합친다.**
- 그래서 X·Y가 분리된 버전(16_1)을 가져와서 커스텀 데이터셋으로 묶는다.

### 데이터 shape 맞추기

```python
print(x_train.size(), x_test.size())   # torch는 .size()도 많이 씀
# torch.Size([60000, 28, 28]) ...

# CNN 입력: (N, C, H, W) → 채널 차원 추가
x_train = x_train.unsqueeze(1)          # (60000, 1, 28, 28)
x_test  = x_test.unsqueeze(1)

# 다중분류 → y는 long
y_train = y_train.long()
y_test  = y_test.long()
```

- 정규화(`/255.`)는 앞에서 이미 해둔 상태.
- `reshape`도 되지만 채널 하나 추가하는 건 `unsqueeze(1)`가 편하다.

### 커스텀 데이터셋 + DataLoader

```python
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)              # X, Y 길이가 같으므로 X만

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

train_set = MyDataset(x_train, y_train)
test_set  = MyDataset(x_test, y_test)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=32, shuffle=False)
```

### 배치 확인

```python
for x_batch, y_batch in train_loader:
    print(x_batch.shape, x_batch.dtype)   # torch.Size([32, 1, 28, 28]) torch.float32
    print(y_batch.shape, y_batch.dtype)   # torch.Size([32]) torch.int64
    break
```

| | shape | dtype | 확인 |
|---|---|---|---|
| X 배치 | `(32, 1, 28, 28)` | `float32` | ✅ CNN 입력 형태 |
| Y 배치 | `(32,)` | `int64` (long) | ✅ 다중분류는 벡터 + long |

- 이 상태면 데이터는 이상 없음. 이후 **모델 부분만 DNN → CNN 코드로 바꿔 붙이면** 그대로 학습된다.
- 과제: 모델을 CNN으로 바꿔서 잘 돌아가는지 확인하기.

---

## 8. 오늘 정리

```
X, Y 분리된 데이터
      ↓  (전처리, shape·dtype 맞추기)
class MyDataset(Dataset):
    __init__    → 데이터 받기 + 텐서 변환은 여기서 한 번만
    __len__     → 전체 개수
    __getitem__ → idx번째 (x, y) 반환
      ↓
DataLoader(dataset, batch_size, shuffle)
      ↓
모델 학습 (train / evaluate 함수 그대로)
```

> 📌 커스텀 데이터셋 = TensorDataset과 차이 없음. `__len__`, `__getitem__`은 **DataLoader가 데이터를 받아가기 위한 형식**일 뿐이다.

---

## 부록 A. 수업 중 면접 후기 + 강사 조언

> 회사 이름은 녹취에서 정확히 들리지 않아 유형으로 적었다.

### 강사 조언
- **요즘 면접에서 추론(서빙)을 깊게 묻는 회사는 거의 없다.** 국내는 아직 **학습·모델링** 중심이고, 핵심은 **트랜스포머, 어텐션** 같은 기본 구조다.
- **퇴사 사유 답변의 좋고 나쁨**
  - 최악: 이유가 분명한 **자발적 퇴사** (반드시 사유를 캐묻는다)
  - 나쁨: 능력 부족으로 잘린 경우
  - **가장 좋음: 회사가 인수·정리되는 등 어쩔 수 없이 나온 경우**
- **통근 거리가 멀다는 지적을 받으면**: "합격하면 근처로 이사하겠습니다", 혹은 거꾸로 "주거 지원이 되나요?"라고 물어본다.
- 지원한 회사 수, 면접 결과를 계속 기록하고, 자신감을 잃고 희망 연봉을 너무 낮게 부르지 않는다.

### 면접 후기

| 회사 유형 | 주요 질문 | 포인트 |
|---|---|---|
| **NPU 보유 AI 기업** (대면 2:1) | 통근 시간, 현재 교육 과정 / NPU 사용 경험, 몇 장 썼나 / NPU에 어떤 모델을 올렸나, 몇 B 모델인가, 양자화와 VRAM 사용량 / POC 프로젝트 전체 구조 / 비전 데이터 확보 방법, 다른 비전 모델 검토 여부 / **합성 데이터와 실제 데이터의 차이를 어떤 기준으로 판단하나** / 데이터 생성기를 AI로 만들었나 직접 구현했나 / 데이터를 얼마나 생성했나 / **과적합 판단 방법** / LoRA / 팀 업무와 개인 업무 우선순위, 야근·주말 근무 / 희망 연봉 | 회사도 NPU를 쓰려 했지만 한계가 많아 지금은 GPU만 사용 중. 공식 지원 버전보다 높은 모델을 비슷한 구조로 컴파일해서 올렸다고 하자 면접관들이 큰 관심을 보임. 희망 연봉 4천에 다소 의아해하는 반응 |
| **AI 중심으로 일하는 개발사** | 경력 공백, 이전 회사 프로젝트 규모와 본인 역할 / 현재 팀 프로젝트에서의 역할 / **모델 학습부터 추론, 결과 출력까지 AI 엔진 전 과정을 혼자 할 수 있나** / **스트레스 테스트, 실서비스 테스트 경험** / AI 중심 작업 방식에 동의하나 / 프론트엔드와 백엔드 중 강점 / 입사 가능 시기, 맥 사용 여부, 영어 실력 / 게임을 좋아하나, 게임 개발 생각은 / 성격, 흡연 여부 / 희망 연봉 | 통근 1시간 반 → 이사 가능 여부 질문. 희망 연봉 3,200 |
| **보안(화이트해커) 솔루션 회사, 대전** | 자기소개, 지원 동기, 회사를 찾아봤나 / 화이트해커가 만든 알고리즘을 **상품화**하는 업무 / 학업 중퇴 계기, 긴 공백기, 이전 직장 퇴사 사유 / 개발자로 전향한 계기 / 일머리 수준 / AI 활용 개인 프로젝트 / **랜섬웨어에 강한 시스템을 웹부터 백엔드까지 어떻게 설계하겠나** / 기능 개발과 아키텍처 설계 중 무엇을 먼저 생각하나 | 1시간 만에 불합격 통보. 보안 아키텍처 질문에 충분히 답하지 못한 게 원인으로 보임 |
| **설비·데이터 분석 회사** | 다뤄본 설비 데이터 규모 / **왜 LightGBM을 썼나** (CNN 등도 써봤지만 LightGBM이 제일 좋았음) / 시계열에 어떤 모델을 썼나 (RNN, 트랜스포머 비교 후 트랜스포머 + LightGBM 앙상블) / 이전 회사 퇴사 이유 (인수 후 사업 정리) / 논문 적용 경험 (트랜스포머 셀프 어텐션) | 퇴사 사유가 "회사 사정"이라 가장 좋은 유형 |

### 이번 후기에서 나온 기술 질문 (답변 준비용)

| 질문 | 답변 방향 |
|---|---|
| 합성 데이터와 실제 데이터의 차이는 어떻게 판단하나? | 실제 물리 현상을 반영한 수식·논문 근거로 생성, 공개 데이터와 분포 비교, 기업에서 일부라도 실제 데이터를 받아 검증 |
| 과적합은 어떻게 판단했나? | train loss와 validation loss가 **함께 비슷한 수준으로 내려가는지** 확인. val loss만 다시 오르면 과적합 |
| NPU에 올린 모델과 VRAM 사용량은? | 모델 크기(B), 양자화 방식(INT8 등)에 따른 메모리 사용량을 수치로 정리해 둘 것 |
| AI 엔진 전 과정을 혼자 할 수 있나? | 데이터 준비 → 학습 → 평가 → 서빙(API) → 결과 출력까지 내가 한 부분을 프로젝트 기준으로 |
| 스트레스 테스트는? | 동시 요청 수를 늘려가며 TPS, 지연시간 측정 (워커 1·2·4·8 실험 경험 활용) |
| 랜섬웨어에 강한 아키텍처는? | 망 분리, 최소 권한, 백업(오프라인·불변 백업), 접근 제어·인증, 로깅·모니터링, 패치 관리 등 계층별로 |
| 왜 이 모델(LightGBM 등)을 골랐나? | 후보 모델 비교 실험 결과와 선택 근거(성능, 속도, 데이터 특성) |

---

## 부록 B. 팀 프로젝트 최종 발표 사례 (용접 공정 AI 관제 POC)

ML·LLM 파이프라인 구성이 잘 정리된 발표라 구조를 참고용으로 남긴다.

**문제 정의**
- 차체 용접(저항 점용접)은 품질(너깃)이 겉으로 보이지 않는다.
- 설비는 서서히 열화되고, 작업자 숙련도에 따라 대응 수준이 다르다.
- 페르소나 2개: 숙련 기술자(일을 덜어주기) / 신입 기술자(어떤 매뉴얼을 봐야 하는지 추천)

**전체 구조**
```
Unity 디지털 트윈 공정 → 타점마다 샷 데이터 발행
    → FastAPI 백엔드에서 3가지 ML 모델로 추론
    → LLM이 결과를 읽고 RAG로 매뉴얼·대응 방안 추천
    → 사람이 검토 후 정비 지시 → 판단 기록·버전 관리
```

| 구성 요소 | 내용 |
|---|---|
| 합성 데이터 | 기업 데이터는 대외비 → 물리 모델 기반 **데이터 생성기** 직접 구현 (조건 샘플링 → 시계열 생성 → 열화·결함 주입 → 라벨 분리). 약 100만 건 생성, 검증 테스트 통과 |
| 타점 품질 모델 | 파형 피처 → **LightGBM** + 파형 자체를 짧은 시계열로 → **1D CNN**, 두 결과를 50:50 **앙상블**. F1 약 0.977 |
| 설비 수명 모델 | 일정 타점 이내 고장 위험 예측. LightGBM + 트랜스포머 앙상블, PR-AUC로 평가 |
| 비전 결함 모델 | **ResNet 특징 + KNN**으로 학습 분포 밖(OOD) 이미지를 먼저 걸러낸 뒤 결함 분류 |
| LLM (NPU) | 공정 데이터, 매뉴얼은 내부 자산이라 **외부 API 대신 사내 NPU**에서 추론 (유출 방지, 전력 효율) |
| RAG | 제목·문단·표 단위 청킹 → 임베딩 → **근거 포함 지식카드** 생성 → 사람이 확정 |
| 가드레일 | 원인을 단정하지 않고, **실행 여부는 작업자가 직접 결정**하도록 설계 |

> 💡 발표 팁(강사): AI로 만든 PPT는 티가 나면 싫어하는 사람이 많다. 키워드는 그대로 두고 "사람이 만든 것처럼" 다시 디자인하라.
