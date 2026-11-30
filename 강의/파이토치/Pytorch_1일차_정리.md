# PyTorch 1일차 정리

> 수업 녹취 기반 정리 (2026-11-30)
> 주제: **WSL + Miniconda + PyTorch(GPU) 환경 구축 → VS Code 연결 → 텐서 기초 → 선형회귀 학습 루프(train 함수)**
> 환경: **torch 2.15.0 (+cu132) / Python 3.11**

---

## 0. 오늘의 흐름 한눈에 보기

```
WSL(Ubuntu 24.04) 설치 → apt update/upgrade → Miniconda 설치
→ conda 가상환경 생성 → pip로 torch 설치 → GPU 인식 확인
→ VS Code(WSL) 연결 → 텐서/디바이스 → nn.Linear 모델 → train 함수로 100 epoch 학습
```

- 예전에는 CUDA / cuDNN 버전을 하나하나 맞추느라 고생했지만, **요즘은 pytorch.org의 설치 명령 한 줄로 거의 해결**된다.
- pytorch.org → 메인 페이지 아래 **Install PyTorch** → Stable / OS / Package(pip) / Compute Platform(CUDA 버전) 선택 → 나오는 명령어 복사.
- 수업 방침: 일단 **최신(Stable) 버전**으로 설치하고, 오류가 나면 그때 해결한다.

---

## 1. WSL 설치 (Windows PowerShell)

```powershell
# 배포판 + 이름 지정해서 설치 (이름은 날짜 기반으로: Torch2611)
wsl --install -d Ubuntu-24.04 --name Torch2611
```

- WSL 이름: `Torch2611` / 리눅스 사용자 이름: `torch01`
- 가상환경·WSL 이름은 **나중에 헷갈리지 않게** 의미 있는 이름(날짜·버전)으로 짓기.

### nvidia-smi로 GPU 확인

```bash
cd ~
nvidia-smi
```

- WSL 안에서 `nvidia-smi`가 동작하면 **WSL에 별도 NVIDIA 드라이버를 설치할 필요 없음** (Windows 드라이버를 공유).

### 리눅스 서버 설치 직후 무조건 하는 것

```bash
sudo apt update          # 패키지 목록 갱신
sudo apt upgrade -y      # 실제 업그레이드 (-y: 모든 질문에 yes)
```

---

## 2. CUDA 버전 표기 — 헷갈리기 쉬운 부분 ⭐

| 확인 방법 | 의미 |
|---|---|
| `nvidia-smi` 우측 상단 `CUDA Version` | **드라이버가 지원 가능한 최대 CUDA 버전** (설치된 버전 아님!) |
| `nvcc -V` | 실제로 설치된 **CUDA Toolkit(컴파일러)** 버전 |
| `torch.version.cuda` | **PyTorch가 빌드될 때 사용한 CUDA 버전** (pip wheel 안에 런타임이 포함됨) |

- Windows에서 예전에 CUDA 11.2 + cuDNN을 직접 덮어써서 어렵게 설치했던 것과 달리, WSL+pip 설치는 **PyTorch가 필요한 CUDA 런타임을 자동으로 같이 끌어옴.**
- 그래서 세 숫자가 서로 달라도 **`torch.cuda.is_available()`이 True면 정상**.
- `torch.__version__` 이 `2.15.0+cu132` 처럼 나오면 → `+cu132` = **CUDA 13.2용으로 빌드된 torch**라는 뜻.

### ⚠️ 오늘 생긴 오류: nvidia-cuda-toolkit 충돌

```bash
nvcc -V                            # → command not found, 설치 안내가 나옴
sudo apt install nvidia-cuda-toolkit   # nvcc를 보려고 설치했음
```

- `nvcc -V`를 보기 위해 toolkit을 **수동 설치했더니**, PyTorch가 자동으로 받아온 CUDA 라이브러리와 **충돌**이 발생.
- 결론: **PyTorch만 쓸 거라면 `nvidia-cuda-toolkit`은 설치할 필요 없다.** (설치 시간도 오래 걸림)
- 문제가 생기면 → 해당 패키지 제거하거나, 가상환경/WSL을 새로 만드는 게 빠르다.

---

## 3. Miniconda 설치

miniconda 사이트 → Linux installer 항목의 명령어 사용

```bash
# 1) 설치 파일 다운로드 (wget)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# 2) 실행 (.sh = 리눅스의 설치파일, 윈도우의 .exe 같은 것)
bash Miniconda3-latest-Linux-x86_64.sh
#   → Enter(라이선스) → yes → Enter(설치 경로) → yes(초기화)

# 3) 환경변수 즉시 반영 (설치 후 인식이 한 박자 늦을 때 항상!)
source ~/.bashrc
```

- `source` = 방금 바꾼 환경 설정을 **강제로 다시 읽어 실행**. 설치 후 명령이 안 먹히면 일단 이것부터.
- 프롬프트 앞에 `(base)`가 붙으면 conda base 환경 진입 성공.

```bash
python --version        # 파이썬 확인
conda --version         # 옵션 풀네임은 --(빼기 두 개), 단축은 -(빼기 하나)
conda env list          # 가상환경 목록 (지금은 base만 있음)
```

### conda 이용약관(ToS) 오류

가상환경 생성 시 ToS 관련 에러가 나면:

```bash
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```

---

## 4. 가상환경 생성 & PyTorch 설치

```bash
# 가상환경 생성 (PyTorch는 Python 3.10 이상 요구 → 3.11 사용)
conda create -n torch215 python=3.11 -y

# 리눅스(WSL)에서는 반드시 source / conda 키워드까지 쳐서 활성화
conda activate torch215

ls -a                    # 리눅스의 ls = 윈도우의 dir
mkdir -p ~/study/torch   # 작업 폴더 생성

# pytorch.org에서 Linux + pip 선택 시 나오는 명령
pip3 install torch torchvision
```

> 설치 순서 요약: **WSL → Miniconda → 가상환경 → torch → VS Code 연결** (참 쉽죠?)

---

## 5. 설치 확인 코드 ⭐

```python
import torch

print(torch.__version__)                  # 예: 2.15.0+cu132
print(torch.cuda.is_available())          # True면 GPU 사용 가능 (가장 중요!)
print(torch.cuda.device_count())          # GPU 개수 (4장이면 4)
print(torch.cuda.current_device())        # 현재 GPU 번호 (0부터 시작)
print(torch.cuda.get_device_name(0))      # 예: NVIDIA GeForce RTX 4060 Laptop GPU
print(torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")
print(torch.version.cuda)                 # torch가 사용하는 CUDA 버전
```

- GPU 번호는 **0번부터**. 4장이면 `0, 1, 2, 3`.
- 새 컴퓨터에서 이 코드 하나 돌려보면 GPU를 제대로 쓸 수 있는지 바로 확인 가능.

---

## 6. VS Code ↔ WSL 연결

1. VS Code 왼쪽 아래 `><` 원격 버튼 → **Connect to WSL** → `Torch2611` 선택
2. **폴더 열기** → `~/study/torch`
3. 하단에 **제한 모드(Restricted Mode)** 가 뜨면 → 클릭 → "신뢰" 선택
4. 확장(Extensions)에서 **Python 확장을 WSL 쪽에 설치** (Windows에 깔려 있어도 WSL엔 따로 필요)
5. 오른쪽 아래 인터프리터 선택 → `torch215` 가상환경 선택
   - base 상태에서 `import torch` 하면 당연히 에러 (torch는 가상환경에만 설치됨)
6. `Ctrl + F5`로 실행

### 파일 주고받기

```bash
explorer.exe .      # 현재 WSL 폴더를 Windows 탐색기로 열기 (점까지 꼭!)
```

- VS Code 탐색기에서 우클릭 → 다운로드도 가능.
- 실제 회사 **리눅스 서버**에서는 `explorer.exe`가 없음 → **FileZilla 같은 FTP/SFTP** 도구 사용.

> 💡 참고: TensorFlow 2.11 이후로는 **Windows 네이티브에서 GPU를 지원하지 않음** → GPU 쓰려면 WSL 사용. PyTorch도 같은 WSL 방식으로 쓰면 된다.

---

## 7. 텐서(Tensor) 기초

PyTorch도 TensorFlow처럼 **텐서(다차원 행렬) 연산**이 기본.

```python
import torch

a = torch.tensor([1., 2., 3.])   # 뒤의 점(.) → float 자료형
b = torch.tensor([4., 5., 6.])
c = a + b
print(c, c.device)               # device: cpu  ← 기본값은 CPU!
```

- `[1, 2, 3]`처럼 **대괄호 하나 = 벡터** (shape `(3,)`). "몇 행 몇 열?"이라고 물으면 틀린 질문 — 행렬이 아님.
- TensorFlow는 GPU 버전만 깔면 자동으로 GPU를 썼지만, **PyTorch는 기본이 CPU.** 직접 GPU로 보내야 함.

### GPU로 보내기: `.cuda()` / `.to(device)`

```python
a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()
c = a + b
print(c)    # tensor([5., 7., 9.], device='cuda:0')  ← 결과도 자동으로 cuda
```

- 비유: "창원시"라고 부르면 CPU, "창원시**.cuda**"라고 부르면 GPU 연산을 한다.
- `cuda:0` = 0번째 GPU.

### 표준 패턴: device 변수 ⭐

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = x.to(device)
model = model.to(device)
```

### 2.x 버전 방식: 기본 디바이스 지정

```python
torch.set_default_device(device)   # 이 줄 아래로 생성되는 텐서는 전부 GPU
```

- 편하지만 **회사 코드는 대부분 1.x 스타일(`.cuda()` / `.to(device)`)** → 수업은 **1.x 문법으로 진행**.
- 항상 문제는 **버전**. 옛날 방식부터 알아야 실무 코드를 읽을 수 있다.

---

## 8. 선형회귀 전체 흐름 (TensorFlow ↔ PyTorch 비교)

TensorFlow에서 배운 4단계를 그대로 PyTorch로 번역한다.

```
#1 데이터  →  #2 모델 구성  →  #3 컴파일·훈련  →  #4 평가·예측
```

### #1 데이터: NumPy → Torch Tensor, 벡터 → 행렬

PyTorch 모델에는 **NumPy 그대로 못 넣음 → 텐서로 변환**, 그리고 **벡터가 아닌 행렬 형태**로 넣어야 함.

```python
import numpy as np

x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

# 옛날 방식
x = torch.FloatTensor(x)
print(x, x.shape, x.size())      # torch.Size([3])  ← shape == size()

# 벡터(3,) → 행렬(3,1)
x = torch.FloatTensor(x).unsqueeze(1)
print(x.shape)                   # torch.Size([3, 1])

# 요즘 방식 (함수 형태, dtype 지정)
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(device)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(device)
```

| 함수 | 특징 |
|---|---|
| `reshape(3, 1)` | 전체 shape를 **알고 있어야** 지정 가능 |
| `unsqueeze(dim)` | 원하는 위치에 **크기 1인 차원을 하나 추가**. 나머지 shape 몰라도 됨 |

- `unsqueeze(0)` → `(1, 3)`, `unsqueeze(1)` → `(3, 1)`
- PyTorch 코드에서는 `unsqueeze`를 매우 많이 씀.

### #2 모델 구성

```python
import torch.nn as nn

model = nn.Linear(1, 1).to(device)   # 입력 1개 → 출력 1개
```

| TensorFlow (Keras) | PyTorch |
|---|---|
| `Dense(1, input_dim=1)` | `nn.Linear(1, 1)` |
| **(출력, 입력)** 순서 | **(입력, 출력)** 순서 ⚠️ 헷갈리지 말 것 |

- `nn.Linear(in, out)`의 숫자 = 각각 **x의 열(feature) 개수, y의 열 개수**. 데이터가 `(3,1)`이므로 `(1, 1)`.
- `y = wx + b` 한 줄짜리 모델.

### #3 컴파일 → loss와 optimizer 정의

```python
import torch.optim as optim

criterion = nn.MSELoss()                              # loss = 'mse'
optimizer = optim.SGD(model.parameters(), lr=0.01)    # 또는 optim.Adam(...)
```

- PyTorch 쪽에서는 loss 함수를 관례적으로 **`criterion`** 이라는 이름으로 많이 씀.
- `model.parameters()` = 모델의 가중치(w)와 편향(b)을 옵티마이저에 넘겨줌.

### #3 훈련 → `train` 함수 직접 작성 ⭐⭐ (순서대로 외우기!)

Keras의 `model.fit()`이 해주던 **순전파 + 역전파**를 직접 함수로 만든다.

```python
def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()              # ① 기울기 초기화
    hypothesis = model(x)              # ② 순전파: y_pred = wx + b
    loss = criterion(hypothesis, y)    # ③ loss 계산 (MSE)
    loss.backward()                    # ④ 역전파: 기울기(gradient) 계산
    optimizer.step()                   # ⑤ 가중치 갱신
    return loss.item()                 # loss 값만 숫자로 꺼내기

epochs = 100
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print(f'epoch: {epoch}, loss: {loss}')
```

#### 단계별 의미

| 단계 | 코드 | 의미 |
|---|---|---|
| ① | `optimizer.zero_grad()` | 기울기 초기화 (자세한 설명은 다음 시간. 일단 외우기) |
| ② | `hypothesis = model(x)` | **순전파**. hypothesis(가설) = **y_pred(예측값)** |
| ③ | `criterion(hypothesis, y)` | 예측값과 실제값 비교 → MSE = Σ(y − ŷ)² / n |
| ④ | `loss.backward()` | **역전파 — 기울기(∂loss/∂w)까지만 계산** |
| ⑤ | `optimizer.step()` | **실제 가중치 갱신**: w = w − lr × 기울기 |

- ②~③ = 순전파, ④~⑤ = 역전파. 함수 한 번 실행 = **1 epoch**.
- `.item()`: 그냥 `loss`를 출력하면 `tensor(0.123, device='cuda:0', grad_fn=...)` 처럼 붙어 나옴 → **숫자만 깔끔하게** 꺼낼 때 사용.
- 반복문 안의 print = Keras의 `verbose=1`처럼 loss 갱신 과정을 보는 것.

#### 용어 정리 ⚠️ 가중치 ≠ 기울기

| 용어 | 정의 |
|---|---|
| **가중치(weight, w)** | 모델이 학습하는 파라미터 그 자체 |
| **기울기(gradient)** | **loss를 weight로 미분한 값** (∂loss/∂w). 경사하강법의 "경사" |
| **hypothesis** | 모델의 출력 = 예측값(y_pred). 예전 코드들이 이 용어를 많이 씀 |

> `backward()`는 기울기 **계산까지만**, 실제 가중치 **갱신은 `step()`** — 이 구분이 핵심.

---

## 9. 오늘 전체 코드

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# 0. 디바이스
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch:', torch.__version__, '| device:', device)

# 1. 데이터
x = np.array([1, 2, 3])
y = np.array([1, 2, 3])
x = torch.tensor(x, dtype=torch.float32).unsqueeze(1).to(device)   # (3,1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(device)   # (3,1)

# 2. 모델
model = nn.Linear(1, 1).to(device)

# 3. 컴파일
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 3. 훈련
def train(model, criterion, optimizer, x, y):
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

# 4. 평가·예측 → 다음 시간
```

---

## 10. 다음 시간 예고

- **#4 평가·예측** 부분 코드 작성 (약 2시간 분량)
- `zero_grad()`가 왜 필요한지 설명
- **역전파 손계산** → 손으로 계산한 걸 다시 코드로 구현
- 숙제: **`train` 함수 순서(zero_grad → 순전파 → loss → backward → step) 달달 외우기**

---

## ✅ 핵심 체크리스트

- [ ] `nvidia-smi`의 CUDA Version은 "설치된 버전"이 아니라 "지원 가능한 최대 버전"
- [ ] PyTorch pip 설치는 CUDA 런타임을 자체 포함 → `nvidia-cuda-toolkit` 별도 설치 불필요(충돌 위험)
- [ ] 설치 후 명령이 안 먹으면 `source ~/.bashrc`
- [ ] `torch.cuda.is_available()` == True 확인
- [ ] PyTorch 기본 디바이스는 CPU → `.to(device)` / `.cuda()`
- [ ] 모델 입력은 NumPy ❌ → 텐서 + 행렬 형태(`unsqueeze`)
- [ ] `nn.Linear(입력, 출력)` ↔ Keras `Dense(출력, input_dim=입력)`
- [ ] `backward()` = 기울기 계산 / `step()` = 가중치 갱신
- [ ] `loss.item()`으로 숫자만 꺼내기
