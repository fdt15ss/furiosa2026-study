# LLM 25일차 정리 — YOLO 논문 발표 & NPU 활용 발표

> 녹취 기반 정리입니다. 음성 인식 오류로 깨진 용어는 바로잡았습니다(예: 룰루/롤로 → **YOLO**, 남다 → **λ(람다)**, 시내도 → **Confidence**, 펑잉페이스 → **Hugging Face**, A10 → **ATen**).
> 확실하지 않은 부분은 _(녹취 불명확)_ 으로 표시했습니다.

---

## 📌 오늘의 핵심 요약

| 구분 | 핵심 내용 |
|---|---|
| YOLO v1 | 이미지를 **7×7 그리드**로 나누고, 셀마다 **30개 값**(박스 2개×5 + 클래스 20)을 예측하는 **1-stage 검출기** |
| YOLO Loss | **위치 오차 + Confidence 오차 + 분류 오차**, 모두 SSE. λ_coord=5, λ_noobj=0.5 |
| YOLO 변천사 | v2 앵커박스(K-means) → v3 Residual·멀티스케일 → v4 CSP·SPP·PAN → v8 Anchor-free → v10 NMS-free → v11 C2PSA(어텐션) → v26 DFL 제거 |
| Residual | `y = F(x) + x` → 역전파 때 **기울기가 1로 그대로 통과하는 길**이 생겨 기울기 소실 완화 (월요일에 이어서 다룰 예정) |
| NPU 발표 | 반복 작업은 **LLM 대신 코드로**, 노하우는 **Skill로**, 결과 검증은 **프로파일링으로** |
| 발표 태도 | 모르면 지어내지 말고 "논문에 이렇게 명시돼 있고, 근거는 없으며, 저는 아직 검증 못 했다"라고 답하기 |
| 과제 | **모든 발표 PPT 마지막에 레퍼런스(논문) 명시** → 월요일에 팀별로 노트북 직접 확인 |

---

## 1. YOLO v1 기본 구조

### 1-1. 2-stage vs 1-stage

| 구분 | R-CNN 계열 (2-stage) | YOLO (1-stage) |
|---|---|---|
| 방식 | ① 후보 영역(Region Proposal) 생성 → ② 영역별 분류·박스 보정 | 이미지 전체를 **신경망 하나**에 넣고 박스와 클래스를 **한 번에** 예측 |
| 장점 | 정확도 높음 | **빠름(실시간 검출 가능)** |
| 단점 | 느림 | 작고 밀집된 객체에 약함 |

> **YOLO = You Only Look Once** : 검출을 "하나의 회귀 문제"로 바꿔서 실시간 검출을 구현한 것이 핵심.

### 1-2. 아키텍처
- **Conv 24층 + FC 2층**
- **1×1 Conv**: 채널 축소 + 정보 조합 → 연산량 감소
- **3×3 Conv**: 주변 공간 특징 추출
- 마지막 FC 출력 **1470개** → `reshape` → **7×7×30**

### 1-3. 왜 7×7×30 인가? ⭐ (면접·질문 단골)

```
셀 하나당 30 = (x, y, w, h, confidence) × 박스 2개  +  클래스 확률 20개 (PASCAL VOC)
             =        5 × 2 = 10                  +        20
전체 출력   = 7 × 7 × 30 = 1470
```

- 클래스 확률 20개는 **두 박스가 공유**한다 (셀 하나는 결국 클래스 하나만 예측).
- **왜 7×7?** 강사님 질문에 발표팀이 답을 못 함. 정리하면:
  - 입력 448×448을 네트워크가 총 **1/64로 다운샘플링** → 448 / 64 = **7**
  - 논문에 "왜 7인지"에 대한 실험 근거는 따로 명시돼 있지 않음 → 이럴 때는 **"논문에 S=7로 명시돼 있고, 선택 이유는 기록돼 있지 않으며, 저는 아직 검증해 보지 못했다"** 라고 답하면 된다.

```python
import numpy as np

S, B, C = 7, 2, 20
fc_out = np.random.rand(S * S * (B * 5 + C))   # FC 출력 1470개
pred = fc_out.reshape(S, S, B * 5 + C)         # (7, 7, 30)

boxes   = pred[..., :B * 5].reshape(S, S, B, 5)  # (7,7,2,5) → x,y,w,h,conf
classes = pred[..., B * 5:]                      # (7,7,20)
print(fc_out.shape, pred.shape, boxes.shape, classes.shape)
```

### 1-4. 담당(responsible) 셀과 박스
1. **담당 셀** = 정답 박스의 **중심점이 들어 있는 셀**
2. 그 셀의 예측 박스 2개 중 정답과 **IoU가 더 높은 박스**가 담당 박스
   - 예: 박스 A IoU 0.8, 박스 B IoU 0.3 → **A가 담당**
3. 학습 목표
   - A(담당): 위치 + confidence 학습, confidence 목표값 = IoU(0.8)
   - B(비담당): confidence 목표값 = **0**

---

## 2. YOLO v1 Loss 함수 ⭐

### 2-1. 전체 구성 (크게 3가지로 기억)

```
Loss = λ_coord Σ 1ᵒᵇʲ [(x−x̂)² + (y−ŷ)²]                    ← ① 위치(중심)
     + λ_coord Σ 1ᵒᵇʲ [(√w−√ŵ)² + (√h−√ĥ)²]                ← ① 위치(크기)
     +         Σ 1ᵒᵇʲ (C−Ĉ)²                                ← ② Confidence(객체 있음)
     + λ_noobj Σ 1ⁿᵒᵒᵇʲ (C−Ĉ)²                              ← ② Confidence(객체 없음)
     +         Σ 1ᵒᵇʲ Σ_c (p(c)−p̂(c))²                       ← ③ 분류
```

### 2-2. 구성 요소별 의미

| 요소 | 의미 | 이유 |
|---|---|---|
| **SSE** | 제곱오차의 합 | MSE에서 N으로 나누지 않은 것 |
| **지시함수 1ᵒᵇʲ** | 객체(중심점)가 있는 셀/담당 박스면 1, 아니면 0 | 정답 박스가 있어야 위치 오차를 계산할 수 있으므로 |
| **√w, √h** | 너비·높이에 루트 | 작은 박스의 오차를 더 민감하게 반영 |
| **λ_coord = 5** | 위치 오차 가중치 | 30개 중 20개가 분류 → 분류가 loss를 지배하지 않도록 위치 비중을 높임 |
| **λ_noobj = 0.5** | 객체 없는 박스의 confidence 가중치 | 배경 셀이 훨씬 많아서 학습을 지배하지 않도록 낮춤 |
| **조건부 클래스 확률** | 아래 식 ①, 셀당 20개 | 대부분 셀이 배경이므로 "객체가 있다면 어떤 클래스인가"만 예측 (박스 2개가 공유) |
| **Confidence** | 아래 식 ②, 박스당 1개 | 객체가 있을 확률 + 박스가 정답과 얼마나 겹치는지 |

```
① 조건부 클래스 확률 : P(Class_i | Object)
② Confidence        : P(Object) × IoU(pred, truth)

추론 때 두 값을 곱해서 최종 점수를 만든다
   P(Class_i | Object) × P(Object) × IoU(pred, truth)
 = P(Class_i) × IoU(pred, truth)
 → "이 박스에 클래스 i가 있을 확률 × 박스 정확도" = 클래스별 검출 점수 (3장 추론 과정에서 사용)
```

### 2-3. 왜 루트(√)를 씌우나?

| | 정답 w | 예측 w | 절대 오차 | 상대 오차 |
|---|---|---|---|---|
| 작은 박스 | 0.1 | 0.2 | 0.1 | **100%** |
| 큰 박스 | 0.6 | 0.7 | 0.1 | 약 16.7% |

- 액자 비유: 큰 액자를 10cm 옮기는 건 티가 덜 나지만, 작은 액자를 10cm 옮기면 완전히 빗나감.
- w, h는 0~1 값이라 √를 씌우면 **0 근처에서 기울기가 커져** 작은 박스의 같은 오차가 더 크게 반영됨.

```python
import numpy as np

for gt, pred in [(0.1, 0.2), (0.6, 0.7)]:
    raw  = (gt - pred) ** 2
    sqrt = (np.sqrt(gt) - np.sqrt(pred)) ** 2
    print(f"gt={gt}, pred={pred} | 그냥 제곱오차={raw:.4f} | 루트 제곱오차={sqrt:.4f}")
# 작은 박스 쪽 루트 오차가 큰 박스보다 훨씬 크게 나온다
```

### 2-4. 강사님 질문 포인트: "객체가 있을 때 / 없을 때 어떤 항이 계산되나?" ⭐

> 강사님 의도: 바이너리 크로스 엔트로피를 y=1, y=0일 때로 나눠 풀듯이, **지시함수에 따라 어떤 항이 살아남는지** 깔끔하게 설명하라는 것.

| 상황 | 계산되는 항 | 0이 되는 항 |
|---|---|---|
| **객체 있음 (담당 박스)** | ① 위치(중심·크기), ② confidence(obj), ③ 분류 | confidence(noobj) |
| **객체 없음 (배경)** | ② confidence(noobj) **하나만** | 나머지 전부 |

→ 한 줄 요약: **객체가 없으면 noobj 항(4번째 항)만, 객체가 있으면 4번째 항만 빼고 전부 계산.**

### 2-5. 직접 구현해 보는 YOLO v1 Loss (NumPy, 단순화 버전)

```python
import numpy as np

def yolo_v1_loss(pred, target, S=7, B=2, C=20, l_coord=5.0, l_noobj=0.5):
    """
    pred, target: (S, S, B*5 + C)
    target에서 객체가 있는 셀은 첫 번째 박스 자리에 정답을 넣고 conf=1 로 표시한다고 가정.
    (단순화: 담당 박스는 IoU 대신 예측 confidence가 큰 박스로 선택)
    """
    loss = 0.0
    for i in range(S):
        for j in range(S):
            has_obj = target[i, j, 4] == 1
            p_boxes = pred[i, j, :B * 5].reshape(B, 5)
            t_box   = target[i, j, :5]

            if has_obj:
                r = np.argmax(p_boxes[:, 4])           # 담당 박스
                px, py, pw, ph, pc = p_boxes[r]
                tx, ty, tw, th, _  = t_box
                # ① 위치
                loss += l_coord * ((tx - px) ** 2 + (ty - py) ** 2)
                loss += l_coord * ((np.sqrt(tw) - np.sqrt(pw)) ** 2 +
                                   (np.sqrt(th) - np.sqrt(ph)) ** 2)
                # ② confidence (객체 있음)
                loss += (1 - pc) ** 2
                # ② 비담당 박스는 noobj 취급
                for b in range(B):
                    if b != r:
                        loss += l_noobj * (0 - p_boxes[b, 4]) ** 2
                # ③ 분류
                loss += np.sum((target[i, j, B * 5:] - pred[i, j, B * 5:]) ** 2)
            else:
                # 객체 없음 → noobj confidence 항만
                loss += l_noobj * np.sum((0 - p_boxes[:, 4]) ** 2)
    return loss

S, B, C = 7, 2, 20
pred = np.random.rand(S, S, B * 5 + C) * 0.5 + 0.01
target = np.zeros((S, S, B * 5 + C))
target[3, 3, :5] = [0.5, 0.5, 0.2, 0.3, 1]   # (3,3) 셀에 객체
target[3, 3, B * 5 + 6] = 1                   # 정답 클래스 6
print("loss =", round(yolo_v1_loss(pred, target), 4))
```

### 2-6. 분류 손실 계산 예시

정답이 "자동차"이고 예측이 자동차 0.7, 강아지 0.2, 사람 0.1, 나머지 17개는 0일 때:

```python
import numpy as np
target = np.zeros(20); target[0] = 1            # 자동차
pred   = np.zeros(20); pred[:3] = [0.7, 0.2, 0.1]
print(np.sum((target - pred) ** 2))             # (0.3)² + (0.2)² + (0.1)² = 0.14
```

> 발표 중 숫자 예시가 녹취상 불명확해서 직접 계산한 값으로 대체했습니다.

### 2-7. Loss 관련 Q&A
- **Q. 여러 loss를 더할 때 분류 항에는 왜 가중치가 없나?**
  - 기본은 모두 1:1(SSE). 그런데 분류 영역(20개)이 너무 커서 **위치 쪽에만 λ_coord를 붙여 균형**을 맞춘 것. 즉 "분류에 가중치가 없는" 게 아니라 "위치에 가중치를 추가한" 것.
- **Q. 항이 여러 개인데 loss는 하나?** → 네. 모든 항을 더한 **스칼라 하나**로 역전파.

---

## 3. 추론 과정 & 성능

```
신경망 출력 → 클래스별 점수 = P(class|obj) × confidence
          → 낮은 점수 필터링 → NMS(중복 박스 제거) → 최종 검출
```

- Faster R-CNN(VGG16) 대비 정확도는 약간 낮지만 **FPS가 훨씬 빠름 → 실시간 검출 가능**
- 오류 분석: 위치 오류는 늘고, **배경 오류(배경을 객체로 착각)는 줄어듦**
- 한계: **작고 밀집된 객체** 검출이 약함 → v2에서 앵커 박스 도입

### NMS(Non-Maximum Suppression) 구현

```python
import numpy as np

def iou(box, boxes):
    """box: (4,), boxes: (N,4)  형식은 x1,y1,x2,y2"""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area  = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)

def nms(boxes, scores, iou_th=0.5):
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        ious = iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious < iou_th]
    return keep

boxes  = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [100, 100, 150, 150]], float)
scores = np.array([0.9, 0.8, 0.7])
print(nms(boxes, scores))   # [0, 2] → 겹치는 1번 박스 제거
```

---

## 4. YOLO 버전별 변천사

> YOLO는 한 팀이 계속 만든 게 아니라 **여러 팀**이 이어서 개발했다 (원저자 팀 v1~v3, 이후 v4·v7·v9 등 다른 연구팀, v5·v8·v11·v26 등 Ultralytics, v10은 칭화대 등).

| 버전 | 핵심 변화 |
|---|---|
| **v2** | **앵커 박스** 도입, **K-means로 앵커 크기 선정**, 13×13 그리드, 앵커 5개 |
| **v3** | **Darknet-53** + **Residual connection**, **3개 스케일(13·26·52)** 멀티스케일 검출, 스케일당 앵커 3개 → 총 10,647개 박스, Softmax → **Sigmoid**(멀티 라벨 지원) |
| **v4** | **CSP**(특징맵을 나눠 일부만 연산 후 concat → 연산량↓), **SPP**(여러 크기 max pooling 결합 → 수용 영역↑), **PAN**(FPN top-down + bottom-up 양방향) |
| **v8** | **Anchor-free** (기준점에서 상·하·좌·우 거리 예측), **Decoupled head**(분류/회귀 분기 분리 → 학습 간섭↓) |
| **v10** | **NMS-free**: 학습 때 one-to-many + one-to-one 헤드 둘 다, **추론 때 one-to-one만** 사용 |
| **v11** | **C2PSA**: 특징 일부만 Self-Attention → 연산 부담 줄이며 먼 위치 관계도 반영 |
| **v26** | 거리 분포 예측(4변 × 16 = 64 출력)을 없애고 **4개 값 직접 회귀** → 단순화, 학습 초반엔 one-to-many 비중↑ → 후반 one-to-one 비중↑ |

### 4-1. K-means 앵커 선정에서 왜 IoU를 거리로 쓰나? ⭐

- 일반 K-means는 **유클리드 거리** → 큰 박스는 오차도 커서 큰 박스에 유리하게 편향됨
- 박스 크기와 무관하게 **"모양이 얼마나 비슷한가"** 를 보려면 상대적 척도인 IoU가 적합
- 거리 = **`d = 1 − IoU`** (IoU가 클수록 가깝다)
- **왜 k=5?** 클러스터가 많을수록 평균 IoU는 올라가지만 모델 복잡도도 증가 → **성능과 복잡도의 절충점**으로 5 선택(논문 기준)

```python
import numpy as np

def wh_iou(wh, centroids):
    """중심을 맞췄다고 가정하고 너비·높이만으로 IoU 계산"""
    inter = np.minimum(wh[:, None, 0], centroids[None, :, 0]) * \
            np.minimum(wh[:, None, 1], centroids[None, :, 1])
    area1 = wh[:, 0] * wh[:, 1]
    area2 = centroids[:, 0] * centroids[:, 1]
    return inter / (area1[:, None] + area2[None, :] - inter)

def kmeans_anchors(wh, k=5, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    centroids = wh[rng.choice(len(wh), k, replace=False)]
    for _ in range(iters):
        d = 1 - wh_iou(wh, centroids)          # 거리 = 1 - IoU
        labels = d.argmin(axis=1)
        new = np.array([wh[labels == c].mean(axis=0) if np.any(labels == c) else centroids[c]
                        for c in range(k)])
        if np.allclose(new, centroids): break
        centroids = new
    avg_iou = wh_iou(wh, centroids).max(axis=1).mean()
    return centroids, avg_iou

wh = np.random.default_rng(1).uniform(0.05, 0.9, size=(500, 2))  # 가짜 박스 w,h
for k in [1, 3, 5, 9]:
    _, avg = kmeans_anchors(wh, k)
    print(f"k={k}  평균 IoU={avg:.3f}")   # k가 커질수록 평균 IoU 증가
```

### 4-2. CIoU (Complete IoU)

- 기존 IoU loss의 한계: 두 박스가 **아예 안 겹치면 IoU=0** → 거리가 멀든 가깝든 loss가 같아서 학습 방향이 없음
- CIoU: 두 박스를 감싸는 **가장 작은 직사각형의 대각선 길이 c**와 **중심점 거리 ρ**를 이용해 거리 패널티 추가 (+ 종횡비 일관성 항 v)

```
CIoU = IoU − ρ²(b, b_gt) / c² − α·v
Loss = 1 − CIoU
```

```python
import numpy as np

def ciou(b1, b2, eps=1e-9):
    """x1,y1,x2,y2"""
    inter = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * \
            max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    w2, h2 = b2[2] - b2[0], b2[3] - b2[1]
    iou_ = inter / (w1 * h1 + w2 * h2 - inter + eps)

    rho2 = ((b1[0] + b1[2]) / 2 - (b2[0] + b2[2]) / 2) ** 2 + \
           ((b1[1] + b1[3]) / 2 - (b2[1] + b2[3]) / 2) ** 2
    cw = max(b1[2], b2[2]) - min(b1[0], b2[0])
    ch = max(b1[3], b2[3]) - min(b1[1], b2[1])
    c2 = cw ** 2 + ch ** 2 + eps

    v = (4 / np.pi ** 2) * (np.arctan(w2 / h2) - np.arctan(w1 / h1)) ** 2
    alpha = v / (1 - iou_ + v + eps)
    return iou_ - rho2 / c2 - alpha * v

gt = [0, 0, 10, 10]
print("가까운 박스:", round(ciou([12, 0, 22, 10], gt), 3))
print("먼 박스   :", round(ciou([50, 0, 60, 10], gt), 3))   # IoU는 둘 다 0이지만 CIoU는 구분됨
```

### 4-3. 발표 Q&A 정리
- **Q. NMS-free가 정확도를 떨어뜨리나?** → v10에서 약간 떨어지는 경우가 있지만, **후처리 연산이 사라져 지연시간(latency)이 크게 줄어드는** 이득이 있음. 또 NMS는 IoU 임계값에 따라 결과가 바뀌는 문제도 있음.
- **Q. v3는 왜 스케일이 3개뿐?** → 논문에 13·26·52로 명시. 이유는 논문에 없고 직접 테스트는 못 함 → **이렇게 정직하게 답하는 게 정답**.

---

## 5. Residual Connection과 기울기 소실 ⭐ (월요일 이어서)

강사님: "레지듀얼 블록이 왜 거의 모든 모델에 들어가 있는지 설명 못 하면 안 된다. 면접에서 이 질문 안 나오는 회사는 기술력이 없는 회사다."

### 기울기 소실이 생기는 이유
- 역전파는 **체인룰로 미분값을 계속 곱하는** 과정
- 시그모이드 미분 최댓값은 0.25 → 1보다 작은 값을 층마다 곱하면 **0에 수렴**

### Residual이 해결하는 원리
```
y = F(x) + x
∂y/∂x = ∂F/∂x + 1     ← 항상 "+1" 경로가 있다
```
- F의 기울기가 아무리 작아져도 **identity(+1) 경로를 통해 기울기가 그대로 전달**
- 그래서 층을 매우 깊게 쌓을 수 있음 (Darknet-53, ResNet, Transformer 모두 사용)

```python
import torch
import torch.nn as nn

def grad_at_input(use_residual, depth=30):
    torch.manual_seed(0)
    layers = [nn.Linear(16, 16) for _ in range(depth)]
    x = torch.randn(1, 16, requires_grad=True)
    h = x
    for layer in layers:
        out = torch.sigmoid(layer(h))
        h = out + h if use_residual else out
    h.sum().backward()
    return x.grad.abs().mean().item()

print("Plain   :", grad_at_input(False))   # 거의 0 (기울기 소실)
print("Residual:", grad_at_input(True))    # 충분히 큰 값 유지
```

> 강사님 포인트: LLM 논문이든 비전 논문이든, 피지컬 AI든 에이전트든 **쓰는 개념(기울기, 기울기 소실, 가중치 등)은 똑같다.** 기초 개념을 확실히 잡아두면 어느 분야 사람과도 소통 가능.

---

## 6. 실습 코드 흐름 (팀 공통)

```python
# pip install ultralytics
from ultralytics import YOLO

model = YOLO("yolov8n.pt")                     # 사전학습 모델 로드
model.train(data="team_faces.yaml",            # YOLO 형식으로 라벨링한 커스텀 데이터
            epochs=50, imgsz=640)
results = model.predict("group_photo.jpg",     # 학습에 안 쓴 단체 사진으로 예측
                        conf=0.25)
results[0].show()
```

- 팀원 얼굴을 YOLO 형식(`class x_center y_center w h`, 0~1 정규화)으로 라벨링 → 파인튜닝 → 단체 사진에서 이름+점수 출력
- 데이터가 없는 팀원은 다른 팀원 이름으로 잘못 판정됨 → **학습 데이터에 없는 클래스는 예측할 수 없다**

---

## 7. NPU 활용 발표 — "LLM 토큰을 아끼는 포팅 자동화"

FuriosaAI NPU로 한 달간 모델 포팅을 자동화한 경험 공유.

### 7-1. 문제 상황
- NPU에서 바로 잘 돌아가는 건 **LLM 모델 위주**
- 다른 모델은 **TCL**(NPU용 커널 언어)로 직접 작성해서 컴파일해야 함
- Codex/Claude Code에게 매번 시키면 → 모델 조사, TCL 작성, 오류 수정, 실행 확인을 **매번 반복하며 토큰 낭비**
- 산출물(가중치, 컴파일 결과 파일, 실행 그래프 JSON 등)이 흩어져 관리·공유가 어려움

### 7-2. 해결 방법

| 문제 | 해결 |
|---|---|
| 반복 노하우 설명에 토큰 낭비 | **Skill**로 노하우를 정리해 에이전트에게 제공 |
| 산출물 전체를 LLM이 읽음 | **필요한 부분만 코드로 추출**해서 확인 |
| 파일이 여러 개로 흩어짐 | 하나로 묶은 패키지 형식 제작 → 가중치 포함 시 너무 커서 **가중치는 Hugging Face에서 다운로드**하는 방식으로 변경 (약 45MB로 경량화) |
| 매번 TCL을 새로 작성 | PyTorch 연산은 모두 **ATen 연산**으로 분해됨 → ATen 연산별 TCL을 **미리 약 800개 작성**해 두고 기계적으로 조합 |
| 속도가 느림 | 연산마다 따로 컴파일·실행 그래프로 연결하면 왕복이 많아 느림 → **하나의 TCL로 합쳐 컴파일러에게 최적화 기회 제공** |
| 합치니 메모리 부족 | 2~3개로 **분할 컴파일** |
| Attention이 잘게 분해됨 | Attention 같은 연산은 **분해하지 않고 통째로 통과**시켜 최적화된 커널 사용 |
| 컴파일 성공 ≠ NPU 실행 | 일부 연산이 **CPU로 fallback**될 수 있음 → **프로파일링 + 수치 비교로 검증 필수** |

### 7-3. 결과물
- 모델을 카테고리별로 고르고, 설명 + **복사해서 터미널에 붙일 명령어** 제공하는 사이트
- `run <model_id>` 한 줄로 다운로드 → 샘플 실행
- **OpenAI 호환 API 서빙**, 서버 상태 대시보드, 서빙 중 모델 교체 기능
- LoRA: 학습이 아니라 Hugging Face의 LoRA를 **원본 가중치에 덮어써(merge) 적용**

### 7-4. 배울 점 (일반화)
> **문제 발견 → 반복을 구조화 → 검증 → 원리 이해 → 그걸 AI 에이전트가 쓰게 만들기**

- "해줘 해줘"만으로는 최적화가 안 된다. 언어·컴파일러 원리를 **사람이 이해해야** 제대로 시킬 수 있다.
- 반복적으로 토큰이 드는 작업은 **코드로 바꿔서 토큰 소모 0**으로 만들기.

### 7-5. Q&A에서 나온 팁
- **하네스 엔지니어링**: 에이전트가 "NPU 서버 껐다 켤까요?" 같은 위험한 제안을 하기도 함 → 작업 절차, **자동으로 할 일 / 승인받을 일**을 구분해 두기
- 스킬에 적어도 안 따르는 경우가 있음 → 컴파일 완료 후 **트리거(hook)로 검사**해서 문제를 에이전트에게 알려주는 방식으로 보완
- 큰 레이어는 컴파일에 1시간 이상 걸리기도 함 → **레이어를 쪼개서 컴파일**
- 제안: 작은 LLM을 만들어 NPU에서 **KV 캐시, MoE**가 잘 동작하는지 실험해 보면 재미있을 것

---

## 8. 발표 & 커리어 태도 (강사님 강조)

1. **모르면 지어내지 말 것**
   - ❌ 그럴듯하게 둘러대기
   - ✅ "논문에 이렇게 명시돼 있다. 그에 대한 근거는 기록돼 있지 않다. 저는 시간이 부족해 아직 검증하지 못했다."
   - 디테일한 수치(7×7, 13·26·52 등)는 저자가 실험으로 정했지만 이유를 다 적어두지 않는 경우가 많음. 질문자도 모르는 경우가 많다.
2. **Loss는 디테일하게** — BCE를 y=1/y=0으로 나눠 풀듯이, 지시함수별로 어떤 항이 살아남는지 설명할 수 있어야 함
3. **자료 공유 OK** — 기업 관련 내용만 빼고 논문·코드는 자유롭게 공유. 단, 쓸 때는 **"네 거 쓸게"라고 말하기**

---

## 9. 📝 과제 & 일정

- [ ] **모든 발표 PPT 마지막 장에 레퍼런스(논문) 명시**
  - YOLO 발표 → YOLO v1부터 참고한 논문 전부
  - 진행 중인 프로젝트도 **전부 논문 기반** → 관련 논문 찾아서 명시
- [ ] **월요일**: 메일로 보내지 말고, 강사님이 팀별로 돌며 **노트북에서 직접 확인** (논문 발표 4개 + 미니 프로젝트 + 현재 프로젝트 ≈ 6개)
- [ ] 월요일: **왜 기울기가 소실되는지 / Residual이 왜 해결하는지** 이어서 진행
- [ ] YOLO 발표팀 일부: Loss 페이지(객체 있을 때/없을 때) **재설명**
- [ ] **다음 주 화요일**: 프로젝트 발표
- 오늘 강의실 **밤 10시까지 개방** (야근 가능)

---

## 🔑 키워드 체크리스트

- [ ] 1-stage vs 2-stage 검출기 차이
- [ ] 7×7×30 = (5×2 + 20), 1470
- [ ] 담당 셀 / 담당 박스 선정 기준 (중심점, IoU)
- [ ] YOLO loss 3요소 + λ_coord=5, λ_noobj=0.5의 이유
- [ ] √w, √h를 쓰는 이유
- [ ] 객체 있을 때/없을 때 살아남는 loss 항
- [ ] Confidence = P(object) × IoU
- [ ] NMS 동작 원리, NMS-free(one-to-many + one-to-one)
- [ ] K-means 거리 = 1 − IoU, k=5의 이유
- [ ] CIoU가 IoU=0 문제를 해결하는 방법
- [ ] CSP / SPP / PAN / Anchor-free / Decoupled head / C2PSA
- [ ] Residual: ∂y/∂x = ∂F/∂x + 1
- [ ] PyTorch → ATen 연산 분해, NPU 컴파일 시 연산 병합의 이점, CPU fallback 검증
- [ ] Skill / 하네스 엔지니어링으로 에이전트 토큰·위험 관리

---

## 📚 참고 문헌 (과제용 예시)

- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016
- Redmon & Farhadi, *YOLO9000: Better, Faster, Stronger*, CVPR 2017
- Redmon & Farhadi, *YOLOv3: An Incremental Improvement*, arXiv 2018
- Bochkovskiy et al., *YOLOv4: Optimal Speed and Accuracy of Object Detection*, arXiv 2020
- Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024
- Zheng et al., *Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression* (DIoU/CIoU), AAAI 2020
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
