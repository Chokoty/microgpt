# 🧠 MicroGPT

> 순수 Python으로 구현한 ~200줄짜리 미니멀 GPT.
> [Karpathy의 microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) 기반.

외부 라이브러리(NumPy, PyTorch 등) **없이** 순수 Python만으로 GPT의 핵심을 구현합니다.
코드 한 줄 한 줄 따라가며 Transformer의 원리를 이해할 수 있도록 설계되었습니다.

## 📐 아키텍처

```
입력 토큰 → [토큰 임베딩 + 위치 임베딩] → RMSNorm
    ↓
N × [ RMSNorm → Multi-Head Self-Attention (KV 캐시) → 잔차 연결
      → RMSNorm → FFN (Linear → ReLU → Linear) → 잔차 연결 ]
    ↓
Linear → Logits → Softmax → 다음 토큰
```

**핵심 구성 요소:**
| 요소 | 설명 |
|------|------|
| `Value` 클래스 | 스칼라 오토그래드 — 역전파를 위한 계산 그래프 자동 구축 |
| `RMSNorm` | Root Mean Square Normalization (LayerNorm 대신) |
| `Multi-Head Attention` | Scaled Dot-Product Attention + KV 캐시 |
| `FFN` | 2-layer MLP with ReLU (확장/축소) |
| `Adam` | 1차/2차 모멘트 + 편향 보정 + 선형 학습률 감쇠 |

## 🚀 빠른 시작

### 1. 학습 (기본 데이터: 영어 이름)

```bash
python microgpt.py
```

`input.txt`가 없으면 자동으로 영어 이름 데이터를 다운로드합니다.

### 2. 하이퍼파라미터 조절

환경변수로 설정:
```bash
# 더 큰 모델
N_LAYER=2 N_EMBD=32 N_HEAD=4 BLOCK_SIZE=32 python microgpt.py

# 학습 스텝 수 조절
NUM_STEPS=5000 python microgpt.py

# 학습률 조절
LR=0.005 python microgpt.py
```

### 3. 텍스트 생성 (학습 후)

```bash
# 기본 생성
python generate.py

# 옵션 조절
python generate.py --temperature 0.8 --num_samples 30
python generate.py --prompt "a" --temperature 0.3
```

### 4. 웹 데모 (선택)

```bash
pip install gradio
python app.py
# 브라우저에서 http://localhost:7860 접속
```

## 🎯 활용 예시

### 나만의 데이터로 학습하기

`input.txt`를 교체하기만 하면:

```bash
# 한국어 이름 생성기
echo -e "지민\n서준\n하윤\n태윤\n시우\n수아\n민준\n예준" > input.txt
BLOCK_SIZE=8 NUM_STEPS=2000 python microgpt.py

# 윤동주 시 스타일
# (시 텍스트를 input.txt에 넣기)

# 프로그래밍 코드 스니펫
# (코드 조각들을 줄마다 input.txt에 넣기)
```

### temperature 가이드

| temperature | 효과 |
|------------|------|
| 0.1~0.3 | 매우 보수적, 반복적 |
| 0.5 | 균형 잡힌 출력 (기본값) |
| 0.8~1.0 | 창의적, 다양한 출력 |
| 1.5~2.0 | 매우 랜덤, 노이즈 증가 |

## 🔬 실험 아이디어

- **모델 크기 키우기**: `N_LAYER=4 N_EMBD=64 N_HEAD=8`
- **ReLU → GeLU 변경**: `relu` 함수를 수정해서 성능 비교
- **Attention 마스크 제거**: causal masking을 빼서 양방향 모델 실험
- **학습률 실험**: `LR=0.001` vs `LR=0.1`로 수렴 속도 비교
- **데이터 크기 효과**: `input.txt` 에 데이터 추가/축소하며 비교

## 📁 프로젝트 구조

```
mircogpt/
├── microgpt.py       # 메인: 모델 정의 + 학습 + 추론 (all-in-one)
├── generate.py       # 저장된 모델로 텍스트 생성 유틸리티
├── app.py            # Gradio 웹 데모
├── input.txt         # 학습 데이터 (줄 단위)
├── tokenizer.json    # 학습 시 자동 생성 (문자↔인덱스 매핑)
├── model.json        # 학습 시 자동 생성 (모델 가중치)
├── requirements.txt  # 웹 데모용 의존성
└── README.md
```

## 💡 실용 팁

- 데이터는 **1만~100만 문자** 정도가 적당 (너무 크면 느림)
- 학습 **1000~5000 스텝**에서 패턴이 학습되기 시작
- 한국어 데이터 사용 시 **UTF-8 인코딩** 확인 필수
- 모델이 작아서 짧은 패턴(이름, 짧은 문장)에 효과적

## 🙏 참고

- [Karpathy microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95)
- [makemore](https://github.com/karpathy/makemore)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762)
