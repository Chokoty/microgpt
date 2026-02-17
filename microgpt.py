"""
MicroGPT – Karpathy 스타일 순수 Python GPT (단일 파일, ~200줄)
================================================================
참고: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95

외부 의존성 없이 (NumPy도 사용하지 않음!) 순수 Python만으로
GPT 학습과 추론을 수행하는 교육용 초소형 언어 모델.

핵심 구성:
  1. Value 클래스 (스칼라 오토그래드) - 자동 미분 엔진
  2. Char-level 토크나이저 - 문자 단위 토큰화
  3. GPT 모델 (RMSNorm, Multi-Head Causal Self-Attention, ReLU MLP)
  4. Adam 옵티마이저
  5. 학습 루프 + 추론
"""

import math
import random
import os
import json
import sys
import time

# ──────────────────────────────────────────────
# [1] 데이터셋 로딩: input.txt에서 문서(줄) 단위로 읽기
# ──────────────────────────────────────────────

if not os.path.exists('input.txt'):
    import urllib.request
    # 기본 데이터: Karpathy의 이름 목록 (약 32,000개 영어 이름)
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    print("📥 input.txt가 없어서 기본 데이터(이름 목록)를 다운로드합니다...")
    urllib.request.urlretrieve(names_url, 'input.txt')

docs = [line.strip() for line in open('input.txt', encoding='utf-8') if line.strip()]
random.shuffle(docs)
print(f"📚 문서(줄) 수: {len(docs)}")

# ──────────────────────────────────────────────
# [2] 토크나이저: 문자 → 정수 매핑 (char-level)
# ──────────────────────────────────────────────

uchars = sorted(set(''.join(docs)))  # 데이터셋의 고유 문자들
BOS = len(uchars)                     # 시작/종료를 나타내는 특수 토큰
vocab_size = len(uchars) + 1          # +1은 BOS 토큰
print(f"🔤 어휘 크기: {vocab_size} (고유 문자 {len(uchars)}개 + BOS)")

# 토크나이저 메타 정보 저장 (나중에 추론 시 사용)
tokenizer_meta = {'chars': uchars, 'vocab_size': vocab_size}
with open('tokenizer.json', 'w', encoding='utf-8') as f:
    json.dump(tokenizer_meta, f, ensure_ascii=False)

# ──────────────────────────────────────────────
# [3] 오토그래드 엔진: Value 클래스
#     역전파(backpropagation)를 위한 계산 그래프 구축
# ──────────────────────────────────────────────

class Value:
    """
    스칼라 값 하나를 감싸는 오토그래드 노드.
    순전파 시 계산 그래프를 자동 구축하고,
    backward() 호출 시 연쇄 법칙으로 그래디언트를 역전파함.
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # 이 노드의 스칼라 값 (순전파 결과)
        self.grad = 0                   # 손실에 대한 이 노드의 미분값 (역전파 결과)
        self._children = children       # 이 노드를 만든 자식 노드들
        self._local_grads = local_grads # 각 자식에 대한 로컬 미분값

    # ── 산술 연산: 각 연산마다 로컬 그래디언트를 기록 ──

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data**(other-1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1/self.data,))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        """ReLU 활성화: max(0, x)"""
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    # ── 편의 연산자 ──
    def __neg__(self):       return self * -1
    def __radd__(self, o):   return self + o
    def __sub__(self, o):    return self + (-o)
    def __rsub__(self, o):   return o + (-self)
    def __rmul__(self, o):   return self * o
    def __truediv__(self, o):  return self * o**-1
    def __rtruediv__(self, o): return o * self**-1

    def backward(self):
        """
        역전파: 위상 정렬(topological sort) 후 그래디언트 전파.
        ∂loss/∂self = 1에서 시작하여, 연쇄 법칙(chain rule)으로
        그래프의 모든 노드에 그래디언트를 누적.
        """
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# ──────────────────────────────────────────────
# [4] 모델 파라미터 초기화
#     GPT-2 구조를 따르되, 단순화:
#     - LayerNorm → RMSNorm
#     - bias 없음
#     - GeLU → ReLU
# ──────────────────────────────────────────────

# 하이퍼파라미터 (CLI 인자로 조절 가능)
n_layer    = int(os.environ.get('N_LAYER',    '1'))   # Transformer 블록 수
n_embd     = int(os.environ.get('N_EMBD',     '16'))  # 임베딩 차원
block_size = int(os.environ.get('BLOCK_SIZE', '16'))  # 최대 컨텍스트 길이
n_head     = int(os.environ.get('N_HEAD',     '4'))   # 어텐션 헤드 수
head_dim   = n_embd // n_head                          # 헤드별 차원

print(f"⚙️  모델 설정: n_layer={n_layer}, n_embd={n_embd}, block_size={block_size}, n_head={n_head}")

# 가중치 행렬 생성 헬퍼
def matrix(nout, nin, std=0.08):
    """nout × nin 크기의 랜덤 가중치 행렬 (Value 스칼라)"""
    return [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]

# state_dict: 모든 학습 가능 파라미터를 담는 딕셔너리
state_dict = {
    'wte':     matrix(vocab_size, n_embd),   # 토큰 임베딩
    'wpe':     matrix(block_size, n_embd),   # 위치 임베딩
    'lm_head': matrix(vocab_size, n_embd),   # 출력 프로젝션
}

for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq']  = matrix(n_embd, n_embd)      # Query
    state_dict[f'layer{i}.attn_wk']  = matrix(n_embd, n_embd)      # Key
    state_dict[f'layer{i}.attn_wv']  = matrix(n_embd, n_embd)      # Value
    state_dict[f'layer{i}.attn_wo']  = matrix(n_embd, n_embd)      # Output
    state_dict[f'layer{i}.mlp_fc1']  = matrix(4 * n_embd, n_embd)  # FFN 확장
    state_dict[f'layer{i}.mlp_fc2']  = matrix(n_embd, 4 * n_embd)  # FFN 축소

# 모든 파라미터를 평탄화
params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"🧠 총 파라미터 수: {len(params):,}")

# ──────────────────────────────────────────────
# [5] GPT 모델: 순전파 (Forward Pass)
#     GPT-2를 따르되 단순화된 버전
# ──────────────────────────────────────────────

def linear(x, w):
    """행렬-벡터 곱: y = W @ x (bias 없음)"""
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    """수치 안정 소프트맥스"""
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    """
    RMS Normalization (Root Mean Square).
    LayerNorm보다 단순하고 빠르며, Llama/Mistral 등에서 사용.
    bias 없이 스케일링만 수행.
    """
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    """
    GPT 순전파 – 토큰 하나를 처리하여 다음 토큰의 logits 반환.

    Args:
        token_id: 현재 토큰 인덱스 (정수)
        pos_id:   현재 위치 인덱스 (정수)
        keys:     KV 캐시 - 이전 토큰들의 Key (블록별 리스트)
        values:   KV 캐시 - 이전 토큰들의 Value (블록별 리스트)

    Returns:
        logits: 다음 토큰 확률 분포 (vocab_size 길이 리스트)
    """
    # 임베딩: 토큰 임베딩 + 위치 임베딩
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)  # 잔차 연결 때문에 중복이 아님

    for li in range(n_layer):
        # ── (1) Multi-Head Self-Attention ──
        x_residual = x
        x = rmsnorm(x)

        # Q, K, V 프로젝션
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])

        # KV 캐시에 현재 K, V 저장 (추론 속도 핵심!)
        keys[li].append(k)
        values[li].append(v)

        # 각 헤드별로 어텐션 계산
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim  # 헤드 시작 인덱스

            # 현재 Query 슬라이스
            q_h = q[hs:hs+head_dim]
            # 모든 이전 Key, Value 슬라이스
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]

            # Scaled Dot-Product Attention
            # attn_score = Q · K^T / √d_k
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)

            # 가중합: ∑ attn_weight[t] * V[t]
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)

        # 출력 프로젝션 + 잔차 연결
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]

        # ── (2) Feed-Forward (MLP) 블록 ──
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])    # 확장 (n_embd → 4*n_embd)
        x = [xi.relu() for xi in x]                          # 비선형 활성화
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])    # 축소 (4*n_embd → n_embd)
        x = [a + b for a, b in zip(x, x_residual)]          # 잔차 연결

    # 최종 출력: logits (다음 토큰 확률 분포)
    logits = linear(x, state_dict['lm_head'])
    return logits

# ──────────────────────────────────────────────
# [6] Adam 옵티마이저 (학습률 선형 감쇠 포함)
# ──────────────────────────────────────────────

learning_rate = float(os.environ.get('LR',    '0.01'))
beta1         = float(os.environ.get('BETA1', '0.85'))
beta2         = float(os.environ.get('BETA2', '0.99'))
eps_adam      = 1e-8
m_buf = [0.0] * len(params)  # 1차 모멘트 (평균)
v_buf = [0.0] * len(params)  # 2차 모멘트 (분산)

# ──────────────────────────────────────────────
# [7] 학습 루프
# ──────────────────────────────────────────────

num_steps = int(os.environ.get('NUM_STEPS', '1000'))
print_every = max(1, num_steps // 20)  # 5% 간격으로 출력

print(f"\n🚀 학습 시작: {num_steps} 스텝")
print(f"   학습률={learning_rate}, beta1={beta1}, beta2={beta2}")
print("-" * 60)

t_start = time.time()

for step in range(num_steps):

    # 문서 하나를 토크나이즈: [BOS] + 문자들 + [BOS]
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    # 순전파: 토큰 시퀀스를 모델에 통과시켜 손실 계산
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    losses = []
    for pos_id in range(n):
        token_id = tokens[pos_id]      # 현재 토큰
        target_id = tokens[pos_id + 1] # 예측 대상 (다음 토큰)
        logits = gpt(token_id, pos_id, keys, values)
        probs = softmax(logits)
        loss_t = -probs[target_id].log()  # Cross-entropy 손실
        losses.append(loss_t)
    loss = (1 / n) * sum(losses)  # 시퀀스 평균 손실

    # 역전파: 모든 파라미터에 대한 그래디언트 계산
    loss.backward()

    # Adam 옵티마이저: 파라미터 업데이트
    lr_t = learning_rate * (1 - step / num_steps)  # 선형 학습률 감쇠
    for i, p in enumerate(params):
        m_buf[i] = beta1 * m_buf[i] + (1 - beta1) * p.grad
        v_buf[i] = beta2 * v_buf[i] + (1 - beta2) * p.grad ** 2
        m_hat = m_buf[i] / (1 - beta1 ** (step + 1))  # 편향 보정
        v_hat = v_buf[i] / (1 - beta2 ** (step + 1))
        p.data -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0  # 그래디언트 초기화

    # 진행 상황 출력
    elapsed = time.time() - t_start
    if step % print_every == 0 or step == num_steps - 1:
        steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
        print(f"  step {step+1:5d}/{num_steps} | loss {loss.data:.4f} | "
              f"lr {lr_t:.6f} | {steps_per_sec:.1f} steps/s")

elapsed = time.time() - t_start
print(f"\n✅ 학습 완료! ({elapsed:.1f}초, 최종 loss: {loss.data:.4f})")

# ──────────────────────────────────────────────
# [8] 모델 저장
# ──────────────────────────────────────────────

def save_model(path='model.json'):
    """모델 파라미터를 JSON으로 저장"""
    data = {
        'config': {
            'n_layer': n_layer, 'n_embd': n_embd,
            'block_size': block_size, 'n_head': n_head,
            'vocab_size': vocab_size,
        },
        'state_dict': {
            name: [[v.data for v in row] for row in mat]
            for name, mat in state_dict.items()
        }
    }
    with open(path, 'w') as f:
        json.dump(data, f)
    print(f"💾 모델 저장: {path}")

save_model()

# ──────────────────────────────────────────────
# [9] 추론: 학습된 모델로 텍스트 생성
# ──────────────────────────────────────────────

temperature = float(os.environ.get('TEMPERATURE', '0.5'))
num_samples = int(os.environ.get('NUM_SAMPLES', '20'))

print(f"\n--- 🎲 추론 (새로운 텍스트 생성, temperature={temperature}) ---")
for sample_idx in range(num_samples):
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    token_id = BOS
    sample = []
    for pos_id in range(block_size):
        logits = gpt(token_id, pos_id, keys, values)
        # temperature로 출력 다양성 조절
        probs = softmax([l / temperature for l in logits])
        # 확률에 따라 다음 토큰 샘플링
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break  # BOS 토큰이 나오면 문서 종료
        sample.append(uchars[token_id])
    print(f"  샘플 {sample_idx+1:2d}: {''.join(sample)}")

print("\n🎉 완료! 모델이 model.json에 저장되었습니다.")
print("   - 다른 데이터로 학습하려면: input.txt를 교체 후 다시 실행")
print("   - 하이퍼파라미터 조정: N_LAYER=2 N_EMBD=32 python microgpt.py")
print("   - temperature 조정: TEMPERATURE=0.8 python microgpt.py")
