"""
generate.py – 저장된 MicroGPT 모델로 텍스트 생성
=================================================
사용법:
  python generate.py                          # 기본 설정
  python generate.py --temperature 0.8        # 더 창의적
  python generate.py --temperature 0.3        # 더 보수적
  python generate.py --num_samples 50         # 50개 샘플 생성
  python generate.py --model model.json       # 다른 모델 파일
"""

import json
import math
import random
import argparse


class Value:
    """추론 전용 Value (순전파만, grad 불필요)"""
    __slots__ = ('data',)
    def __init__(self, data):
        self.data = data
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data)
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data)
    def __pow__(self, other): return Value(self.data**other)
    def exp(self): return Value(math.exp(self.data))
    def relu(self): return Value(max(0, self.data))
    def __neg__(self):       return self * -1
    def __radd__(self, o):   return self + o
    def __sub__(self, o):    return self + (-o)
    def __rsub__(self, o):   return o + (-self)
    def __rmul__(self, o):   return self * o
    def __truediv__(self, o):  return self * o**-1
    def __rtruediv__(self, o): return o * self**-1


def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def load_model(path='model.json'):
    """모델과 토크나이저 로딩"""
    with open(path, 'r') as f:
        data = json.load(f)
    config = data['config']
    # state_dict를 Value 객체로 변환
    state_dict = {}
    for name, mat in data['state_dict'].items():
        state_dict[name] = [[Value(v) for v in row] for row in mat]

    # 토크나이저 로딩
    with open('tokenizer.json', 'r', encoding='utf-8') as f:
        tok_data = json.load(f)

    return config, state_dict, tok_data['chars']


def gpt_forward(token_id, pos_id, keys, values, state_dict, config):
    """GPT 순전파 (microgpt.py의 gpt 함수와 동일)"""
    n_layer = config['n_layer']
    n_head = config['n_head']
    n_embd = config['n_embd']
    head_dim = n_embd // n_head

    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    logits = linear(x, state_dict['lm_head'])
    return logits


def generate(config, state_dict, uchars, temperature=0.5, prompt=""):
    """텍스트 하나 생성"""
    n_layer = config['n_layer']
    block_size = config['block_size']
    vocab_size = config['vocab_size']
    BOS = vocab_size - 1

    keys = [[] for _ in range(n_layer)]
    values = [[] for _ in range(n_layer)]

    # 프롬프트가 있으면 먼저 처리
    if prompt:
        tokens = [BOS] + [uchars.index(ch) for ch in prompt if ch in uchars]
        for pos_id, token_id in enumerate(tokens[:-1]):
            gpt_forward(token_id, pos_id, keys, values, state_dict, config)
        token_id = tokens[-1]
        start_pos = len(tokens) - 1
    else:
        token_id = BOS
        start_pos = 0

    sample = list(prompt) if prompt else []
    for pos_id in range(start_pos, block_size):
        logits = gpt_forward(token_id, pos_id, keys, values, state_dict, config)
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        if token_id == BOS:
            break
        sample.append(uchars[token_id])

    return ''.join(sample)


def main():
    parser = argparse.ArgumentParser(description='MicroGPT 텍스트 생성기')
    parser.add_argument('--model', default='model.json', help='모델 파일 경로')
    parser.add_argument('--temperature', type=float, default=0.5,
                        help='샘플링 온도 (0.1~2.0, 높을수록 다양)')
    parser.add_argument('--num_samples', type=int, default=20, help='생성할 샘플 수')
    parser.add_argument('--prompt', type=str, default='', help='시작 프롬프트')
    args = parser.parse_args()

    print(f"📂 모델 로딩: {args.model}")
    config, state_dict, uchars = load_model(args.model)
    print(f"⚙️  설정: {config}")
    print(f"🌡️  temperature: {args.temperature}")
    print()

    print(f"--- 🎲 텍스트 생성 ({args.num_samples}개 샘플) ---")
    for i in range(args.num_samples):
        text = generate(config, state_dict, uchars,
                       temperature=args.temperature, prompt=args.prompt)
        print(f"  {i+1:3d}: {text}")


if __name__ == '__main__':
    main()
