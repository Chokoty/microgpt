"""
app.py – Gradio 웹 데모 for MicroGPT
=====================================
사용법: python app.py
브라우저에서 http://localhost:7860 접속
"""

import json
import math
import random

try:
    import gradio as gr
except ImportError:
    print("❌ Gradio가 설치되지 않았습니다.")
    print("   설치: pip install gradio")
    exit(1)


# ── 추론 전용 Value (grad 불필요) ──

class Value:
    __slots__ = ('data',)
    def __init__(self, data): self.data = data
    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data + o.data)
    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        return Value(self.data * o.data)
    def __pow__(self, o): return Value(self.data**o)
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
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]


# ── 모델 로딩 ──

def load_model(path='model.json'):
    with open(path, 'r') as f:
        data = json.load(f)
    config = data['config']
    sd = {name: [[Value(v) for v in row] for row in mat]
          for name, mat in data['state_dict'].items()}
    with open('tokenizer.json', 'r', encoding='utf-8') as f:
        tok_data = json.load(f)
    return config, sd, tok_data['chars']


def gpt_forward(token_id, pos_id, keys, values, sd, cfg):
    n_layer, n_head = cfg['n_layer'], cfg['n_head']
    head_dim = cfg['n_embd'] // n_head

    x = [t + p for t, p in zip(sd['wte'][token_id], sd['wpe'][pos_id])]
    x = rmsnorm(x)

    for li in range(n_layer):
        xr = x; x = rmsnorm(x)
        q = linear(x, sd[f'layer{li}.attn_wq'])
        k = linear(x, sd[f'layer{li}.attn_wk'])
        v = linear(x, sd[f'layer{li}.attn_wv'])
        keys[li].append(k); values[li].append(v)
        xa = []
        for h in range(n_head):
            hs = h * head_dim
            qh = q[hs:hs+head_dim]
            kh = [ki[hs:hs+head_dim] for ki in keys[li]]
            vh = [vi[hs:hs+head_dim] for vi in values[li]]
            al = [sum(qh[j]*kh[t][j] for j in range(head_dim)) / head_dim**0.5
                  for t in range(len(kh))]
            aw = softmax(al)
            xa.extend([sum(aw[t]*vh[t][j] for t in range(len(vh)))
                       for j in range(head_dim)])
        x = linear(xa, sd[f'layer{li}.attn_wo'])
        x = [a+b for a, b in zip(x, xr)]
        xr = x; x = rmsnorm(x)
        x = [xi.relu() for xi in linear(x, sd[f'layer{li}.mlp_fc1'])]
        x = linear(x, sd[f'layer{li}.mlp_fc2'])
        x = [a+b for a, b in zip(x, xr)]

    return linear(x, sd['lm_head'])


def generate_text(prompt, temperature, num_samples, cfg, sd, uchars):
    results = []
    vocab_size = cfg['vocab_size']
    BOS = vocab_size - 1
    n_layer = cfg['n_layer']
    block_size = cfg['block_size']

    for _ in range(num_samples):
        keys = [[] for _ in range(n_layer)]
        vals = [[] for _ in range(n_layer)]

        if prompt:
            tokens = [BOS] + [uchars.index(ch) for ch in prompt if ch in uchars]
            for pos_id, tid in enumerate(tokens[:-1]):
                gpt_forward(tid, pos_id, keys, vals, sd, cfg)
            token_id = tokens[-1]
            start_pos = len(tokens) - 1
        else:
            token_id = BOS
            start_pos = 0

        sample = list(prompt) if prompt else []
        for pos_id in range(start_pos, block_size):
            logits = gpt_forward(token_id, pos_id, keys, vals, sd, cfg)
            probs = softmax([l / temperature for l in logits])
            token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
            if token_id == BOS:
                break
            sample.append(uchars[token_id])
        results.append(''.join(sample))

    return '\n'.join(f"{i+1:3d}: {r}" for i, r in enumerate(results))


# ── Gradio 인터페이스 ──

print("📂 모델 로딩 중...")
try:
    cfg, sd, uchars = load_model('model.json')
    model_loaded = True
    model_info = (f"✅ 모델 로딩 완료\n"
                  f"  n_layer={cfg['n_layer']}, n_embd={cfg['n_embd']}, "
                  f"n_head={cfg['n_head']}, block_size={cfg['block_size']}\n"
                  f"  vocab_size={cfg['vocab_size']}")
    print(model_info)
except FileNotFoundError:
    model_loaded = False
    model_info = "❌ model.json을 찾을 수 없습니다. 먼저 python microgpt.py로 학습하세요."
    print(model_info)


def run_generation(prompt, temperature, num_samples):
    if not model_loaded:
        return "❌ 모델이 로딩되지 않았습니다. 먼저 학습을 실행하세요."
    try:
        return generate_text(prompt, temperature, int(num_samples), cfg, sd, uchars)
    except Exception as e:
        return f"❌ 오류: {str(e)}"


with gr.Blocks(title="MicroGPT", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 MicroGPT – 미니멀 GPT 텍스트 생성기")
    gr.Markdown(model_info if model_loaded else
                "⚠️ 먼저 `python microgpt.py`로 학습을 실행한 후 이 앱을 실행하세요.")

    with gr.Row():
        with gr.Column(scale=1):
            prompt_input = gr.Textbox(label="프롬프트 (선택)", placeholder="시작 문자 입력...")
            temp_slider = gr.Slider(0.1, 2.0, value=0.5, step=0.1, label="Temperature")
            num_slider = gr.Slider(1, 50, value=10, step=1, label="생성 개수")
            gen_btn = gr.Button("🎲 생성", variant="primary")

        with gr.Column(scale=2):
            output = gr.Textbox(label="생성 결과", lines=15, interactive=False)

    gen_btn.click(run_generation, inputs=[prompt_input, temp_slider, num_slider], outputs=output)

demo.launch()
