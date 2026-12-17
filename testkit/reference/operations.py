"""Works out the answers that the CPU reference must give.

Everything is calculated in double precision from the published formulas, in
the layout of the official model code (Hugging Face Transformers,
models/qwen3_5/modeling_qwen3_5.py, Apache-2.0). Nothing here comes from
Varangian's own calculations. Only weights that are rounded in storage, such as
the 16-bit attention cache, are rounded here too.
"""

import io
import json
import pathlib
import struct
import subprocess
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "expected"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0, x)


def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) * weight


def l2_norm(x, eps=1e-6):
    return x / np.sqrt(np.sum(x**2, axis=-1, keepdims=True) + eps)


def rope(x, positions, dims, base, sections):
    """x: [tokens, heads, head_dim]. The three-part formula, where every part
    gets the same position, as it does for text."""
    freq = 1 / base ** (np.arange(0, dims, 2) / dims)
    parts = np.stack([np.outer(positions, freq)] * 3)  # time, height, width
    angles = parts[0].copy()
    for part, offset in ((1, 1), (2, 2)):
        index = slice(offset, sections[part] * 3, 3)
        angles[:, index] = parts[part][:, index]
    angles = np.concatenate([angles, angles], axis=-1)[:, None, :]
    turned, rest = x[..., :dims], x[..., dims:]
    a, b = np.split(turned, 2, axis=-1)
    turned = turned * np.cos(angles) + np.concatenate([-b, a], axis=-1) * np.sin(angles)
    return np.concatenate([turned, rest], axis=-1)


def attention(q, k, v):
    """q: [tokens, heads, dim], k and v: [tokens, kv_heads, dim]."""
    k, v = (x.astype(np.float16).astype(np.float64) for x in (k, v))
    repeat = q.shape[1] // k.shape[1]
    k, v = np.repeat(k, repeat, axis=1), np.repeat(v, repeat, axis=1)
    weights = np.einsum("thd,shd->hts", q, k) / np.sqrt(q.shape[2])
    weights[:, np.triu(np.ones(weights.shape[1:], bool), 1)] = -np.inf
    weights = np.exp(weights - weights.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return np.einsum("hts,shd->thd", weights, v)


def causal_conv(x, kernel):
    """x: [tokens, channels], kernel: [channels, size]."""
    size = kernel.shape[1]
    padded = np.vstack([np.zeros((size - 1, x.shape[1])), x])
    return np.stack([np.sum(padded[t:t + size].T * kernel, axis=1) for t in range(len(x))])


def gated_delta(q, k, v, beta, log_decay):
    """The official update, with neighbouring value heads sharing a key head.
    q and k are already normalized. v: [tokens, value_heads, dim]."""
    repeat = v.shape[1] // k.shape[1]
    q, k = np.repeat(q, repeat, axis=1), np.repeat(k, repeat, axis=1)
    q = q / np.sqrt(q.shape[2])
    state = np.zeros((v.shape[1], k.shape[2], v.shape[2]))
    out = np.zeros_like(v)
    for t in range(len(v)):
        state = state * np.exp(log_decay[t])[:, None, None]
        remembered = np.sum(state * k[t][:, :, None], axis=1)
        delta = (v[t] - remembered) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        out[t] = np.sum(state * q[t][:, :, None], axis=1)
    return out


def file_order(value_heads, key_heads):
    """For each value head in a GGUF file, its number in the official model."""
    repeat = value_heads // key_heads
    return np.array([i % key_heads * repeat + i // key_heads for i in range(value_heads)])


# --- single operations ---

rng = np.random.default_rng(35)


def numbers(*shape, size=1.0):
    return rng.uniform(-size, size, shape).astype(np.float32).astype(np.float64)


def flat(x):
    return [float(v) for v in np.float32(x).ravel()]


def weight(x):
    """Sizes with the row length first, as in the file."""
    return {"shape": list(x.shape[::-1]), "data": flat(x)}


CASES = []


def case(op, inputs, output, weights=(), **settings):
    CASES.append({
        "op": op,
        **settings,
        "inputs": [{"width": x.reshape(len(x), -1).shape[1], "data": flat(x)} for x in inputs],
        "weights": [weight(w) for w in weights],
        "output": flat(output),
    })


def operations():
    tokens = 7
    x, w = numbers(tokens, 12), numbers(5, 12)
    case("mat_mul", [x], x @ w.T, [w])
    w = numbers(4)
    case("rms_norm", [x], rms_norm(x.reshape(tokens, 3, 4), w, 1e-6), [w], eps=1e-6)
    case("rms_norm", [x * 1e-3], rms_norm(x * 1e-3, np.tile(w, 3), 1e-5), [np.tile(w, 3)], eps=1e-5)
    y, w = numbers(tokens, 12), numbers(12)
    case("add", [x, y], x + y)
    case("mul", [x, y], x * y)
    case("add", [x], x + w, [w])
    case("mul", [x], x * w, [w])
    wide = np.float32(np.linspace(-60, 60, tokens * 12).reshape(tokens, 12)).astype(np.float64)
    case("silu", [wide], silu(wide))
    case("sigmoid", [wide], sigmoid(wide))
    case("softplus", [wide], softplus(wide))
    case("exp", [wide / 4], np.exp(wide / 4))
    case("l2_norm", [x], l2_norm(x.reshape(tokens, 3, 4)), group=4, eps=1e-6)
    tiny = x * 1e-3
    case("l2_norm", [tiny], l2_norm(tiny.reshape(tokens, 2, 6)), group=6, eps=1e-6)
    x = numbers(tokens, 2, 20)
    case("rope", [x], rope(x, np.arange(tokens), 16, 1e7, [3, 3, 2]), head_dim=20, dims=16, base=1e7)
    q, k, v = numbers(tokens, 4, 8, size=3), numbers(tokens, 2, 8, size=3), numbers(tokens, 2, 8)
    case("attention", [q, k, v], attention(q, k, v), heads=4, kv_heads=2, head_dim=8)
    x, w = numbers(tokens, 6), numbers(6, 4)
    case("causal_conv", [x], causal_conv(x, w), [w])
    for key_heads, value_heads in ((2, 6), (3, 3)):
        q, k = l2_norm(numbers(tokens, key_heads, 8)), l2_norm(numbers(tokens, key_heads, 8))
        v = numbers(tokens, value_heads, 8)
        beta, rate = sigmoid(numbers(tokens, value_heads)), -softplus(numbers(tokens, value_heads))
        y = gated_delta(q, k, v, beta, rate)
        order = file_order(value_heads, key_heads)
        case("gated_delta", [q, k, v[:, order], beta[:, order], np.exp(rate[:, order])], y[:, order],
             key_heads=key_heads, value_heads=value_heads, dim=8)
    x = numbers(tokens, 12)
    case("slice", [x], x.reshape(tokens, 2, 6)[..., 1:5], group=6, offset=1, len=4)
    case("select_rows", [x], x[-3:], rows=3)


# --- a whole model ---


def read_gguf(path):
    """Settings and F32 tensors, with rows last to first as NumPy has them."""
    f = io.BytesIO(pathlib.Path(path).read_bytes())

    def read(kind):
        return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))[0]

    def text():
        return f.read(read("Q")).decode()

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            inner = read("I")
            return [value(inner) for _ in range(read("Q"))]
        return read({4: "I", 5: "i", 6: "f"}[kind])

    assert f.read(4) == b"GGUF" and read("I") == 3
    tensor_count, setting_count = read("Q"), read("Q")
    settings = {}
    for _ in range(setting_count):
        key = text()
        settings[key] = value(read("I"))
    tensors = []
    for _ in range(tensor_count):
        name = text()
        shape = [read("Q") for _ in range(read("I"))]
        assert read("I") == 0, "only F32 is read here"
        tensors.append((name, shape[::-1], read("Q")))
    start = (f.tell() + 31) // 32 * 32
    weights = {}
    for name, shape, offset in tensors:
        f.seek(start + offset)
        data = np.frombuffer(f.read(4 * int(np.prod(shape))), "<f4")
        weights[name] = data.reshape(shape).astype(np.float64)
    return settings, weights


def to_official(settings, weights):
    """Undoes what the GGUF converter does, so that the model below can follow
    the official code literally."""
    s = {k.removeprefix("qwen35."): v for k, v in settings.items()}
    w = dict(weights)
    key_heads, value_heads, dim = s["ssm.group_count"], s["ssm.time_step_rank"], s["ssm.state_size"]
    order = file_order(value_heads, key_heads)
    back = np.argsort(order)
    keys = 2 * key_heads * dim

    def heads(x, size):
        """Reorders blocks of `size` rows, one block per value head."""
        return x.reshape(value_heads, size, -1)[back].reshape(x.shape)

    for name in w:
        if name.endswith("norm.weight") and "ssm_norm" not in name:
            w[name] = w[name] - 1
        elif name.endswith("ssm_a"):
            w[name] = np.log(-heads(w[name], 1))
        elif name.endswith(("ssm_dt.bias", "ssm_alpha.weight", "ssm_beta.weight")):
            w[name] = heads(w[name], 1)
        elif name.endswith("attn_gate.weight"):
            w[name] = heads(w[name], dim)
        elif name.endswith(("attn_qkv.weight", "ssm_conv1d.weight")):
            w[name] = np.vstack([w[name][:keys], heads(w[name][keys:], dim)])
        elif name.endswith("ssm_out.weight"):
            w[name] = heads(w[name].T, dim).T
    return s, w


def model(settings, weights, tokens):
    s, w = to_official(settings, weights)
    eps = s["attention.layer_norm_rms_epsilon"]
    count = len(tokens)

    def norm(x, name):
        return rms_norm(x, 1 + w[name], eps)

    def full_attention(x, p):
        heads, kv_heads, dim = s["attention.head_count"], s["attention.head_count_kv"], s["attention.key_length"]
        q, gate = np.split((x @ w[p + "attn_q.weight"].T).reshape(count, heads, 2 * dim), 2, axis=-1)
        k = (x @ w[p + "attn_k.weight"].T).reshape(count, kv_heads, dim)
        v = (x @ w[p + "attn_v.weight"].T).reshape(count, kv_heads, dim)
        place = (np.arange(count), s["rope.dimension_count"], s["rope.freq_base"], s["rope.dimension_sections"])
        q = rope(norm(q, p + "attn_q_norm.weight"), *place)
        k = rope(norm(k, p + "attn_k_norm.weight"), *place)
        y = attention(q, k, v) * sigmoid(gate)
        return y.reshape(count, -1) @ w[p + "attn_output.weight"].T

    def linear_attention(x, p):
        key_heads, value_heads, dim = s["ssm.group_count"], s["ssm.time_step_rank"], s["ssm.state_size"]
        keys = key_heads * dim
        mixed = silu(causal_conv(x @ w[p + "attn_qkv.weight"].T, w[p + "ssm_conv1d.weight"]))
        q, k, v = np.split(mixed, [keys, 2 * keys], axis=-1)
        q, k = (l2_norm(z.reshape(count, key_heads, dim)) for z in (q, k))
        beta = sigmoid(x @ w[p + "ssm_beta.weight"].T)
        rate = -np.exp(w[p + "ssm_a"]) * softplus(x @ w[p + "ssm_alpha.weight"].T + w[p + "ssm_dt.bias"])
        y = gated_delta(q, k, v.reshape(count, value_heads, dim), beta, rate)
        gate = (x @ w[p + "attn_gate.weight"].T).reshape(y.shape)
        y = rms_norm(y, w[p + "ssm_norm.weight"], eps) * silu(gate)
        return y.reshape(count, -1) @ w[p + "ssm_out.weight"].T

    x = w["token_embd.weight"][tokens]
    for layer in range(s["block_count"]):
        p = f"blk.{layer}."
        full = (layer + 1) % s["full_attention_interval"] == 0
        y = norm(x, p + "attn_norm.weight")
        x = x + (full_attention if full else linear_attention)(y, p)
        y = norm(x, p + "post_attention_norm.weight")
        y = silu(y @ w[p + "ffn_gate.weight"].T) * (y @ w[p + "ffn_up.weight"].T)
        x = x + y @ w[p + "ffn_down.weight"].T
    x = norm(x, "output_norm.weight")
    return x @ w.get("output.weight", w["token_embd.weight"]).T


def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(json.dumps(data) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    operations()
    save("operations.json", CASES)
    tokens = [104, 101, 108, 108, 111, 32, 259, 262, 264, 265, 7, 200]
    with tempfile.TemporaryDirectory() as folder:
        subprocess.check_call(["cargo", "run", "--quiet", "--package", "testkit", "--example",
                               "write_tiny", "--", folder], cwd=HERE)
        for kind in ("plain", "shared"):
            scores = model(*read_gguf(pathlib.Path(folder) / f"{kind}.gguf"), tokens)
            rows = [0, 1, 5, 11]
            save(f"model-{kind}.json", {"tokens": tokens, "rows": rows,
                                        "scores": [flat(scores[r]) for r in rows]})
            print(kind, scores.shape, scores.std())
