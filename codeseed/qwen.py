"""CodeSeed 1.3's model: a Qwen2 or Qwen3 decoder read from its config.json, model.safetensors and
tokenizer.json, the standard files of its Hugging Face repository. Written from the published
architecture, so the CLI needs no transformers library."""

import json
import math
import struct

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from .neural import THREADS, Completion, looped

# safetensors dtypes, read through numpy types of the same width
DTYPES = {"BF16": (np.int16, torch.bfloat16), "F16": (np.float16, None), "F32": (np.float32, None)}


def stuck(tokens, longest=4, copies=24):
    """Whether the output ends in one tiny stretch, such as a symbol and a space, repeated many times.
    looped() lets stretches of four or fewer distinct tokens pass, because code repeats short runs."""
    for period in range(1, longest + 1):
        tail = tokens[-period:]
        if len(tokens) >= period * copies and all(
            tokens[len(tokens) - (i + 1) * period : len(tokens) - i * period] == tail for i in range(1, copies)
        ):
            return True
    return False


def read_safetensors(path):
    """Float32 tensors from a .safetensors file: an 8-byte header size, a JSON header, then raw data."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="c", offset=8 + size)  # copy-on-write: writable, never copied
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        numpy_type, view = DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        t = torch.from_numpy(data[start:end].view(numpy_type))
        out[name] = (t.view(view) if view else t).float().reshape(info["shape"])
    return out


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.heads, self.kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        self.dim = c.get("head_dim") or d // self.heads
        qwen3 = c["model_type"] == "qwen3"
        bias = c.get("attention_bias", not qwen3)  # Qwen2 has q, k and v biases; Qwen3 normalizes q and k instead
        self.q_proj = nn.Linear(d, self.heads * self.dim, bias=bias)
        self.k_proj = nn.Linear(d, self.kv * self.dim, bias=bias)
        self.v_proj = nn.Linear(d, self.kv * self.dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.dim, d, bias=False)
        if qwen3:
            self.q_norm = RMSNorm(self.dim, c["rms_norm_eps"])
            self.k_norm = RMSNorm(self.dim, c["rms_norm_eps"])

    def forward(self, x, cos, sin, past):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.dim)
        k = self.k_proj(x).view(b, n, self.kv, self.dim)
        v = self.v_proj(x).view(b, n, self.kv, self.dim).transpose(1, 2)
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = rotate(q.transpose(1, 2), cos, sin), rotate(k.transpose(1, 2), cos, sin)
        if past is not None:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        p = k.shape[2] - n
        # New tokens see every cached one and the new ones before them.
        mask = None if n == 1 else torch.ones(n, p + n, dtype=torch.bool).tril(p)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1)), (k, v)


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, inner = c["hidden_size"], c["intermediate_size"]
        self.gate_proj = nn.Linear(d, inner, bias=False)
        self.up_proj = nn.Linear(d, inner, bias=False)
        self.down_proj = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c)
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])

    def forward(self, x, cos, sin, past):
        h, state = self.self_attn(self.input_layernorm(x), cos, sin, past)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), state


class Qwen(nn.Module):
    """Module names follow the published weights, so they load without renaming."""

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["num_hidden_layers"]))
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        if not c.get("tie_word_embeddings", True):
            self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        # transformers 5 saves the RoPE base under rope_parameters, older versions at the top level.
        theta = c.get("rope_theta") or c.get("rope_parameters", {}).get("rope_theta", 10000.0)
        self.register_buffer("inv_freq", 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim), persistent=False)

    def forward(self, ids, cache=None):
        """Logits for every new token, and the updated cache of keys and values."""
        start = 0 if cache is None else cache[0][0].shape[2]
        freqs = torch.outer(torch.arange(start, start + ids.shape[1]).float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), -1)
        cos, sin = emb.cos(), emb.sin()
        x = self.embed_tokens(ids)
        states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, cos, sin, None if cache is None else cache[i])
            states.append(state)
        head = self.lm_head.weight if hasattr(self, "lm_head") else self.embed_tokens.weight
        return F.linear(self.norm(x), head), states


class Text:
    """The tokenizer, shared by the CLI and training/kaggle/v13, so both read text the same way."""

    def __init__(self, tokenizer):
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.special = {t.content for t in self.tok.get_added_tokens_decoder().values()}

    def plain(self, text):
        """Untrusted text, such as a request, a file or a tool result, with control tokens broken apart,
        so it can't end a message or fake a tool call."""
        for token in self.special:
            text = text.replace(token, token[0] + " " + token[1:])
        return text

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids


class Engine:
    """Runs a conversation, keeping the cache of the tokens it has already read between turns."""

    def __init__(self, config, weights, tokenizer):
        torch.set_num_threads(THREADS)
        c = json.loads(open(config, encoding="utf8").read())
        self.net = Qwen(c).eval()
        state = {k.removeprefix("model."): v for k, v in read_safetensors(weights).items()}
        if c.get("tie_word_embeddings", True):
            state.pop("lm_head.weight", None)
        self.net.load_state_dict(state)
        self.text = Text(tokenizer)
        self.tok, self.plain, self.encode = self.text.tok, self.text.plain, self.text.encode
        self.stops = {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")} - {None}
        self.context = min(c.get("max_position_embeddings", 4096), 8192)
        self.ids, self.cache = [], None

    @torch.inference_mode()
    def generate(self, ids, limit=512, shown=None):
        """Greedy decoding after the prompt ids, reusing the cache for the longest prefix already read.
        shown(text) gets each new piece of text as it is decoded."""
        if len(ids) + 16 > self.context:
            raise ValueError("This conversation is too long for the model. Start a new one with /clear.")
        same = next((i for i, (a, b) in enumerate(zip(ids, self.ids)) if a != b), min(len(ids), len(self.ids)))
        same = min(same, len(ids) - 1)  # at least one token goes in, to get the next token's logits
        cache = None if not same else [(k[:, :, :same], v[:, :, :same]) for k, v in self.cache]
        self.ids, self.cache = [], None  # until the new cache is complete, nothing is cached
        logits, cache = self.net(torch.tensor([ids[same:]]), cache)
        seen, generated, losses, ended, repeated, text = list(ids), [], [], False, False, ""
        try:
            for _ in range(min(limit, self.context - len(ids))):
                token = int(logits[0, -1].argmax())
                losses.append(-float(logits[0, -1].log_softmax(0)[token]))
                if token in self.stops:
                    ended = True
                    break
                generated.append(token)
                if shown:
                    new = self.tok.decode(generated)
                    if not new.endswith("\ufffd"):  # wait for the rest of a multi-byte character
                        shown(new[len(text) :])
                        text = new
                if looped(generated) or stuck(generated):
                    repeated = True
                    break
                logits, cache = self.net(torch.tensor([[token]]), cache)
                seen.append(token)
        finally:
            # Ctrl+C can stop between those two lines, so keep the cache only when it matches.
            if cache[0][0].shape[2] == len(seen):
                self.ids, self.cache = seen, cache
        return Completion(self.tok.decode(generated), ended, sum(losses) / len(losses) if losses else math.inf,
                          len(generated), repeated)
