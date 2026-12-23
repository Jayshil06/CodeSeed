"""CPU inference from the exported checkpoint using only the standard library."""

import json
import math
import operator
import re
import sys
from array import array
from importlib.resources import files


def dot(a, b):
    return sum(map(operator.mul, a, b))


dot = getattr(math, "sumprod", dot)


class Weights:
    def __init__(self, config, data_file):
        assets = files("codeseed")
        cfg = self.cfg = json.loads((assets / config).read_text(encoding="utf8"))
        self.vocab = cfg["vocab"]
        raw = array("f")
        raw.frombytes((assets / data_file).read_bytes())
        if sys.byteorder != "little":
            raw.byteswap()
        self.weights = {}
        pos = 0
        for name, shape in cfg["sizes"].items():
            size = math.prod(shape)
            data = raw[pos : pos + size]
            pos += size
            if len(shape) == 2:
                data = [data[i : i + shape[1]].tolist() for i in range(0, size, shape[1])]
            self.weights[name] = data
        if len(raw) != pos:
            raise ValueError("The weight file and configuration do not match.")

    def linear(self, x, name):
        W = self.weights[name + ".weight"]
        return [dot(row, x) + bias for row, bias in zip(W, self.weights[name + ".bias"])]


class Decoder(Weights):
    def __init__(self):
        super().__init__("config.json", "weights.bin")
        self.indices = {token: i for i, token in enumerate(self.vocab)}
        self.regex = re.compile(self.cfg["pattern"])
        self.width = self.cfg["width"]
        self.depth = self.cfg["depth"]
        self.limit = self.cfg["limit"]

    def tokens(self, text):
        text = text.strip().lower().rstrip("?.").replace('"', "'")
        return [t for t in self.regex.findall(text) if not t.isspace()]

    def norm(self, x, name):
        mean = sum(x) / len(x)
        scale = 1 / math.sqrt(sum((v - mean) ** 2 for v in x) / len(x) + 1e-5)
        return [
            (v - mean) * scale * w + b
            for v, w, b in zip(x, self.weights[name + ".weight"], self.weights[name + ".bias"])
        ]

    def attend(self, qkv, cache):
        d = self.width
        size = d // self.cfg["heads"]
        cache.append((qkv[d : d * 2], qkv[d * 2 :]))
        out = []
        for start in range(0, d, size):
            end = start + size
            q = qkv[start:end]
            scores = [dot(q, k[start:end]) / math.sqrt(size) for k, _ in cache]
            top = max(scores)
            exp = [math.exp(s - top) for s in scores]
            denom = sum(exp)
            probs = [p / denom for p in exp]
            values = [v[start:end] for _, v in cache]
            out.extend(dot(probs, col) for col in zip(*values))
        return out

    def step(self, token, pos, caches):
        x = list(
            map(
                operator.add,
                self.weights["token.weight"][token],
                self.weights["position.weight"][pos],
            )
        )
        for i in range(self.depth):
            name = f"blocks.{i}."
            qkv = self.linear(self.norm(x, name + "norm1"), name + "qkv")
            projection = self.linear(self.attend(qkv, caches[i]), name + "project")
            x = list(map(operator.add, x, projection))
            h = self.linear(self.norm(x, name + "norm2"), name + "expand")
            h = [0.5 * z * (1 + math.tanh(0.7978845608028654 * (z + 0.044715 * z**3))) for z in h]
            x = list(map(operator.add, x, self.linear(h, name + "contract")))
        return x

    def generate(self, text):
        pieces = self.tokens(text)
        if not 1 <= len(pieces) <= self.limit:
            raise ValueError(f"I can read 1 to {self.limit} prompt tokens. Try a smaller function.")
        ids = [1] + [self.indices.get(t, 4) for t in pieces] + [2]
        caches = [[] for _ in range(self.depth)]
        for pos, token in enumerate(ids):
            x = self.step(token, pos, caches)
        output = []
        for pos in range(len(ids), self.cfg["context"]):
            hidden = self.norm(x, "norm")
            logits = [dot(row, hidden) for row in self.weights["token.weight"]]
            token = logits.index(max(logits))
            if token == 3:
                return "".join(output)
            if token < 5:
                raise ValueError("I couldn't finish that answer. Try a more specific request.")
            output.append(self.vocab[token])
            x = self.step(token, pos, caches)
        raise ValueError("I reached the context limit. Please narrow the task.")
