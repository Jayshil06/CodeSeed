"""Decoder-only Transformer with a tied language head and incremental decoding."""

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, SEP, EOS = range(4)
CONTEXT = 256
WIDTH = 256
HEADS = 8
DEPTH = 6


class Block(nn.Module):
    def __init__(self, width=WIDTH, heads=HEADS, dropout=0.06):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ln2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(approximate="tanh"), nn.Linear(width * 4, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, past=None):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.ln1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        )
        if past is not None:
            if n != 1:
                raise ValueError("Use one token for cached decoding.")
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.drop(self.proj(att.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.ff(self.ln2(x))), (k, v)


class Transformer(nn.Module):
    """The defaults are the original 6-layer model. CodeSeed 1 stores its sizes in the checkpoint."""

    def __init__(self, vocab, width=WIDTH, depth=DEPTH, heads=HEADS, context=CONTEXT, dropout=0.06):
        super().__init__()
        self.config = dict(width=width, depth=depth, heads=heads, context=context)
        self.context = context
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=0.02)
                if getattr(mod, "bias", None) is not None:
                    nn.init.zeros_(mod.bias)
        for blk in self.blocks:
            for w in (blk.ff[2].weight, blk.proj.weight):
                nn.init.normal_(w, std=0.02 / (2 * depth) ** 0.5)

    def encode(self, ids, cache=None):
        offset = 0 if cache is None else cache[0][0].shape[2]
        x = self.token(ids) + self.position.weight[offset : offset + ids.shape[1]]
        states = []
        for i, layer in enumerate(self.blocks):
            x, state = layer(x, None if cache is None else cache[i])
            states.append(state)
        return self.norm(x), states

    def forward(self, ids, mask):
        x, _ = self.encode(ids)
        return F.linear(x[mask], self.token.weight)

    def step(self, ids, cache=None):
        x, states = self.encode(ids, cache)
        return F.linear(x[:, -1], self.token.weight), states
