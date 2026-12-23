"""Shared word and character features for the neural request encoder."""

import re
from zlib import crc32

BUCKETS = 32768
LIMIT = 48


def words(text):
    return re.findall(r"[a-z_][a-z_0-9]*|\d+", text.lower())[:LIMIT]


def features(word):
    marked = "^" + word + "$"
    # Mix exact words with spelling evidence. No unknown-word bucket is needed.
    grams = [marked[i : i + 3] for i in range(len(marked) - 2)] or [marked]
    if len(grams) > 6:
        grams = grams[:3] + grams[-3:]
    keys = ["@" + word, "@" + word] + grams
    return [1 + crc32(t.encode()) % (BUCKETS - 1) for t in keys] + [0] * (8 - len(keys))
