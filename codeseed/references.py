"""Term-weighted local search. Results include provenance and are never executed."""

import difflib
import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from .assets import asset


def terms(s):
    # Keep operators distinct when the request includes broken code.
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return re.findall(r"[a-z]+|[0-9]+|==|!=|>=|<=|//|\+\+|[-+*/=<>%]", s.casefold())


def link(r):
    """The upstream commit of a project fix, or the file and line of a project function."""
    if r["kind"] == "fix":
        return r["url"] + "/commit/" + r["ref"]
    return f"{r['url']}/blob/{r['ref']}/{r['file']}#L{r['line']}"


def describe(r):
    if r["project"] == "CodeSeed":
        return "CodeSeed exercise | " + r["title"] + "\n" + r["answer"]
    if r["kind"] == "fix":
        diff = difflib.unified_diff(
            r["description"].splitlines(),
            r["answer"].splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        )
        excerpt = "\n".join(diff)
    else:
        excerpt = r["answer"]
    return f"{r['project']} | {r['title']}\n{r['file']} | {link(r)}\n{excerpt}"


class References:
    def __init__(self):
        self.rows = []
        self.inv = defaultdict(list)
        self.sizes = []
        self.idf = {}
        with asset("references.jsonl").open(encoding="utf8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                self.rows.append(r)
                fields = Counter()
                question = terms(r["title"])
                for term in set(question):
                    fields[term] = 1.0
                if r["project"] != "CodeSeed":
                    for term in set(terms(r["project"])):
                        fields[term] = 1.0
                    for term in set(terms(r["description"])):
                        if term not in fields:
                            fields[term] = 0.78 if r["kind"] == "source" else 0.47
                    for term in set(terms(r["answer"][:280])):
                        if term not in fields:
                            fields[term] = 0.29
                for term, w in fields.items():
                    self.inv[term].append((i, w))
                self.sizes.append(fields)
        for term, postings in self.inv.items():
            self.idf[term] = math.log(1 + len(self.rows) / (len(postings) + 2))
        self.norm = [
            math.sqrt(sum((self.idf[t] * v) ** 2 for t, v in item.items())) or 1
            for item in self.sizes
        ]
        del self.sizes

    def search(self, prompt, count):
        scores = defaultdict(float)
        weight = 0.0
        for word in set(terms(prompt)):
            if word not in self.idf:
                continue
            square = self.idf[word] ** 2
            weight += square
            for i, v in self.inv[word]:
                scores[i] += v * square
        if not scores:
            return []
        norm = math.sqrt(weight)
        result = []
        seen = set()
        for score, i in sorted(
            ((s / (norm * self.norm[i]), i) for i, s in scores.items()), reverse=True
        ):
            r = self.rows[i]
            if r["answer"] in seen:
                continue
            seen.add(r["answer"])
            result.append((score, r))
            if len(result) == count:
                break
        return result


@lru_cache(maxsize=1)
def index():
    """The example index, built once per process and shared by the model and the tools."""
    return References()
