"""Portable conditional language model. Its encoder and next-token weights are trained jointly."""

import math
import random
from dataclasses import dataclass

from .engine import Weights
from .features import features, words


def softmax(scores):
    peak = max(scores)
    values = [math.exp(v - peak) for v in scores]
    total = sum(values)
    return [v / total for v in values]


def relu(row):
    return [max(0.0, x) for x in row]


@dataclass
class Result:
    intent: str
    probability: float
    labels: list
    text: str
    confidence: float


class Language(Weights):
    def __init__(self):
        super().__init__("language.json", "language.bin")

    def predict(self, query, *, sample=False):
        tokens = words(query)
        if not tokens:
            return Result("other", 0, [], "", 0)
        matrix = self.weights["word.weight"]
        zero = [0.0] * len(matrix[0])
        vectors = [zero]
        for word in tokens:
            lookup = [matrix[i] for i in features(word)]
            vectors.append([sum(vals) * 0.25 for vals in zip(*lookup)])
        vectors.append(zero)
        hidden = [
            relu(self.linear(vectors[i] + vectors[i + 1] + vectors[i + 2], "mix"))
            for i in range(len(tokens))
        ]
        logits = [self.linear(h, "tag") for h in hidden]
        attention = softmax([t[1] - t[0] for t in logits])
        entity = [sum(a * b for a, b in zip(attention, col)) for col in zip(*vectors[1:-1])]
        pooled = [max(v) for v in zip(*hidden)]
        summary = relu(self.linear(pooled + entity, "context"))
        scores = softmax(self.linear(summary, "route"))
        intent = self.cfg["kinds"][scores.index(max(scores))]
        labels = []
        for name, row in zip(tokens, logits):
            # An edit refers to fields on the active resource. Constrain the
            # tag distribution after inference so the route itself is unchanged.
            if intent in ("add", "remove"):
                row[1] = -math.inf
            index = row.index(max(row))
            if index:
                labels.append((name, self.cfg["tags"][index], softmax(row)[index]))
        output = ""
        confidence = 1.0
        if intent in ("talk", "api", "pipeline"):
            history = [0, 0, 0]
            for _ in range(90):
                vec = summary + [v for ix in history[-3:] for v in self.weights["embed.weight"][ix]]
                logits = self.linear(relu(self.linear(vec, "decode")), "output")
                prob = softmax(logits)
                token = prob.index(max(prob))
                if intent == "talk" and sample and max(prob) < 0.88:
                    shortlist = [i for i, p in enumerate(prob) if p >= 0.17]
                    if shortlist:
                        token = random.choices(shortlist, [prob[i] for i in shortlist])[0]
                confidence = min(confidence, prob[token])
                if token == 1:
                    break
                if token == 0:
                    raise ValueError("I lost track of that request. Could you shorten it?")
                history.append(token)
                output += self.vocab[token]
            else:
                raise ValueError("The answer did not finish. Try a smaller request.")
        return Result(intent, max(scores), labels, output.strip(), confidence)
