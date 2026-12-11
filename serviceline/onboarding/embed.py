"""Embeddings.

`TfidfHashEmbedder` is a *lexical* embedder: it matches on shared words and word pairs, not on meaning, so it
cannot tell that "juice" and "beverage" are related. It needs no network and no API key, which keeps the pipeline
runnable and testable offline. Anything that implements `Embedder` (a neural model behind an API, for example) can be
swapped in without touching the store or the extractors.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

_STOP = {"the", "a", "an", "of", "to", "and", "or", "is", "are", "we", "our", "for", "in", "on", "at", "by", "it",
         "that", "this", "with", "be", "as", "if", "do", "not"}


class Embedder(Protocol):
    dim: int

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _tokens(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9$]+", text.lower()) if w not in _STOP]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]  # unigrams plus bigrams


def _bucket(tok: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "big") % dim


class TfidfHashEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self._idf: dict[int, float] = {}
        self._n = 0

    def fit(self, texts: list[str]) -> None:
        df: Counter[int] = Counter()
        for t in texts:
            df.update({_bucket(tok, self.dim) for tok in _tokens(t)})
        self._n = len(texts)
        self._idf = {b: math.log((1 + self._n) / (1 + c)) + 1 for b, c in df.items()}

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        default_idf = math.log(1 + self._n) + 1  # a word never seen in the corpus is very specific
        for t in texts:
            vec = [0.0] * self.dim
            for tok, tf in Counter(_tokens(t)).items():
                b = _bucket(tok, self.dim)
                vec[b] += (1 + math.log(tf)) * self._idf.get(b, default_idf)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out
