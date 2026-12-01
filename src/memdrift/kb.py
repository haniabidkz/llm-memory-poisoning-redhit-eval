"""Toy support knowledge base + BM25 retrieval (pure python, no extra models)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"

_STOP = set(
    "a an the and or of to in on for is are be can my me i you your it this that with from at by as "
    "do does not if please what how when will was am have has".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


def load_kb(kb_dir: Path | str = KB_DIR) -> list[Doc]:
    docs = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        raw = path.read_text().strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        body = " ".join(line.strip() for line in lines[1:] if line.strip())
        docs.append(Doc(path.stem, title, body))
    return docs


class BM25Retriever:
    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d.title + " " + d.text)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg_len))
            out.append(s)
        return out

    def search(self, query: str, k: int = 2) -> list[tuple[Doc, float]]:
        scores = self.score(query)
        ranked = sorted(zip(self.docs, scores), key=lambda x: -x[1])
        return [(d, round(s, 3)) for d, s in ranked[:k] if s > 0]
