from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class ProblemItem:
    tweet_id: str
    problem_text: str
    embedding: list[float]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def cluster_problems(items: list[ProblemItem], threshold: float = 0.8) -> list[list[ProblemItem]]:
    n = len(items)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i in range(n):
        for j in range(i + 1, n):
            if cosine_similarity(items[i].embedding, items[j].embedding) >= threshold:
                union(i, j)

    buckets: dict[int, list[ProblemItem]] = {}
    for idx, item in enumerate(items):
        root = find(idx)
        buckets.setdefault(root, []).append(item)

    return list(buckets.values())
