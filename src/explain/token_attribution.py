from __future__ import annotations

import re
from typing import Any, Dict, List


def build_occluded_texts(text: str) -> List[tuple[str, str]]:
    """Create (token, text_with_token_removed) pairs for leave-one-word-out occlusion."""
    tokens = list(re.finditer(r"\b\w+\b", text))
    pairs: List[tuple[str, str]] = []
    for m in tokens:
        token = m.group(0)
        occluded = (text[: m.start()] + text[m.end() :]).strip()
        occluded = re.sub(r"\s{2,}", " ", occluded)
        pairs.append((token, occluded if occluded else "[EMPTY]"))
    return pairs


def compute_token_attributions(text: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Fallback heuristic token importance when model occlusion is unavailable."""
    tokens = re.findall(r"\b\w+\b", text)
    if not tokens:
        return []
    attributions = []
    total_len = len(text) + 1e-5
    for token in tokens:
        score = max(0.01, round(len(token) / total_len, 4))
        attributions.append({"word": token, "importance_score": score})
    return sorted(attributions, key=lambda x: x["importance_score"], reverse=True)[:top_k]
