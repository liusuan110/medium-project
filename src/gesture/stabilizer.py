from __future__ import annotations

from collections import Counter, deque

from gesture.hand_classifier import GestureResult


class GestureStabilizer:
    def __init__(self, window_size: int = 5, min_votes: int = 3) -> None:
        self.window_size = max(1, window_size)
        self.min_votes = max(1, min_votes)
        self._items: deque[GestureResult | None] = deque(maxlen=self.window_size)

    def push(self, result: GestureResult | None) -> GestureResult | None:
        self._items.append(result)
        valid = [item for item in self._items if item is not None]
        if not valid:
            return None

        label, count = Counter(item.label for item in valid).most_common(1)[0]
        if count < self.min_votes:
            return None

        candidates = [item for item in valid if item.label == label]
        best = max(candidates, key=lambda item: item.confidence)
        avg_confidence = round(sum(item.confidence for item in candidates) / len(candidates), 2)
        return GestureResult(label=best.label, confidence=avg_confidence, source=best.source)

    def clear(self) -> None:
        self._items.clear()
