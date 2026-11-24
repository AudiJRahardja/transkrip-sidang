from __future__ import annotations

import numpy as np


class OnlineSpeakerClustering:
    def __init__(self, threshold: float = 0.75, max_speakers: int = 12):
        self.threshold = threshold
        self.max_speakers = max_speakers
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []

    @property
    def labels(self) -> list[str]:
        return [f"S{i + 1}" for i in range(len(self.centroids))]

    def similarities(self, emb: np.ndarray) -> np.ndarray:
        if not self.centroids:
            return np.zeros(0)
        c = np.stack(self.centroids)
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        return c @ (emb / (np.linalg.norm(emb) + 1e-9))

    def assign(self, emb: np.ndarray, update: bool = True) -> tuple[str, float, bool]:
        sims = self.similarities(emb)
        if len(sims) and (sims.max() >= self.threshold or len(sims) >= self.max_speakers):
            i = int(sims.argmax())
            if update:
                n = self.counts[i]
                self.centroids[i] = (self.centroids[i] * n + emb) / (n + 1)
                self.counts[i] += 1
            return f"S{i + 1}", float(sims[i]), False
        self.centroids.append(emb.copy())
        self.counts.append(1)
        return f"S{len(self.centroids)}", 1.0, True

    def enroll(self, emb: np.ndarray) -> str:
        self.centroids.append(emb.copy())
        self.counts.append(3)
        return f"S{len(self.centroids)}"
