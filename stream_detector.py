import numpy as np


class EWMAStreamDetector:
    def __init__(self, n_channels: int, alpha: float = 0.1, z_thresh: float = 3.5):
        self.alpha = alpha
        self.z_thresh = z_thresh
        self.mean = np.zeros(n_channels)
        self.var = np.ones(n_channels)
        self.t = 0

    def update(self, x: np.ndarray) -> tuple[bool, float]:
        self.t += 1
        if self.t == 1:
            self.mean = x.copy()
            return False, 0.0

        diff = x - self.mean
        z = np.abs(diff) / (np.sqrt(self.var) + 1e-6)
        max_z = float(np.max(z))

        self.mean = self.alpha * x + (1.0 - self.alpha) * self.mean
        self.var = self.alpha * (diff ** 2) + (1.0 - self.alpha) * self.var

        is_anom = self.t > 20 and max_z > self.z_thresh
        return is_anom, max_z


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    det = EWMAStreamDetector(n_channels=8)
    for step in range(100):
        sample = rng.normal(0.0, 1.0, size=8)
        if step in (45, 78):
            sample[2] += 6.5  # inject spike
        flagged, score = det.update(sample)
        if flagged:
            print(f"step={step}: anomaly flagged (max_z={score:.2f})")
