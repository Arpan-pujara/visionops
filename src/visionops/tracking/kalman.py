"""Constant-velocity Kalman filter in (cx, cy, aspect, height) space, as used by SORT/ByteTrack."""

from __future__ import annotations

import numpy as np


class KalmanFilterXYAH:
    ndim = 4

    def __init__(self) -> None:
        dt = 1.0
        self._motion = np.eye(2 * self.ndim)
        for i in range(self.ndim):
            self._motion[i, self.ndim + i] = dt
        self._update = np.eye(self.ndim, 2 * self.ndim)
        self._std_pos = 1.0 / 20
        self._std_vel = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[measurement, np.zeros_like(measurement)]
        h = measurement[3]
        std = [
            2 * self._std_pos * h, 2 * self._std_pos * h, 1e-2, 2 * self._std_pos * h,
            10 * self._std_vel * h, 10 * self._std_vel * h, 1e-5, 10 * self._std_vel * h,
        ]  # fmt: skip
        return mean, np.diag(np.square(std))

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [
            self._std_pos * h, self._std_pos * h, 1e-2, self._std_pos * h,
            self._std_vel * h, self._std_vel * h, 1e-5, self._std_vel * h,
        ]  # fmt: skip
        q = np.diag(np.square(std))
        mean = self._motion @ mean
        cov = self._motion @ cov @ self._motion.T + q
        return mean, cov

    def multi_predict(self, means: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = means[:, 3]
        std = np.stack(
            [
                self._std_pos * h, self._std_pos * h, np.full_like(h, 1e-2), self._std_pos * h,
                self._std_vel * h, self._std_vel * h, np.full_like(h, 1e-5), self._std_vel * h,
            ],
            axis=1,
        )  # fmt: skip
        q = np.stack([np.diag(s) for s in np.square(std)])
        means = means @ self._motion.T
        covs = self._motion @ covs @ self._motion.T + q
        return means, covs

    def update(
        self, mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]
        r = np.diag(np.square(std))
        proj_mean = self._update @ mean
        proj_cov = self._update @ cov @ self._update.T + r
        gain = np.linalg.solve(proj_cov, (cov @ self._update.T).T).T
        mean = mean + gain @ (measurement - proj_mean)
        cov = cov - gain @ proj_cov @ gain.T
        return mean, cov
