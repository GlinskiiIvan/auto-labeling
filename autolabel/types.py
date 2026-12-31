"""Small data types shared by the model backend and the rendering code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Prediction:
    """Predictions for one text prompt on one image.

    Attributes:
        masks: Boolean array of shape ``(N, H, W)`` with one mask per instance.
        boxes: Float array of shape ``(N, 4)`` in ``xyxy`` pixel coordinates.
        scores: Float array of shape ``(N,)``.
    """

    masks: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
