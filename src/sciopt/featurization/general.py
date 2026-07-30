"""Feature-free representation used by random search."""

import numpy as np


def identity(data, **kwargs):
    del kwargs
    return np.arange(len(data), dtype=np.float32).reshape(-1, 1)
