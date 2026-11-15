import numpy as np
from typing import Literal

PACKED_INDEX = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])  # SOAP order: xx, yy, zz, xy, xz, yz

def project_tensors_box(tensors: np.ndarray, los: Literal[0, 1, 2]) -> np.ndarray:
    '''LOS = 0 for x, LOS = 1 for y, LOS = 2 for z'''
    i, j = [k for k in range(3) if k != los]
    a = tensors[:, PACKED_INDEX[i, i]]
    b = tensors[:, PACKED_INDEX[i, j]]
    c = tensors[:, PACKED_INDEX[j, j]]
    root = np.sqrt(((a - c) / 2)**2 + b**2)
    q = np.sqrt(((a + c) / 2 - root) / ((a + c) / 2 + root))
    theta = 0.5 * np.arctan2(2 * b, a - c)
    return np.stack([np.cos(theta), np.sin(theta)], axis=1), q