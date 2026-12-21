"""Align subjects of different coats using only visible training examples."""

import numpy as np
from scipy.optimize import linear_sum_assignment
import train


def assignments(exclude):
    x = (train.training_images() + 1) * 127.5
    x[exclude] = 0
    f = train.t.cat([train.phi(chunk) for chunk in x.split(120)]).cpu().numpy()
    index = np.arange(len(f))
    for start in range(0, len(f), 48):
        group = index[start : start + 48].reshape(3, 16).copy()
        a, b, c = sorted(group, key=lambda row: int(exclude[row].sum()))
        assert not exclude[a].any()
        total = f[a].copy()
        for row in (b, c):
            free = ~exclude[row]
            _, perm = linear_sum_assignment(-total[free] @ f[row[free]].T)
            index[row[free][perm]] = row[free]
            total[free] += f[row[free][perm]]
    assert np.array_equal(index[exclude], np.flatnonzero(exclude))
    assert len(np.unique(index)) == len(index)
    return index
