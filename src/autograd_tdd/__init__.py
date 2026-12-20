import numpy as np


def grad(f):
    return lambda x: np.float64(0)


def value_and_grad(f):
    return lambda x: (None, np.float64(0))
