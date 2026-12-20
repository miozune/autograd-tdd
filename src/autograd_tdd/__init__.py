import numpy as np


def grad(f):
    return lambda x: value_and_grad(f)(x)[1]


def value_and_grad(f):
    return lambda x: (None, np.float64(0))
