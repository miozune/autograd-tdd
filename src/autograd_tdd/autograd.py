import numpy as np


def grad(func):
    def wrapped(x):
        ret = func(Wrapper())
        if isinstance(ret, Wrapper):
            return ret.grad
        else:
            return np.float64(0)

    return wrapped

class Wrapper:
    def __init__(self) -> None:
        self.grad = np.float64(1)

    def __add__(self, other):
        if isinstance(other, Wrapper):
            self.grad = self.grad + other.grad
        return self

    def __radd__(self, other):
        return self
