import numpy as np


class Dual:
    def __init__(self, value, deriv):
        self.value = np.float64(value)
        self.deriv = np.float64(deriv)

    def __add__(self, other):
        return Dual(self.value + other, self.deriv)


def grad(f):
    return lambda x: value_and_grad(f)(x)[1]


def value_and_grad(f):
    def wrapped(x):
        y = f(Dual(x, 1))
        if isinstance(y, Dual):
            return y.value, y.deriv
        return np.float64(y), np.float64(0)

    return wrapped
