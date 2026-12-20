import numpy as np


class Wrapper:
    def __init__(self, x, grad) -> None:
        self.x = x
        self.grad = grad

    def __add__(self, other):
        other = _wrap(other)
        return Wrapper(self.x, self.grad + other.grad)

    def __radd__(self, other):
        return self

    def __sub__(self, other):
        other = _wrap(other)
        return Wrapper(self.x, self.grad - other.grad)

    def __rsub__(self, other):
        return Wrapper(self.x, -1)

    def __neg__(self):
        return Wrapper(self.x, -1)

    def __mul__(self, other):
        other = _wrap(other)
        return Wrapper(self.x, self.grad * other.x + self.x * other.grad)

    def __rmul__(self, other):
        return Wrapper(self.x, other * self.grad)

    def __truediv__(self, other):
        other = _wrap(other)
        return Wrapper(self.x, (other.x - self.x * other.grad) / (other.x ** 2))

    def __rtruediv__(self, other):
        return Wrapper(self.x, -other/(self.x**2))

    def __pow__(self, other):
        other = _wrap(other)
        if self.x == 0:
            return 0
        if self.x < 0:
            raise ValueError
        return Wrapper(self.x, self.x ** other.x * (other.grad * np.log(self.x) + other.x * self.grad / self.x))

    def __rpow__(self, other):
        if other == 0:
            return Wrapper(self.x, 0)
        if other < 0:
            raise ValueError
        return Wrapper(self.x, np.log(other)*other**self.x)

    def log2(self):
        if self.x <= 0:
            raise ValueError
        return Wrapper(self.x, 1/(self.x * np.log(2)))

    def log(self):
        if self.x <= 0:
            raise ValueError
        return Wrapper(self.x, 1/self.x)

def _wrap(x):
    if isinstance(x, Wrapper):
        return x
    return Wrapper(x, 0)
