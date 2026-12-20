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
        if isinstance(other, Wrapper):
            return Wrapper(self.x, (np.log(self.x)+1) * self.x ** self.x)
        return Wrapper(self.x, other * self.x ** (other-1))

    def __rpow__(self, other):
        if other == 0:
            return Wrapper(self.x, 0)
        if other < 0:
            raise ValueError
        return Wrapper(self.x, np.log(other)*other**self.x)

def _wrap(x):
    if isinstance(x, Wrapper):
        return x
    return Wrapper(x, 0)
