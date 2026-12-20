import numpy as np


class Dual:
    def __init__(self, value, deriv):
        self.value = np.float64(value)
        self.deriv = np.float64(deriv)

    def __add__(self, other):
        other = _lift(other)
        return Dual(self.value + other.value, self.deriv + other.deriv)

    def __sub__(self, other):
        other = _lift(other)
        return Dual(self.value - other.value, self.deriv - other.deriv)

    def __rsub__(self, other):
        return _lift(other) - self

    def __mul__(self, other):
        other = _lift(other)
        return Dual(
            self.value * other.value,
            self.deriv * other.value + self.value * other.deriv,
        )

    def __truediv__(self, other):
        other = _lift(other)
        if other.value == 0:
            raise ZeroDivisionError("division by zero")
        return Dual(
            self.value / other.value,
            (self.deriv * other.value - self.value * other.deriv)
            / other.value**2,
        )

    def __rtruediv__(self, other):
        return _lift(other) / self

    def __pow__(self, other):
        return Dual(
            self.value**other, other * self.value ** (other - 1) * self.deriv
        )

    def __rpow__(self, other):
        if other < 0:
            raise ValueError("base must be non-negative")
        value = other**self.value
        if other == 0:
            return Dual(value, 0)
        return Dual(value, np.log(other) * value * self.deriv)

    def __neg__(self):
        return Dual(-self.value, -self.deriv)


def _lift(x):
    return x if isinstance(x, Dual) else Dual(x, 0)


def grad(f):
    return lambda x: value_and_grad(f)(x)[1]


def value_and_grad(f):
    def wrapped(x):
        y = f(Dual(x, 1))
        if isinstance(y, Dual):
            return y.value, y.deriv
        return np.float64(y), np.float64(0)

    return wrapped
