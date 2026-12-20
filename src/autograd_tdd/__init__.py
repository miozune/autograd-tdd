import numpy as np


class Dual:
    def __init__(self, value, deriv):
        self.value = np.float64(value)
        self.deriv = np.float64(deriv)

    def __add__(self, other):
        other = _lift(other)
        return Dual(self.value + other.value, self.deriv + other.deriv)

    __radd__ = __add__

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

    __rmul__ = __mul__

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
        other = _lift(other)
        if other.deriv != 0 and self.value < 0:
            raise ValueError("base must be non-negative")
        value = self.value**other.value
        if other.deriv != 0:
            if self.value == 0:
                return Dual(value, 0)
        deriv = np.float64(0)
        if self.deriv != 0:
            deriv += other.value * self.value ** (other.value - 1) * self.deriv
        if other.deriv != 0:
            deriv += np.log(self.value) * value * other.deriv
        return Dual(value, deriv)

    def __rpow__(self, other):
        return _lift(other) ** self

    def __neg__(self):
        return Dual(-self.value, -self.deriv)


def _lift(x):
    return x if isinstance(x, Dual) else Dual(x, 0)


def log(x, base=np.e):
    x = _lift(x)
    if x.value <= 0:
        raise ValueError("math domain error")
    return Dual(
        np.log(x.value) / np.log(base), x.deriv / (x.value * np.log(base))
    )


def grad(f):
    return lambda x: value_and_grad(f)(x)[1]


def value_and_grad(f):
    def wrapped(x):
        y = f(Dual(x, 1))
        if isinstance(y, Dual):
            return y.value, y.deriv
        return np.float64(y), np.float64(0)

    return wrapped


def sin(x):
    x = _lift(x)
    return Dual(np.sin(x.value), np.cos(x.value) * x.deriv)


def cos(x):
    x = _lift(x)
    return Dual(np.cos(x.value), -np.sin(x.value) * x.deriv)


def tan(x):
    x = _lift(x)
    return Dual(np.tan(x.value), x.deriv / np.cos(x.value) ** 2)


def sinh(x):
    x = _lift(x)
    return Dual(np.sinh(x.value), np.cosh(x.value) * x.deriv)


def cosh(x):
    x = _lift(x)
    return Dual(np.cosh(x.value), np.sinh(x.value) * x.deriv)


def tanh(x):
    x = _lift(x)
    return Dual(np.tanh(x.value), x.deriv / np.cosh(x.value) ** 2)
