import numpy as np


class Wrapper:
    def __init__(self, value, grad) -> None:
        self.value = value
        self.grad = grad
        self.is_constant = False

    def __add__(self, other):
        other = _wrap(other)
        return Wrapper(self.value + other.value, self.grad + other.grad)

    def __radd__(self, other):
        return Constant(other).__add__(self)

    def __sub__(self, other):
        other = _wrap(other)
        return Wrapper(self.value - other.value, self.grad - other.grad)

    def __rsub__(self, other):
        return Constant(other).__sub__(self)

    def __neg__(self):
        return Wrapper(-self.value, -self.grad)

    def __mul__(self, other):
        other = _wrap(other)
        return Wrapper(self.value * other.value, self.grad * other.value + self.value * other.grad)

    def __rmul__(self, other):
        return Constant(other).__mul__(self)

    def __truediv__(self, other):
        other = _wrap(other)
        return Wrapper(self.value / other.value, (self.grad * other.value - self.value * other.grad) / (other.value ** 2))

    def __rtruediv__(self, other):
        return Constant(other).__truediv__(self)

    def __pow__(self, other):
        other = _wrap(other)
        if self.value == 0:
            return 0
        print(f'({self.value}, {self.grad}), ({other.value}, {other.grad})')
        if self.value < 0:
            if not other.is_constant:
                raise ValueError
            else:
                return Wrapper(self.value ** other.value, self.grad * other.value * self.value ** (other.value-1))
        return Wrapper(self.value ** other.value, self.value ** other.value * (other.grad * np.log(self.value) + other.value * self.grad / self.value))

    def __rpow__(self, other):
        return Constant(other).__pow__(self)

    def exp(self):
        return Wrapper(np.exp(self.value), self.grad * np.exp(self.value))

    def log2(self):
        if self.value <= 0:
            raise ValueError
        return Wrapper(np.log2(self.value), self.grad / (self.value * np.log(2)))

    def log(self):
        if self.value <= 0:
            raise ValueError
        return Wrapper(np.log(self.value), self.grad / self.value)

    def sin(self):
        return Wrapper(np.sin(self.value), self.grad * np.cos(self.value))

    def cos(self):
        return Wrapper(np.cos(self.value), -self.grad * np.sin(self.value))

    def tan(self):
        return Wrapper(np.tan(self.value), self.grad / np.cos(self.value)**2)

    def sinh(self):
        return Wrapper(np.sinh(self.value), self.grad * np.cosh(self.value))

    def cosh(self):
        return Wrapper(np.cosh(self.value), self.grad * np.sinh(self.value))
    
    def tanh(self):
        return Wrapper(np.tanh(self.value), self.grad / np.cosh(self.value)**2)

class Constant(Wrapper):
    def __init__(self, value) -> None:
        self.value = value
        self.grad = 0
        self.is_constant = True

def _wrap(x):
    if isinstance(x, Wrapper):
        return x
    return Constant(x)
