import numpy as np


class Wrapper:
    def __init__(self, x, grad) -> None:
        self.x = x
        self.grad = grad
        self.is_constant = False

    def __add__(self, other):
        other = _wrap(other)
        return Wrapper(self.x + other.x, self.grad + other.grad)

    def __radd__(self, other):
        return Constant(other).__add__(self)

    def __sub__(self, other):
        other = _wrap(other)
        return Wrapper(self.x - other.x, self.grad - other.grad)

    def __rsub__(self, other):
        return Constant(other).__sub__(self)

    def __neg__(self):
        return Wrapper(-self.x, -1)

    def __mul__(self, other):
        other = _wrap(other)
        return Wrapper(self.x * other.x, self.grad * other.x + self.x * other.grad)

    def __rmul__(self, other):
        return Constant(other).__mul__(self)

    def __truediv__(self, other):
        other = _wrap(other)
        return Wrapper(self.x / other.x, (self.grad * other.x - self.x * other.grad) / (other.x ** 2))

    def __rtruediv__(self, other):
        return Constant(other).__truediv__(self)

    def __pow__(self, other):
        other = _wrap(other)
        if self.x == 0:
            return 0
        print(f'({self.x}, {self.grad}), ({other.x}, {other.grad})')
        if self.x < 0:
            if not other.is_constant:
                raise ValueError
            else:
                return Wrapper(self.x ** other.x, other.x * self.x ** (other.x-1))
        return Wrapper(self.x ** other.x, self.x ** other.x * (other.grad * np.log(self.x) + other.x * self.grad / self.x))

    def __rpow__(self, other):
        return Constant(other).__pow__(self)

    def exp(self):
        return Wrapper(np.exp(self.x), np.exp(self.x))

    def log2(self):
        if self.x <= 0:
            raise ValueError
        return Wrapper(np.log2(self.x), 1/(self.x * np.log(2)))

    def log(self):
        if self.x <= 0:
            raise ValueError
        return Wrapper(np.log(self.x), 1/self.x)

    def sin(self):
        return Wrapper(np.sin(self.x), np.cos(self.x))

    def cos(self):
        return Wrapper(np.cos(self.x), -np.sin(self.x))

    def tan(self):
        return Wrapper(np.tan(self.x), 1/np.cos(self.x)**2)

    def sinh(self):
        return Wrapper(np.sinh(self.x), np.cosh(self.x))

    def cosh(self):
        return Wrapper(np.cosh(self.x), np.sinh(self.x))
    
    def tanh(self):
        return Wrapper(np.tanh(self.x), 1/np.cosh(self.x)**2)

class Constant(Wrapper):
    def __init__(self, x) -> None:
        self.x = x
        self.grad = 0
        self.is_constant = True

def _wrap(x):
    if isinstance(x, Wrapper):
        return x
    return Constant(x)
