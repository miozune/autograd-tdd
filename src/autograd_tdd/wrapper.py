class Wrapper:
    def __init__(self, x, grad) -> None:
        self.x = x
        self.grad = grad

    def __add__(self, other):
        if isinstance(other, Wrapper):
            return Wrapper(self.x, self.grad + other.grad)
        return self

    def __radd__(self, other):
        return self

    def __sub__(self, other):
        if isinstance(other, Wrapper):
            return Wrapper(self.x, self.grad - other.grad)
        return self

    def __rsub__(self, other):
        return Wrapper(self.x, -1)

    def __mul__(self, other):
        if isinstance(other, Wrapper):
            return Wrapper(self.x, self.grad * other.x + self.x * other.grad)
        return Wrapper(self.x, self.grad * other)

    def __rmul__(self, other):
        return Wrapper(self.x, other * self.grad)
