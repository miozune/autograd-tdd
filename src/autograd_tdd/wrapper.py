class Wrapper:
    def __init__(self, grad) -> None:
        self.grad = grad

    def __add__(self, other):
        if isinstance(other, Wrapper):
            return Wrapper(self.grad + other.grad)
        return self

    def __radd__(self, other):
        return self

    def __sub__(self, other):
        if isinstance(other, Wrapper):
            return Wrapper(self.grad - other.grad)
        return self

    def __rsub__(self, other):
        return Wrapper(-1)

    def __mul__(self, other):
        return Wrapper(self.grad * other)

    def __rmul__(self, other):
        return Wrapper(other * self.grad)
