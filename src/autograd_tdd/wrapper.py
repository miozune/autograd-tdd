import numpy as np


class Wrapper:
    def __init__(self) -> None:
        self.grad = np.float64(1)

    def __add__(self, other):
        if isinstance(other, Wrapper):
            self.grad = self.grad + other.grad
        return self

    def __radd__(self, other):
        return self
