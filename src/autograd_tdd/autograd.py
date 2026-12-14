import numpy as np

from .wrapper import Wrapper


def grad(func):
    def wrapped(x):
        ret = func(Wrapper())
        if isinstance(ret, Wrapper):
            return ret.grad
        else:
            return np.float64(0)

    return wrapped
