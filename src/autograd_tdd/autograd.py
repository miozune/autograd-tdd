import numpy as np

from .wrapper import Wrapper


def grad(func):
    def calc_grad(x):
        ret = func(Wrapper(x, np.float64(1)))
        if isinstance(ret, Wrapper):
            return ret.grad
        else:
            return np.float64(0)

    return calc_grad

def value_and_grad(func):
    def calc_grad(x):
        ret = func(Wrapper(x, np.float64(1)))
        if isinstance(ret, Wrapper):
            return (ret.value, ret.grad)
        else:
            return (ret, np.float64(0))

    return calc_grad
    
