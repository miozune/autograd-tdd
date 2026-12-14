from collections.abc import Callable

from autograd_tdd.autograd import grad


def identity(x):
    return x

def test_grad_is_defined():
    g = grad(identity)
    assert isinstance(g, Callable)
