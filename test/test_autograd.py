from collections.abc import Callable

from autograd_tdd.autograd import grad


def constant(x):
    return 1

def identity(x):
    return x

def test_grad_is_defined():
    g = grad(identity)
    assert isinstance(g, Callable)

def test_constant_function():
    g = grad(constant)
    assert g(1) == 0
    assert g(3) == 0
