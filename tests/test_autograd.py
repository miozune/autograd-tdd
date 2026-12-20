from autograd_tdd import grad


def test_grad_returns_function():
    assert callable(grad(lambda x: x))
