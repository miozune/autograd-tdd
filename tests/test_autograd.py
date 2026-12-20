from autograd_tdd import grad, value_and_grad


def test_grad_returns_function():
    assert callable(grad(lambda x: x))


def test_value_and_grad_returns_function_returning_tuple():
    result = value_and_grad(lambda x: x)(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 2
