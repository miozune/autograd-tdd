import numpy as np
import pytest

from autograd_tdd import (
    cos,
    cosh,
    grad,
    log,
    sin,
    sinh,
    tan,
    tanh,
    value_and_grad,
)


def test_grad_returns_function():
    assert callable(grad(lambda x: x))


def test_value_and_grad_returns_function_returning_tuple():
    result = value_and_grad(lambda x: x)(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_grad_result_is_float64():
    assert isinstance(grad(lambda x: x)(1.0), np.float64)
    assert isinstance(value_and_grad(lambda x: x)(1.0)[1], np.float64)


def test_constant_function():
    assert grad(lambda x: 5.0)(3.0) == 0


def test_identity_function():
    assert grad(lambda x: x)(3.0) == 1


def test_add_constant():
    assert value_and_grad(lambda x: x + 2.0)(3.0) == (5.0, 1.0)


def test_add_self():
    assert value_and_grad(lambda x: x + x)(3.0) == (6.0, 2.0)


def test_add_self_three_times():
    assert value_and_grad(lambda x: x + x + x)(3.0) == (9.0, 3.0)


def test_sub_constant():
    assert value_and_grad(lambda x: x - 2.0)(3.0) == (1.0, 1.0)


def test_rsub_constant():
    assert value_and_grad(lambda x: 2.0 - x)(3.0) == (-1.0, -1.0)


def test_sub_self():
    assert value_and_grad(lambda x: x - x)(3.0) == (0.0, 0.0)


def test_neg():
    assert value_and_grad(lambda x: -x)(3.0) == (-3.0, -1.0)


@pytest.mark.parametrize("n", [-2.0, 0.0, 3.0])
def test_mul_constant(n):
    assert value_and_grad(lambda x: x * n)(3.0) == (3.0 * n, n)


@pytest.mark.parametrize("x", [-2.0, 0.0, 3.0])
def test_mul_self(x):
    assert value_and_grad(lambda x: x * x)(x) == (x * x, 2 * x)


@pytest.mark.parametrize("n", [-2.0, 4.0])
def test_div_constant(n):
    assert value_and_grad(lambda x: x / n)(3.0) == (3.0 / n, 1 / n)


def test_div_by_zero():
    with pytest.raises(ZeroDivisionError):
        grad(lambda x: x / 0.0)(3.0)


@pytest.mark.parametrize("n", [-2.0, 5.0])
def test_rdiv_constant(n):
    assert value_and_grad(lambda x: n / x)(4.0) == (n / 4.0, -n / 16.0)


def test_div_self():
    assert value_and_grad(lambda x: x / x)(3.0) == (1.0, 0.0)


@pytest.mark.parametrize("n", [0.0, 1.0, 2.0, 3.0, -1.0, 0.5])
def test_pow_constant(n):
    assert value_and_grad(lambda x: x**n)(4.0) == (4.0**n, n * 4.0 ** (n - 1))


@pytest.mark.parametrize("n", [0.5, 1.0, 2.0, np.e])
def test_rpow_positive_constant(n):
    value, dx = value_and_grad(lambda x: n**x)(3.0)
    assert value == pytest.approx(n**3.0)
    assert dx == pytest.approx(np.log(n) * n**3.0)


def test_rpow_zero():
    assert value_and_grad(lambda x: 0.0**x)(3.0) == (0.0, 0.0)


@pytest.mark.parametrize("n", [-0.5, -2.0])
def test_rpow_negative_constant(n):
    with pytest.raises(ValueError):
        grad(lambda x: n**x)(3.0)


@pytest.mark.parametrize("x", [0.5, 1.0, 3.0])
def test_pow_self_positive(x):
    value, dx = value_and_grad(lambda x: x**x)(x)
    assert value == pytest.approx(x**x)
    assert dx == pytest.approx((np.log(x) + 1) * x**x)


def test_pow_self_zero():
    assert grad(lambda x: x**x)(0.0) == 0.0


@pytest.mark.parametrize("x", [-0.5, -2.0])
def test_pow_self_negative(x):
    with pytest.raises(ValueError):
        grad(lambda x: x**x)(x)


@pytest.mark.parametrize("n", [0.5, 2.0, np.e, 10.0])
@pytest.mark.parametrize("x", [0.5, 1.0, 3.0])
def test_log(x, n):
    value, dx = value_and_grad(lambda x: log(x, n))(x)
    assert value == pytest.approx(np.log(x) / np.log(n))
    assert dx == pytest.approx(1 / (x * np.log(n)))


@pytest.mark.parametrize("x", [0.0, -1.0])
def test_log_non_positive(x):
    with pytest.raises(ValueError):
        grad(lambda x: log(x, 2.0))(x)


@pytest.mark.parametrize(
    "f, expected_f, expected_df",
    [
        (sin, np.sin, np.cos),
        (cos, np.cos, lambda x: -np.sin(x)),
        (tan, np.tan, lambda x: 1 / np.cos(x) ** 2),
    ],
)
@pytest.mark.parametrize("x", [-1.0, 0.0, 0.5, 2.0])
def test_trigonometric(f, expected_f, expected_df, x):
    value, dx = value_and_grad(f)(x)
    assert value == pytest.approx(expected_f(x))
    assert dx == pytest.approx(expected_df(x))


@pytest.mark.parametrize(
    "f, expected_f, expected_df",
    [
        (sinh, np.sinh, np.cosh),
        (cosh, np.cosh, np.sinh),
        (tanh, np.tanh, lambda x: 1 / np.cosh(x) ** 2),
    ],
)
@pytest.mark.parametrize("x", [-1.0, 0.0, 0.5, 2.0])
def test_hyperbolic(f, expected_f, expected_df, x):
    value, dx = value_and_grad(f)(x)
    assert value == pytest.approx(expected_f(x))
    assert dx == pytest.approx(expected_df(x))


@pytest.mark.parametrize(
    "f, expected_df",
    [
        (lambda x: sin(x**2), lambda x: 2 * x * np.cos(x**2)),
        (lambda x: sin(sin(x)), lambda x: np.cos(np.sin(x)) * np.cos(x)),
        (lambda x: 3 * sin(2 * x) + 1, lambda x: 6 * np.cos(2 * x)),
        (lambda x: log(x**2 + 1), lambda x: 2 * x / (x**2 + 1)),
        (lambda x: 2 ** cos(x), lambda x: -np.log(2) * 2 ** np.cos(x) * np.sin(x)),
        (
            lambda x: x * tanh(x) / (1 + x**2),
            lambda x: (
                (np.tanh(x) + x / np.cosh(x) ** 2) * (1 + x**2)
                - x * np.tanh(x) * 2 * x
            )
            / (1 + x**2) ** 2,
        ),
    ],
)
@pytest.mark.parametrize("x", [-1.0, 0.5, 2.0])
def test_chain(f, expected_df, x):
    assert grad(f)(x) == pytest.approx(expected_df(x))
