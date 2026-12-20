from collections.abc import Callable

import numpy as np
import pytest

from autograd_tdd.autograd import grad, value_and_grad

# ---------- Helpers ----------

def constant(x):
    return 1

def identity(x):
    return x

def add_constant_left(x):
    return x + 1

def add_constant_right(x):
    return 1 + x

def add_variable_twice(x):
    return x + x

def add_variable_three_times(x):
    return x + x + x

def sub_constant_left(x):
    return x - 1

def sub_constant_right(x):
    return 1 - x

def sub_variable(x):
    return x - x

def negate(x):
    return -x

def mul_constant_left(x):
    return x * 2

def mul_constant_right(x):
    return 2 * x

def mul_variable(x):
    return x * x

def mul_variable_three_times(x):
    return x * x * x

def div_constant_nonzero(x):
    return x / 2

def div_zero(x):
    return x / 0

def div_variable(x):
    return 2 / x

def div_input(x):
    return x / x

def cube(x):
    return x ** 3

def square_inverse(x):
    return x ** -2

def power_one(x):
    return x ** 1

def power_zero(x):
    return x ** 0

def exp_two(x):
    return 2 ** x

def exp_one(x):
    return 1 ** x

def exp_zero(x):
    return 0 ** x

def exp_negative(x):
    return (-2) ** x

def exp_self(x):
    return x ** x

def complex_function_1(x):
    return np.sin(x**2)

def complex_function_2(x):
    return np.log(x**2+1)

def complex_function_3(x):
    return np.log(np.exp(x))

def complex_function_4(x):
    return np.sin(x)**2 + np.cos(x)**2

def complex_function_5(x):
    return (x ** 2 + 1) ** .5

# ---------- Tests ----------

def test_grad_is_defined():
    g = grad(identity)
    assert isinstance(g, Callable)

def test_grad_and_value_is_defined():
    g = value_and_grad(identity)
    assert isinstance(g, Callable)

def test_grad_returns_float64():
    g = grad(identity)
    assert isinstance(g(1), np.float64)

def test_constant_function():
    g = value_and_grad(constant)
    assert g(1) == (1, 0)
    assert g(3) == (1, 0)

def test_identity_function():
    g = value_and_grad(identity)
    assert g(1) == (1, 1)
    assert g(3) == (3, 1)

def test_add_constant():
    g1 = value_and_grad(add_constant_left)
    assert g1(1) == (2, 1)
    assert g1(3) == (4, 1)
    g2 = value_and_grad(add_constant_right)
    assert g2(1) == (2, 1)
    assert g2(3) == (4, 1)

def test_add_variable_twice():
    g = value_and_grad(add_variable_twice)
    assert g(1) == (2, 2)
    assert g(3) == (6, 2)

def test_add_variable_three_times():
    g = value_and_grad(add_variable_three_times)
    assert g(1) == (3, 3)
    assert g(3) == (9, 3)

def test_sub_constant_left():
    g = value_and_grad(sub_constant_left)
    assert g(1) == (0, 1)
    assert g(3) == (2, 1)

def test_sub_constant_right():
    g = value_and_grad(sub_constant_right)
    assert g(1) == (0, -1)
    assert g(3) == (-2, -1)

def test_sub_variable():
    g = value_and_grad(sub_variable)
    assert g(1) == (0, 0)
    assert g(3) == (0, 0)

def test_negate():
    g = value_and_grad(negate)
    assert g(1) == (-1, -1)
    assert g(3) == (-3, -1)

def test_mul_constant():
    g1 = value_and_grad(mul_constant_left)
    assert g1(1) == (2, 2)
    assert g1(3) == (6, 2)
    g2 = value_and_grad(mul_constant_right)
    assert g2(1) == (2, 2)
    assert g2(3) == (6, 2)

def test_mul_variable():
    g = value_and_grad(mul_variable)
    assert g(1) == (1, 2)
    assert g(3) == (9, 6)

def test_mul_variable_three_times():
    g = grad(mul_variable_three_times)
    assert g(1) == 3
    assert g(3) == 27

def test_div_constant():
    g = value_and_grad(div_constant_nonzero)
    assert g(1) == (1/2, 1/2)
    assert g(3) == (3/2, 1/2)

def test_div_zero():
    g = value_and_grad(div_zero)
    with pytest.raises(ZeroDivisionError):
        g(1)

def test_div_variable():
    g = value_and_grad(div_variable)
    assert g(1) == (2, -2)
    assert g(3) == (pytest.approx(2/3), pytest.approx(-2/9))

def test_div_input():
    g = value_and_grad(div_input)
    assert g(1) == (1, 0)
    assert g(3) == (1, 0)

def test_cube():
    g = value_and_grad(cube)
    assert g(1) == (1, 3)
    assert g(3) == (27, 27)
    assert g(-3) == (-27, 27)

def test_square_inverse():
    g = value_and_grad(square_inverse)
    assert g(1) == (1, -2)
    assert g(3) == (pytest.approx(1/9), pytest.approx(-2/27))
    assert g(-3) == (pytest.approx(1/9), pytest.approx(2/27))

def test_power_one():
    g = value_and_grad(power_one)
    assert g(1) == (1, 1)
    assert g(3) == (3, 1)

def test_power_zero():
    g = value_and_grad(power_zero)
    assert g(1) == (1, 0)
    assert g(3) == (1, 0)

def test_exp_two():
    g = value_and_grad(exp_two)
    assert g(1) == (2, pytest.approx(np.log(2)*2))
    assert g(3) == (8, pytest.approx(np.log(2)*8))

def test_exp_one():
    g = value_and_grad(exp_one)
    assert g(1) == (1, 0)
    assert g(3) == (1, 0)

def test_exp_zero():
    g = value_and_grad(exp_zero)
    assert g(1) == (0, 0)
    assert g(3) == (0, 0)

def test_numpy_exp():
    g = value_and_grad(np.exp)
    assert g(0) == (pytest.approx(1), pytest.approx(1))
    assert g(1) == (pytest.approx(np.e), pytest.approx(np.exp(1)))
    assert g(3) == (pytest.approx(np.exp(3)), pytest.approx(np.exp(3)))

def test_exp_negative():
    g = value_and_grad(exp_negative)
    with pytest.raises(ValueError):
        g(1)

def test_exp_self():
    g = value_and_grad(exp_self)
    assert g(1) == (1, 1)
    assert g(3) == (27, pytest.approx((np.log(3)+1)*27))
    assert g(0) == (0, 0)
    with pytest.raises(ValueError):
        g(-1)

def test_log_two():
    g = value_and_grad(np.log2)
    assert g(1) == (np.log2(1), pytest.approx(1/np.log(2)))
    assert g(3) == (np.log2(3), pytest.approx(1/(3*np.log(2))))
    with pytest.raises(ValueError):
        g(0)

def test_ln():
    g = value_and_grad(np.log)
    assert g(1) == (0, 1)
    assert g(3) == (np.log(3), pytest.approx(1/3))
    with pytest.raises(ValueError):
        g(0)

def test_trigonometric():
    functions = [np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh]
    expects = [np.cos, lambda x: -np.sin(x), lambda x: 1/np.cos(x)**2, np.cosh, np.sinh, lambda x: 1/np.cosh(x)**2]
    values = [0, np.pi/4, np.pi/2, np.pi, np.pi*2, -np.pi, 1, 3]
    for func, expect in zip(functions, expects):
        for v in values:
            g = value_and_grad(func)
            assert g(v) == (pytest.approx(func(v)), pytest.approx(expect(v)))

def test_complex_function_1():
    g = value_and_grad(complex_function_1)
    assert g(0) == (0, pytest.approx(0))
    assert g(1) == (np.sin(1), pytest.approx(2 * np.cos(1)))

def test_complex_function_2():
    g = value_and_grad(complex_function_2)
    assert g(0) == (0, pytest.approx(0))
    assert g(1) == (np.log(2), pytest.approx(1))
    assert g(3) == (np.log(10), pytest.approx(6/(3**2+1)))

def test_complex_function_3():
    g = value_and_grad(complex_function_3)
    assert g(0) == (0, pytest.approx(1))
    assert g(1) == (1, pytest.approx(1))
    assert g(3) == (3, pytest.approx(1))

def test_complex_function_4():
    g = value_and_grad(complex_function_4)
    assert g(0) == (1, pytest.approx(0))
    assert g(1) == (1, pytest.approx(0))
    assert g(3) == (pytest.approx(1), pytest.approx(0))

def test_complex_function_5():
    g = value_and_grad(complex_function_5)
    assert g(0) == (1, pytest.approx(0))
    assert g(1) == (2**.5, pytest.approx(1/(2**.5)))
    assert g(3) == (10**.5, pytest.approx(3/(10**.5)))
