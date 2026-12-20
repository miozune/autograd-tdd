import math
from collections.abc import Callable

import numpy as np
import pytest

from autograd_tdd.autograd import grad

# ---------- Helperes ----------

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
    return (x ** 2 + 1) ** 1/2

# ---------- Tests ----------

def test_grad_is_defined():
    g = grad(identity)
    assert isinstance(g, Callable)

def test_grad_returns_float64():
    g = grad(identity)
    assert isinstance(g(1), np.float64)

def test_constant_function():
    g = grad(constant)
    assert g(1) == 0
    assert g(3) == 0

def test_identity_function():
    g = grad(identity)
    assert g(1) == 1
    assert g(3) == 1

def test_add_constant():
    g1 = grad(add_constant_left)
    assert g1(1) == 1
    assert g1(3) == 1
    g2 = grad(add_constant_right)
    assert g2(1) == 1
    assert g2(3) == 1

def test_add_variable_twice():
    g = grad(add_variable_twice)
    assert g(1) == 2
    assert g(3) == 2

def test_add_variable_three_times():
    g = grad(add_variable_three_times)
    assert g(1) == 3
    assert g(3) == 3

def test_sub_constant_left():
    g = grad(sub_constant_left)
    assert g(1) == 1
    assert g(3) == 1

def test_sub_constant_right():
    g = grad(sub_constant_right)
    assert g(1) == -1
    assert g(3) == -1

def test_sub_variable():
    g = grad(sub_variable)
    assert g(1) == 0
    assert g(3) == 0

def test_negate():
    g = grad(negate)
    assert g(1) == -1
    assert g(3) == -1

def test_mul_constant():
    g1 = grad(mul_constant_left)
    assert g1(1) == 2
    assert g1(3) == 2
    g2 = grad(mul_constant_right)
    assert g2(1) == 2
    assert g2(3) == 2

def test_mul_variable():
    g = grad(mul_variable)
    assert g(1) == 2
    assert g(3) == 6

def test_mul_variable_three_times():
    g = grad(mul_variable_three_times)
    assert g(1) == 3
    assert g(3) == 27

def test_div_constant():
    g = grad(div_constant_nonzero)
    assert g(1) == 1/2
    assert g(3) == 1/2

def test_div_zero():
    g = grad(div_zero)
    with pytest.raises(ZeroDivisionError):
        g(1)

def test_div_variable():
    g = grad(div_variable)
    assert g(1) == -2
    assert g(3) == pytest.approx(-2/9)

def test_div_input():
    g = grad(div_input)
    assert g(1) == 0
    assert g(3) == 0

def test_cube():
    g = grad(cube)
    assert g(1) == 3
    assert g(3) == 27

def test_square_inverse():
    g = grad(square_inverse)
    assert g(1) == -2
    assert g(3) == pytest.approx(-2/27)

def test_power_one():
    g = grad(power_one)
    assert g(1) == 1
    assert g(3) == 1

def test_power_zero():
    g = grad(power_zero)
    assert g(1) == 0
    assert g(3) == 0

def test_exp_two():
    g = grad(exp_two)
    assert g(1) == pytest.approx(np.log(2)*2)
    assert g(3) == pytest.approx(np.log(2)*8)

def test_exp_one():
    g = grad(exp_one)
    assert g(1) == 0
    assert g(3) == 0

def test_exp_zero():
    g = grad(exp_zero)
    assert g(1) == 0
    assert g(3) == 0

def test_numpy_exp():
    g = grad(np.exp)
    assert g(0) == pytest.approx(1)
    assert g(1) == pytest.approx(np.exp(1))
    assert g(3) == pytest.approx(np.exp(3))

def test_exp_negative():
    g = grad(exp_negative)
    with pytest.raises(ValueError):
        g(1)

def test_exp_self():
    g = grad(exp_self)
    assert g(1) == 1
    assert g(3) == pytest.approx((np.log(3)+1)*27)
    assert g(0) == 0
    with pytest.raises(ValueError):
        g(-1)

def test_log_two():
    g = grad(np.log2)
    assert g(1) == pytest.approx(1/np.log(2))
    assert g(3) == pytest.approx(1/(3*np.log(2)))
    with pytest.raises(ValueError):
        g(0)

def test_ln():
    g = grad(np.log)
    assert g(1) == 1
    assert g(3) == pytest.approx(1/3)
    with pytest.raises(ValueError):
        g(0)

def test_trigonometric():
    functions = [np.sin, np.cos, np.tan, np.sinh, np.cosh, np.tanh]
    expects = [np.cos, lambda x: -np.sin(x), lambda x: 1/np.cos(x)**2, np.cosh, np.sinh, lambda x: 1/np.cosh(x)**2]
    values = [0, np.pi/4, np.pi/2, np.pi, np.pi*2, -np.pi, 1, 3]
    for func, expect in zip(functions, expects):
        for v in values:
            g = grad(func)
            assert g(v) == pytest.approx(expect(v))

def test_complex_function_1():
    g = grad(complex_function_1)
    assert g(0) == pytest.approx(0)
    assert g(1) == pytest.approx(2 * np.cos(1))

def test_complex_function_2():
    g = grad(complex_function_2)
    assert g(0) == pytest.approx(0)
    assert g(1) == pytest.approx(1)
    assert g(3) == pytest.approx(6/(3**2+1))

def test_complex_function_3():
    g = grad(complex_function_3)
    assert g(0) == pytest.approx(1)
    assert g(1) == pytest.approx(1)
    assert g(3) == pytest.approx(1)

def test_complex_function_4():
    g = grad(complex_function_4)
    assert g(0) == pytest.approx(0)
    assert g(1) == pytest.approx(0)
    assert g(3) == pytest.approx(0)

def test_complex_function_5():
    g = grad(complex_function_1)
    assert g(0) == pytest.approx(0)
    assert g(1) == pytest.approx(1/(2**1/2))
    assert g(3) == pytest.approx(3/(10**1/2))
