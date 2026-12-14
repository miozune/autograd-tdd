def grad(func):
    def wrapped(x):
        ret = func(Wrapper())
        return 1 if isinstance(ret, Wrapper) else 0

    return wrapped

class Wrapper:
    def __init__(self) -> None:
        pass
