import pickle

ALLOW = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("collections", "OrderedDict"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "slice"),
    ("builtins", "complex"),
    ("numpy", "float64"),
    ("numpy", "int64"),
    ("numpy", "bool_"),
    ("numpy", "str_"),
}


class Restricted(pickle.Unpickler):
    def __init__(self, f, extra=None):
        super().__init__(f)
        self.extra = extra or {}

    def find_class(self, module, name):
        if (module, name) in self.extra:
            return self.extra[module, name]
        if (module, name) in ALLOW:
            import importlib

            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"Disallowed pickle class {module}.{name}")


def safe_load(path, extra=None):
    with open(path, "rb") as f:
        return Restricted(f, extra).load()
