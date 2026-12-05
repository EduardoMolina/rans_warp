"""Documentation completeness: every public module, class, function and method
of ``rans_warp`` must carry a docstring (they feed the HTML API reference)."""

import importlib
import inspect
import pkgutil

import pytest
from warp._src.context import Function as WarpFunction

import rans_warp


def _public_modules():
    names = [rans_warp.__name__]
    for info in pkgutil.walk_packages(rans_warp.__path__, prefix="rans_warp."):
        if not any(part.startswith("_") for part in info.name.split(".")[1:]):
            names.append(info.name)
    return names


def _public_members(module):
    """Public functions, classes and ``@wp.func`` device functions defined in ``module`` itself."""
    for name, obj in vars(module).items():
        if name.startswith("_"):
            continue
        is_api = inspect.isfunction(obj) or inspect.isclass(obj) or isinstance(obj, WarpFunction)
        if is_api and getattr(obj, "__module__", None) == module.__name__:
            yield name, (obj.func if isinstance(obj, WarpFunction) else obj)


@pytest.mark.parametrize("modname", _public_modules())
def test_public_api_documented(modname):
    module = importlib.import_module(modname)
    missing = []
    if not (module.__doc__ or "").strip():
        missing.append(modname)
    for name, obj in _public_members(module):
        if not (inspect.getdoc(obj) or "").strip():
            missing.append(f"{modname}.{name}")
        if inspect.isclass(obj):
            for attr, member in vars(obj).items():
                if attr.startswith("_"):
                    continue
                func = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
                if inspect.isfunction(func) or isinstance(member, property):
                    if not (inspect.getdoc(member) or "").strip():
                        missing.append(f"{modname}.{name}.{attr}")
    assert not missing, "Missing docstrings: " + ", ".join(missing)
