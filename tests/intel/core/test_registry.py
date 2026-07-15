import pytest

from app.intel.core.errors import RegistryError
from app.intel.core.registry import Registry


def test_register_and_get():
    reg: Registry[int] = Registry("number")
    reg.register("one", 1)
    assert reg.get("one") == 1
    assert "one" in reg
    assert reg.maybe("two") is None


def test_duplicate_raises_unless_replace():
    reg: Registry[int] = Registry("number")
    reg.register("k", 1)
    with pytest.raises(RegistryError, match="duplicate number key 'k'"):
        reg.register("k", 2)
    assert reg.get("k") == 1
    reg.register("k", 2, replace=True)
    assert reg.get("k") == 2


def test_unknown_key_error_lists_known():
    reg: Registry[int] = Registry("engine")
    reg.register("technical", 1)
    reg.register("volume", 2)
    with pytest.raises(RegistryError, match="unknown engine 'macro'.*technical, volume"):
        reg.get("macro")


def test_empty_key_rejected():
    reg: Registry[int] = Registry("thing")
    with pytest.raises(RegistryError, match="empty key"):
        reg.register("", 1)


def test_iteration_is_insertion_ordered():
    reg: Registry[int] = Registry("n")
    for i, key in enumerate(["c", "a", "b"]):
        reg.register(key, i)
    assert reg.keys() == ("c", "a", "b")
    assert reg.values() == (0, 1, 2)
    assert list(reg) == ["c", "a", "b"]
    assert len(reg) == 3


def test_decorator_reads_key_attribute():
    reg: Registry[type] = Registry("engine")

    @reg.add
    class TechnicalEngine:
        key = "technical"

    assert reg.get("technical") is TechnicalEngine


def test_decorator_with_explicit_key():
    reg: Registry[object] = Registry("scorer")

    @reg.add(key="composite")
    def make_scorer():
        return "scorer"

    assert reg.get("composite") is make_scorer


def test_decorator_without_key_attribute_raises():
    reg: Registry[object] = Registry("engine")
    with pytest.raises(RegistryError, match="`.key` attribute"):
        reg.add(object())
