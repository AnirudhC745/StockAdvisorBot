"""Generic keyed registry — the platform's plugin seam.

Engines, providers, scorers, and signal policies all resolve by key from a
Registry. Registries are populated once at import time and are the only
sanctioned module-level state in the platform (ARCHITECTURE.md D10); a
duplicate registration raises rather than silently replacing, which turns
double-import bugs into loud failures.
"""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar, overload

from app.intel.core.errors import RegistryError

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        """`kind` names what this registry holds ("feature engine",
        "data provider", …) and appears in every error message."""
        self._kind = kind
        self._items: dict[str, T] = {}

    # ---- registration ---------------------------------------------------------

    def register(self, key: str, item: T, *, replace: bool = False) -> T:
        if not key:
            raise RegistryError(f"cannot register a {self._kind} under an empty key")
        if key in self._items and not replace:
            raise RegistryError(
                f"duplicate {self._kind} key {key!r} (pass replace=True to override)")
        self._items[key] = item
        return item

    @overload
    def add(self, item: T) -> T: ...
    @overload
    def add(self, *, key: str) -> Callable[[T], T]: ...

    def add(self, item: T | None = None, *, key: str | None = None):
        """Decorator form. `@registry.add` reads `item.key`;
        `@registry.add(key="x")` registers under an explicit key."""
        if item is not None:
            found = getattr(item, "key", None)
            if not found:
                raise RegistryError(
                    f"@add needs the {self._kind} to expose a non-empty `.key` "
                    f"attribute (got {item!r}); or use @add(key=...)")
            return self.register(found, item)

        def decorate(obj: T) -> T:
            return self.register(key, obj)  # type: ignore[arg-type]
        return decorate

    # ---- lookup ---------------------------------------------------------------

    def get(self, key: str) -> T:
        try:
            return self._items[key]
        except KeyError:
            known = ", ".join(self._items) or "<none registered>"
            raise RegistryError(
                f"unknown {self._kind} {key!r}; known: {known}") from None

    def maybe(self, key: str) -> T | None:
        return self._items.get(key)

    # ---- iteration (insertion order, deterministic) ----------------------------

    def keys(self) -> tuple[str, ...]:
        return tuple(self._items)

    def values(self) -> tuple[T, ...]:
        return tuple(self._items.values())

    def items(self) -> tuple[tuple[str, T], ...]:
        return tuple(self._items.items())

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __repr__(self) -> str:
        return f"Registry({self._kind!r}, {len(self._items)} item(s))"
