"""Self-registration of plugin classes through ``__init_subclass__``.

Why not a metaclass? ``__init_subclass__`` (PEP 487) does the same job for
this use case with no metaclass conflicts (``Provider`` already uses ``ABCMeta``)
and is easier to read: declaring ``class Foo(Provider, name="foo")`` is enough
to make ``Foo`` appear in the catalogue.
"""

from __future__ import annotations

from typing import Any, ClassVar, TypeVar

T = TypeVar("T", bound="AutoRegister")


class AutoRegister:
    """Mixin: subclasses declared with ``name=...`` register themselves.

    Each *family* (providers, strategies) defines its own ``_registry`` dict in
    its base class body; all its subclasses share it. Subclasses declared
    without ``name`` (abstract intermediates) are simply not registered.
    """

    _registry: ClassVar[dict[str, type[Any]]]
    name: ClassVar[str]

    def __init_subclass__(cls, /, name: str | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if name is None:
            return
        registry = cls._registry
        if name in registry:
            raise ValueError(
                f"{cls.__qualname__}: name {name!r} is already registered by "
                f"{registry[name].__qualname__}"
            )
        registry[name] = cls
        cls.name = name

    @classmethod
    def available(cls) -> tuple[str, ...]:
        """Names of all registered implementations, sorted."""
        return tuple(sorted(cls._registry))

    @classmethod
    def create(cls: type[T], name: str, **kwargs: Any) -> T:
        """Instantiate the implementation registered as ``name``."""
        try:
            implementation = cls._registry[name]
        except KeyError:
            raise KeyError(
                f"unknown {cls.__name__} {name!r}; available: {', '.join(cls.available())}"
            ) from None
        return implementation(**kwargs)  # type: ignore[no-any-return]
