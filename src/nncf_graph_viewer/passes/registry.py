from collections.abc import Callable
from typing import Any

from nncf_graph_viewer.errors import PassConfigError, UnknownPassError
from nncf_graph_viewer.passes.base import TransformationPass

_REGISTRY: dict[str, type[TransformationPass]] = {}

# registers all available pass names with their classes
def register_pass(name: str) -> Callable[[type[TransformationPass]], type[TransformationPass]]:
    def decorator(cls: type[TransformationPass]) -> type[TransformationPass]:
        _REGISTRY[name] = cls
        return cls
    return decorator


def available_passes() -> list[str]:
    return sorted(_REGISTRY)


def create_pass(name: str, **options: Any) -> TransformationPass:
    try:
        cls = _REGISTRY[name] # finding the pass class
    except KeyError:
        raise UnknownPassError(
            f"Unknown pass '{name}'. Available: {', '.join(available_passes())}"
        ) from None
    try:
        return cls(**options) # create pass object
    except TypeError as exc:
        raise PassConfigError(f"Invalid options for pass '{name}': {exc}") from exc