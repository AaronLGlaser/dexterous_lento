"""RPent robot plugin `allegro` (symlink this folder to <rpent>/robots/allegro)."""

from typing import Any

__all__ = ["get_robot_spec", "get_toolkit"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from robots.allegro import robot_spec

        return getattr(robot_spec, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
