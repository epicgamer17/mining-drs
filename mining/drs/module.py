import math
from typing import Iterator, Any
from .variables import Variable, Level


class Module:
    """Base class for all DRS models and sub-components.

    Modules are simple, modular components of a simulation.
    """

    def __init__(self) -> None:
        """Initialize the module."""
        self.parent = None

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name != "parent" and isinstance(value, Module):
            value.parent = self

    def variables(self) -> Iterator[Variable]:
        """Recursively yield all variables owned by this module and its sub-components."""
        seen = set()

        def _find_vars(obj):
            if id(obj) in seen:
                return
            seen.add(id(obj))

            if isinstance(obj, Variable):
                yield obj
                return

            dict_items = obj.__dict__.items()
            for k, v in dict_items:
                if isinstance(v, Variable):
                    if id(v) not in seen:
                        seen.add(id(v))
                        yield v
                elif isinstance(v, dict):
                    for item in v.values():
                        yield from _find_vars(item)
                elif isinstance(v, (list, tuple, set)):
                    for item in v:
                        yield from _find_vars(item)
                elif (
                    hasattr(v, "__dict__")
                    and not k.startswith("_")
                    and k != "parent"
                    and not isinstance(
                        v, (int, float, str, bool, bytes)
                    )
                ):
                    yield from _find_vars(v)

        yield from _find_vars(self)

    def modules(self) -> Iterator["Module"]:
        """Recursively yield this module and all nested sub-modules."""
        for _, module in self.named_modules():
            yield module

    def named_modules(self, prefix: str = "") -> Iterator[tuple[str, "Module"]]:
        """Recursively yield (path, module) pairs using dot-separated attribute paths."""
        seen = set()

        def _get_modules(module, module_prefix):
            module_id = id(module)
            if module_id in seen:
                return
            seen.add(module_id)
            yield module_prefix, module

            for k, v in module.__dict__.items():
                if k.startswith("_") or k == "parent":
                    continue
                if isinstance(v, Module):
                    sub_prefix = k if not module_prefix else f"{module_prefix}.{k}"
                    yield from _get_modules(v, sub_prefix)

        yield from _get_modules(self, prefix)

    def _owned_levels(self) -> Iterator[Level]:
        """Yield Level instances held directly by this module (non-recursive).

        Unlike :meth:`variables`, this does not descend into nested modules, so it
        is safe to use for registering the stateful leaves owned by a component.
        """
        seen = set()
        for v in self.__dict__.values():
            if isinstance(v, Level) and id(v) not in seen:
                seen.add(id(v))
                yield v

    def time_to_event(self) -> float:
        """Determines time to next state boundary across all variables in this module based on current rates."""
        min_dt = math.inf
        for var in self.variables():
            dt_for_var = var.time_to_event()
            if 0.0 <= dt_for_var < min_dt:
                min_dt = dt_for_var

        return min_dt

    def step(self, dt: float) -> None:
        """Steps all variables in this module forward by dt."""
        for var in self.variables():
            var.step(dt)

    def is_terminating_condition_met(self) -> bool:
        """Override this to define custom stopping conditions."""
        return False
