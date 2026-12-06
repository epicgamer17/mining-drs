import math
from typing import Any, Mapping, Optional
from ..module import Module
from ..variables import Level
from ..material import Flow, Entity


class Storage(Module):
    """Component representing a storage unit (e.g. tank, stockpile, buffer, bin).

    Directly manages an underlying Level for bulk quantity/mass, while optionally
    tracking arbitrary quality attributes (e.g. grades, concentrations) using
    internal dynamic Levels.

    Supports continuous DRS flows (rates) and discrete DES entities (batches).
    """

    def __init__(
        self,
        name: str = "storage",
        capacity: float = math.inf,
        initial_level: float = 0.0,
        initial_attributes: Optional[Mapping[str, float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self._name = str(name)
        self.capacity = float(capacity)

        # Primary level (bulk quantity / mass)
        self._level = Level(f"{name}_mass", initial_value=float(initial_level), owner=self)
        self._level.lower_threshold = 0.0
        self._level.upper_threshold = self.capacity

        # Dynamic attribute levels: Level value = Total Mass * Concentration
        self._attribute_levels: dict[str, Level] = {}
        if initial_attributes:
            for attr, conc in initial_attributes.items():
                self._ensure_attr(attr, float(initial_level) * float(conc))

    @property
    def level(self) -> float:
        """Get the current bulk level of the storage."""
        return float(self._level.value)

    @level.setter
    def level(self, val: float) -> None:
        """Set the bulk level of the storage."""
        self._level.value = float(val)

    @property
    def rate(self) -> float:
        """Get the net fill/drain rate of the storage."""
        return float(self._level.rate)

    @rate.setter
    def rate(self, val: float) -> None:
        """Set the net fill/drain rate of the storage."""
        self._level.rate = float(val)

    @property
    def is_full(self) -> bool:
        """Return True if storage level is at or above capacity."""
        return self.level >= self.capacity

    @property
    def is_empty(self) -> bool:
        """Return True if storage level is at or below 0."""
        return self.level <= 0.0

    def grade(self, attr: str) -> float:
        """Calculate current instantaneous concentration / grade of an attribute."""
        lvl = self._attribute_levels.get(attr)
        if lvl is None or self.level <= 1e-6:
            return 0.0
        return max(0.0, float(lvl.value) / self.level)

    @property
    def attributes(self) -> dict[str, float]:
        """Return dictionary of current concentrations for all tracked attributes."""
        return {attr: self.grade(attr) for attr in self._attribute_levels}

    def _ensure_attr(self, attr: str, initial_value: float = 0.0) -> Level:
        if attr not in self._attribute_levels:
            lvl = Level(f"{self._name}_{attr}_mass", initial_value=initial_value, owner=self)
            lvl.lower_threshold = 0.0
            self._attribute_levels[attr] = lvl
        return self._attribute_levels[attr]

    # Continuous DRS Flow Interface
    def feed_and_draw(
        self,
        inflow: Flow,
        draw_rate: float,
    ) -> Flow:
        """Feed storage with continuous inflow and draw material at draw_rate.

        Applies exact CSTR conservation of mass, starvation limits, and grade dilution.
        Returns the outgoing Flow with instantaneous storage attributes.
        """
        net_inflow = inflow

        actual_draw = max(0.0, float(draw_rate))
        if self.is_empty or self.level <= 1e-6:
            actual_draw = min(actual_draw, net_inflow.rate)

        # dM/dt = q_in - q_out
        self.rate = net_inflow.rate - actual_draw

        out_attrs = self.attributes
        all_attrs = set(self._attribute_levels.keys()) | set(net_inflow.attributes.keys())
        for attr in all_attrs:
            attr_lvl = self._ensure_attr(attr)
            c_in = net_inflow.attributes.get(attr, 0.0)
            c_out = out_attrs.get(attr, 0.0)
            attr_lvl.rate = (net_inflow.rate * c_in) - (actual_draw * c_out)

        return Flow(rate=actual_draw, attributes=out_attrs)

    # Discrete DES Entity Interface
    def dump(self, entity: Entity) -> None:
        """Receive a discrete packet of material (e.g. truckload, parcel)."""
        self._level.value += entity.mass
        for attr, conc in entity.attributes.items():
            self._ensure_attr(attr).value += entity.mass * conc

    def scoop(self, mass: float) -> Entity:
        """Draw a discrete batch of material from the storage."""
        actual_mass = min(float(mass), self.level)
        out_attrs = self.attributes
        self._level.value -= actual_mass
        for attr, lvl in self._attribute_levels.items():
            lvl.value -= actual_mass * out_attrs.get(attr, 0.0)
        return Entity(mass=actual_mass, attributes=out_attrs)

    def fill(self, amount: float) -> float:
        """Fill storage by amount up to capacity. Returns actual amount filled."""
        space = max(0.0, self.capacity - self.level)
        to_add = min(space, max(0.0, amount))
        self.level += to_add
        return to_add

    def drain(self, amount: float) -> float:
        """Drain storage by amount down to 0. Returns actual amount drained."""
        to_remove = min(self.level, max(0.0, amount))
        self.level -= to_remove
        return to_remove
