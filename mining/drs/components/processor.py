import math
from typing import Any, Callable, Mapping, Optional
from ..module import Module
from ..variables import Level
from ..material import Flow, Entity


class Processor(Module):
    """Component representing an arbitrary processing unit (e.g. crusher, mill, separator, reactor).

    Supports rate regulation, attribute transformations, separation into multiple streams,
    and discrete entity processing.
    """

    def __init__(
        self,
        name: str = "processor",
        max_rate: float = math.inf,
        process_fn: Optional[Callable[[Flow], Flow | tuple[Flow, ...]]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self._name = str(name)
        self.max_rate = float(max_rate)
        self.target_rate = self.max_rate
        self.efficiency = 1.0
        self.process_fn = process_fn

        # Built-in cumulative processed level
        self.cumulative_processed = Level(
            f"{name}_cumulative_processed",
            initial_value=0.0,
            owner=self,
        )

    @property
    def actual_rate(self) -> float:
        """Get actual operating rate considering max_rate and efficiency."""
        return min(self.target_rate, self.max_rate) * self.efficiency

    @property
    def output_rate(self) -> float:
        """Get output flow rate from the processor."""
        return self.actual_rate

    @property
    def rate(self) -> float:
        """Get or set the operating rate."""
        return self.actual_rate

    @rate.setter
    def rate(self, val: float) -> None:
        """Set the target operating rate."""
        self.target_rate = float(val)

    def process(self, inflow: Flow) -> Flow | tuple[Flow, ...]:
        """Process an incoming continuous Flow.

        If a custom process_fn is defined, delegates to it.
        Otherwise, applies rate-limiting and passes quality attributes through.
        """
        self.rate = inflow.rate
        self.cumulative_processed.rate = self.actual_rate

        if self.process_fn is not None:
            return self.process_fn(inflow)

        return Flow(rate=self.actual_rate, attributes=dict(inflow.attributes))

    def separate(
        self,
        inflow: Flow,
        recoveries: Mapping[str, float],
        mass_pull: float,
    ) -> tuple[Flow, Flow]:
        """Separate an incoming Flow into two streams (e.g. concentrate & tailings).

        mass_pull: Fraction of total mass reporting to the first stream (0 < mass_pull < 1).
        recoveries: Fraction of each attribute reporting to the first stream (0 <= R <= 1).
        """
        self.rate = inflow.rate
        self.cumulative_processed.rate = self.actual_rate

        q_feed = self.actual_rate
        p = max(1e-6, min(1.0 - 1e-6, float(mass_pull)))
        q_1 = q_feed * p
        q_2 = q_feed * (1.0 - p)

        attrs_1 = {}
        attrs_2 = {}
        for attr, c_feed in inflow.attributes.items():
            r = recoveries.get(attr, p)
            attrs_1[attr] = (c_feed * r) / p
            attrs_2[attr] = (c_feed * (1.0 - r)) / (1.0 - p)

        return Flow(rate=q_1, attributes=attrs_1), Flow(rate=q_2, attributes=attrs_2)

    def process_entity(self, entity: Entity) -> Entity:
        """Process a discrete Entity."""
        self.cumulative_processed.value += entity.mass
        return Entity(mass=entity.mass, attributes=dict(entity.attributes))
