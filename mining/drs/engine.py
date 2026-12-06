from dataclasses import dataclass
from typing import Any, Callable, List, Optional


@dataclass
class SimResult:
    """Encapsulates the final results of a simulation run."""

    steps: int
    duration: float
    history: Optional[Any] = None
    terminated_reason: str = "until_reached"

    def summary(self) -> str:
        """Returns a string summary of the simulation run."""
        lines = [
            "--- Simulation Summary ---",
            f"Termination Reason : {self.terminated_reason}",
            f"Simulated Time     : {self.duration:.2f}",
            f"Engine Steps       : {self.steps:,}",
        ]
        if self.history is not None:
            lines.append(f"Telemetry Records  : {len(self.history):,}")
        return "\n".join(lines)


class DRSEngine:

    def __init__(self, max_step_size: float = 1.0):
        self.max_step_size = float(max_step_size)
        self.components: List[Any] = []
        self._step_handlers: List[Callable[[float], None]] = []
        self.telemetry: Optional[Any] = None
        self.current_time: float = 0.0

    def register(self, *components: Any) -> None:
        """Registers components to be simulated."""
        for comp in components:
            if comp not in self.components:
                self.components.append(comp)

    def attach_telemetry(self, telemetry: Any) -> None:
        """Attach a Telemetry object to the engine."""
        self.telemetry = telemetry

    def variables(self):
        """Yield every variable owned by the registered components.

        Lets ``Telemetry(model=engine)`` record the full state of the flat
        leaf components without passing a wrapper module.
        """
        seen = set()
        for comp in self.components:
            for variable in comp.variables():
                if id(variable) not in seen:
                    seen.add(id(variable))
                    yield variable

    def on_step(self, fn: Callable[[float], None]) -> Callable[[float], None]:
        """Decorator to register a control policy callback."""
        self._step_handlers.append(fn)
        return fn

    def run(
        self, until: Optional[float] = None, max_time: Optional[float] = None
    ) -> SimResult:
        if until is None:
            if max_time is not None:
                until = max_time
            else:
                raise ValueError("Must specify 'until' or 'max_time'")
        current_time = 0.0
        self.current_time = current_time
        steps = 0

        terminated_reason = "until_reached"

        if self.telemetry is not None:
            self.telemetry.snapshot(current_time)

        while current_time < until:
            self.current_time = current_time

            # Check if terminating condition is met
            terminated = False
            for comp in self.components:
                if comp.is_terminating_condition_met():
                    terminated = True
                    break
            if terminated:
                terminated_reason = "condition_met"
                break

            # 1. Execute control policies at time t
            for handler in self._step_handlers:
                handler(current_time)

            # 2. Determine time to next state boundary across all components
            dt = self.max_step_size

            # Don't step past simulation end
            if current_time + dt > until:
                dt = until - current_time

            for comp in self.components:
                event_dt = comp.time_to_event()
                if event_dt >= 0.0:
                    dt = min(dt, event_dt)

            # 3. Tell each component to step forward by dt
            for comp in self.components:
                comp.step(dt)

            current_time += dt
            self.current_time = current_time
            steps += 1

            if self.telemetry is not None:
                self.telemetry.snapshot(current_time)

        df = self.telemetry.to_dataframe() if self.telemetry else None

        return SimResult(
            steps=steps,
            duration=current_time,
            history=df,
            terminated_reason=terminated_reason,
        )