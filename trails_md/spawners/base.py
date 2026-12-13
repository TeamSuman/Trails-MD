from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Spawner(ABC):
    """Abstract Strategy interface for spawning outliers from explored space."""

    # False for spawners that resample the LIVE walker ensemble and keep state across
    # calls (weighted ensemble); core.py then does not use them to pick starting
    # frames from an initial trajectory.
    selects_initial_frames: bool = True

    def __init__(
        self,
        seed: int | None = None,
        history_window: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.seed = int(seed) if seed is not None else 42
        # Same window core.py uses (pooled_history_iterations) so spawn indices map
        # to the intended frames; None = full cumulative history.
        self.history_window = history_window
        self.rng = np.random.default_rng(self.seed)

    @abstractmethod
    def sample(self, points: np.ndarray, top_n: int, history: dict[int, Any] | None = None) -> list[int]:
        """Select top_n points from the set of explored points.

        Args:
            points: numpy array of shape (n_points, n_features)
            top_n: number of points to select
            history: optional sampler history used by spawners that need
                cumulative state.

        Returns:
            List of indices of the selected points.
        """
        pass

    def state_dict(self) -> dict[str, Any]:
        """Return serializable state, including RNG state."""
        return {"rng_state": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore serializable state, including RNG state."""
        if state and state.get("rng_state") is not None:
            try:
                self.rng.bit_generator.state = state["rng_state"]
            except Exception:
                pass

# Factory Registry
class SpawnerFactory:
    _spawners = {}

    @classmethod
    def register(cls, name: str, spawner_cls):
        """Register a new spawner implementation."""
        cls._spawners[name] = spawner_cls

    @classmethod
    def get(cls, name: str, **kwargs) -> Spawner:
        """Instantiate a spawner by name."""
        if name not in cls._spawners:
            raise ValueError(f"Unknown spawner method: {name}")
        return cls._spawners[name](**kwargs)
