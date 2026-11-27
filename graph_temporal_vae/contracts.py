"""Source-only legacy imports for the original Graph-Temporal VAE."""

from aeroimputer.contracts import *

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class InferenceConfig:
    """Validated runtime controls for overlap inference."""

    stride: Optional[int] = None
    n_mc_samples: int = 50
    inference_batch_size: int = 4
    mc_batch_size: int = 1
    interval_lower: float = 0.05
    interval_upper: float = 0.95
    support_context_window: int = 72

    def __post_init__(self):
        if self.stride is not None and self.stride < 1:
            raise ValueError("stride must be positive when provided")
        if self.n_mc_samples < 2:
            raise ValueError("n_mc_samples must be at least 2")
        if self.inference_batch_size < 1 or self.mc_batch_size < 1:
            raise ValueError("inference and MC batch sizes must be positive")
        if not 0.0 < self.interval_lower < self.interval_upper < 1.0:
            raise ValueError("interval bounds must satisfy 0 < lower < upper < 1")
        if self.support_context_window < 1:
            raise ValueError("support_context_window must be positive")

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "InferenceConfig":
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
