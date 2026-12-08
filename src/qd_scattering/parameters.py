"""Material and Ewald parameters for the rectangular monolayer."""

from dataclasses import dataclass
from numbers import Integral
import numpy as np


@dataclass(frozen=True)
class Dot:
    core: float = 1.0
    shell: float = 3.0
    mc: float = 0.02
    ms: float = 0.076
    mh: float = 0.04
    vc: float = 400.0
    vs: float = -600.0

    def __post_init__(self):
        if not np.all(np.isfinite(list(vars(self).values()))) or not (
            0 < self.core < self.shell and min(self.mc, self.ms, self.mh) > 0
        ):
            raise ValueError(
                "Require finite parameters, positive masses, 0 < core < shell"
            )


@dataclass(frozen=True)
class EwaldSettings:
    """Reference split with physical eta in nm², or automatic eta when zero.

    Set reference=True to use explicit cutoffs at every energy. The fast
    backend has its own eta convention and is configured using solve's eta.
    Cutoffs also apply to the near-grazing reference fallback.
    """

    reference: bool = False
    eta_nm2: float = 0.0
    real_cutoff: int = 6
    reciprocal_cutoff: int = 9

    def __post_init__(self):
        if not np.isfinite(self.eta_nm2) or self.eta_nm2 < 0:
            raise ValueError("Reference eta must be finite and nonnegative")
        for cutoff in (self.real_cutoff, self.reciprocal_cutoff):
            if (
                isinstance(cutoff, bool)
                or not isinstance(cutoff, Integral)
                or cutoff < 1
            ):
                raise ValueError("Ewald cutoffs must be positive integers")
