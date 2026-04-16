"""
Urban Pulse - Density Calculator + Multi-Intersection Coordinator

Paper shortcoming addressed:
  "the system currently optimises individual intersections in isolation;
   neighbouring intersections can end up working against each other
   without coordination."

Fix: Green-wave coordinator that synchronises adjacent intersections
     using a shared density bus.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List


# ──────────────────────────────────────────────
# Density calculation (paper formula)
# ──────────────────────────────────────────────
def calculate_density(vehicle_count: int,
                      zone_area_m2: float) -> float:
    """
    D = Nᵥ / Aᵣ   (paper Section IV-B)

    Parameters
    ----------
    vehicle_count : number of vehicles in the ROI
    zone_area_m2  : area of the detection zone in m²

    Returns
    -------
    density : float   vehicles / m²
    """
    if zone_area_m2 <= 0:
        raise ValueError("Zone area must be positive.")
    return vehicle_count / zone_area_m2


# ──────────────────────────────────────────────
# Per-intersection state
# ──────────────────────────────────────────────
@dataclass
class IntersectionState:
    intersection_id: str
    density:         float = 0.0
    green_time:      float = 15.0
    last_updated:    float = field(default_factory=time.time)
    congested:       bool  = False           # density > threshold
    CONGESTION_THR:  float = 25.0            # paper's rerouting trigger


# ──────────────────────────────────────────────
# Multi-intersection coordinator (NEW)
# ──────────────────────────────────────────────
class IntersectionCoordinator:
    """
    Green-wave coordinator for a linear corridor of intersections.

    Algorithm
    ---------
    1. Collect density reports from all intersections.
    2. For each pair of adjacent intersections (i, i+1), if i is
       congested and i+1 is not, extend i+1's green to absorb overflow.
    3. If the whole corridor is congested, activate rerouting for all.

    This is a simple heuristic; replace with a MILP or RL policy for
    production deployment.
    """

    OFFSET_FACTOR  = 0.6     # fraction of upstream green to pre-extend
    CONGESTION_THR = 25.0

    def __init__(self, intersection_ids: List[str],
                 rerouting_callback=None):
        """
        intersection_ids : ordered list (upstream → downstream)
        rerouting_callback : callable(intersection_id) to push alt routes
        """
        self.ids   = intersection_ids
        self.state: Dict[str, IntersectionState] = {
            iid: IntersectionState(intersection_id=iid)
            for iid in intersection_ids
        }
        self._reroute = rerouting_callback

    # ── public ────────────────────────────────
    def update(self, intersection_id: str,
               density: float, green_time: float) -> None:
        """Report latest state from one intersection."""
        s = self.state[intersection_id]
        s.density      = density
        s.green_time   = green_time
        s.last_updated = time.time()
        s.congested    = density > self.CONGESTION_THR

    def coordinate(self) -> Dict[str, float]:
        """
        Compute adjusted green times for all intersections.

        Returns
        -------
        adjustments : {intersection_id → adjusted_green_time}
        """
        adjustments = {iid: self.state[iid].green_time for iid in self.ids}

        for i in range(len(self.ids) - 1):
            up_id   = self.ids[i]
            down_id = self.ids[i + 1]
            up_s    = self.state[up_id]
            down_s  = self.state[down_id]

            if up_s.congested and not down_s.congested:
                # Pre-extend downstream green to absorb upstream overflow
                offset = up_s.green_time * self.OFFSET_FACTOR
                adjustments[down_id] = min(
                    90.0, down_s.green_time + offset
                )

            if up_s.congested and down_s.congested:
                # Both jammed – trigger rerouting for upstream
                if self._reroute:
                    self._reroute(up_id)

        return adjustments

    def summary(self) -> None:
        """Print corridor status to stdout."""
        print("\n── Corridor Status ──────────────────────")
        for iid in self.ids:
            s = self.state[iid]
            status = "🔴 CONGESTED" if s.congested else "🟢 OK"
            print(f"  {iid:20s}  D={s.density:.1f}  "
                  f"Tg={s.green_time:.1f}s  {status}")
        print("─────────────────────────────────────────\n")