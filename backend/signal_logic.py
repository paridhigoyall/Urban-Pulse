"""
Urban Pulse - Adaptive Signal Controller
Paper formula: Tg = T_base + α × D   (α = 1.25, T_base = 15 s)

Improvements
------------
1. Multi-phase support (N lanes, not just 1-vs-1).
2. DQN reinforcement-learning hook (paper listed as future work).
3. Emergency vehicle pre-emption.
4. Hard limits enforced: 8 s ≤ Tg ≤ 90 s.
"""

import math
import random
from collections import deque
from typing import List, Tuple

import torch
import torch.nn as nn
import numpy as np


# ──────────────────────────────────────────────
# Base (paper) controller
# ──────────────────────────────────────────────
class AdaptiveSignalController:
    """
    Density-driven green-time controller (paper baseline).

    Tg = T_base + α × D
    """

    T_BASE  = 15.0   # seconds
    ALPHA   = 1.25   # seconds per density unit
    T_MIN   = 8.0    # safety lower bound
    T_MAX   = 90.0   # safety upper bound

    def calculate_green_time(self, density: float,
                              emergency: bool = False) -> float:
        """
        Parameters
        ----------
        density   : float   vehicles per zone area
        emergency : bool    if True → extend green immediately to T_MAX

        Returns
        -------
        green_time : float  seconds
        """
        if emergency:
            return self.T_MAX

        tg = self.T_BASE + self.ALPHA * density
        return float(np.clip(tg, self.T_MIN, self.T_MAX))


# ──────────────────────────────────────────────
# Multi-phase controller
# ──────────────────────────────────────────────
class MultiPhaseController(AdaptiveSignalController):
    """
    Extends the base controller to handle N competing lanes.

    Each phase is a lane/direction.  The one with highest density
    wins the green; others get a minimum clearance interval.
    """

    CLEARANCE = 3.0   # all-red clearance between phases (seconds)

    def __init__(self, n_phases: int = 4):
        self.n_phases = n_phases

    def phase_schedule(self, densities: List[float],
                       emergency_phase: int | None = None
                       ) -> List[Tuple[int, float]]:
        """
        Parameters
        ----------
        densities       : density for each phase
        emergency_phase : phase index that should get immediate green

        Returns
        -------
        schedule : [(phase_idx, green_time), …] ordered by priority
        """
        if emergency_phase is not None:
            schedule = [(emergency_phase, self.T_MAX)]
            for i, d in enumerate(densities):
                if i != emergency_phase:
                    schedule.append((i, self.T_MIN))
            return schedule

        order   = sorted(range(len(densities)),
                         key=lambda i: densities[i], reverse=True)
        return [(i, self.calculate_green_time(densities[i])) for i in order]


# ──────────────────────────────────────────────
# DQN Agent (future-work improvement from paper)
# ──────────────────────────────────────────────
class DQNNetwork(nn.Module):
    """Small fully-connected Q-network for 1-intersection control."""

    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNSignalAgent:
    """
    Deep Q-Network agent that learns optimal phase durations.

    State  : [density_0, density_1, …, current_phase, elapsed_time]
    Actions: {extend_5s, hold, reduce_5s, next_phase}

    Training is done offline from logged traffic data or in simulation.
    At inference, the trained agent replaces AdaptiveSignalController.
    """

    GAMMA   = 0.95
    LR      = 1e-3
    BATCH   = 64
    MEMORY  = 10_000
    EPS_MIN = 0.01
    EPS_DEC = 0.995

    ACTIONS = ["extend_5s", "hold", "reduce_5s", "next_phase"]

    def __init__(self, n_phases: int = 4):
        self.n_phases  = n_phases
        state_dim      = n_phases + 2    # densities + current_phase + elapsed
        self.q_net     = DQNNetwork(state_dim, len(self.ACTIONS))
        self.target    = DQNNetwork(state_dim, len(self.ACTIONS))
        self.target.load_state_dict(self.q_net.state_dict())
        self.opt       = torch.optim.Adam(self.q_net.parameters(), lr=self.LR)
        self.memory    = deque(maxlen=self.MEMORY)
        self.epsilon   = 1.0
        self.steps     = 0

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(len(self.ACTIONS))
        t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            return self.q_net(t).argmax().item()

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def learn(self):
        if len(self.memory) < self.BATCH:
            return
        batch = random.sample(self.memory, self.BATCH)
        s, a, r, s2, d = map(np.array, zip(*batch))

        s  = torch.FloatTensor(s)
        a  = torch.LongTensor(a)
        r  = torch.FloatTensor(r)
        s2 = torch.FloatTensor(s2)
        d  = torch.FloatTensor(d)

        q_vals  = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze()
        with torch.no_grad():
            q_next = self.target(s2).max(1)[0]
        target_q = r + self.GAMMA * q_next * (1 - d)

        loss = nn.functional.mse_loss(q_vals, target_q)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.opt.step()

        self.epsilon = max(self.EPS_MIN, self.epsilon * self.EPS_DEC)
        self.steps  += 1
        if self.steps % 100 == 0:
            self.target.load_state_dict(self.q_net.state_dict())

    def save(self, path: str = "dqn_signal.pt"):
        torch.save(self.q_net.state_dict(), path)

    def load(self, path: str):
        self.q_net.load_state_dict(torch.load(path, map_location="cpu"))
        self.target.load_state_dict(self.q_net.state_dict())
        self.epsilon = self.EPS_MIN