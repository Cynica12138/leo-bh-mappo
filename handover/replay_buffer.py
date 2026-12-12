# -*- coding: utf-8 -*-
"""Event-triggered Semi-MDP (SMDP) transition tracker and stratified experience replay buffer."""

from dataclasses import dataclass
import numpy as np

from handover.graph import CellGraphObs, collate_cell_graphs


@dataclass
class SMDPTransition:
    """Event-triggered multi-step transition with deep-copied observations and next_action_mask."""

    obs: CellGraphObs
    action: int                  # 0 = Stay, 1..C_MAX = cand satellite slot
    reward_acc: float            # sum_{k=0}^{delta_t-1} gamma^k r(t+k)
    next_obs: CellGraphObs
    delta_t: int                 # steps elapsed between triggers (1..smdp_max_step)
    done: bool
    is_handover_event: bool      # True if action != 0 or obs.is_mandatory


class SMDPTracker:
    """Tracks per-cell pending triggered decisions and emits SMDP multi-step transitions.

    When max_step is None (true event-to-event SMDP), discounted rewards accumulate until the
    cell's next real triggered decision epoch (i_trig == 1). When finalize_on_done is False,
    incomplete trailing intervals at the episode time limit are discarded so every replay
    transition connects two real triggered decision states without time-limit truncation bias.
    """

    def __init__(
        self,
        num_cells: int,
        gamma: float,
        max_step: int | None = None,
        finalize_on_done: bool = False,
    ):
        self.num_cells = num_cells
        self.gamma = float(gamma)
        self.max_step = None if max_step is None else int(max_step)
        self.finalize_on_done = bool(finalize_on_done)
        self._pending: list[dict | None] = [None] * num_cells

    def reset(self) -> None:
        self._pending = [None] * self.num_cells

    def record_decision(self, cell_id: int, obs: CellGraphObs, action: int) -> None:
        self._pending[cell_id] = {
            "obs": obs.copy(),
            "action": int(action),
            "reward_acc": 0.0,
            "steps": 0,
            "discount": 1.0,
            "is_ho": (int(action) != 0) or obs.is_mandatory,
        }

    def accumulate_step_rewards(self, rewards: np.ndarray) -> None:
        for m in range(self.num_cells):
            pend = self._pending[m]
            if pend is not None:
                pend["reward_acc"] += pend["discount"] * float(rewards[m])
                pend["discount"] *= self.gamma
                pend["steps"] += 1

    def pop_ready_cells(self, triggered_mask: np.ndarray, done: bool) -> list[int]:
        """Return cell IDs whose pending transition should finalize at the current step."""
        ready = []
        for m in range(self.num_cells):
            pend = self._pending[m]
            if pend is None or pend["steps"] == 0:
                continue
            if done:
                if self.finalize_on_done:
                    ready.append(m)
            else:
                hit_trig = triggered_mask[m] > 0
                hit_cap = (self.max_step is not None) and (pend["steps"] >= self.max_step)
                if hit_trig or hit_cap:
                    ready.append(m)
        return ready

    def finalize(self, cell_id: int, next_obs: CellGraphObs, done: bool) -> SMDPTransition | None:
        pend = self._pending[cell_id]
        if pend is None or pend["steps"] == 0:
            return None
        tr = SMDPTransition(
            obs=pend["obs"],
            action=pend["action"],
            reward_acc=float(pend["reward_acc"]),
            next_obs=next_obs.copy(),
            delta_t=int(pend["steps"]),
            done=bool(done),
            is_handover_event=bool(pend["is_ho"]),
        )
        self._pending[cell_id] = None
        return tr


class StratifiedSMDPReplayBuffer:
    """Two-pool stratified replay buffer separating handover/mandatory events from routine Stay events."""

    def __init__(self, capacity: int = 80000, ho_sample_frac: float = 0.75):
        self.cap_ho = int(capacity * 0.7)
        self.cap_stay = max(1, capacity - self.cap_ho)
        self.ho_sample_frac = float(ho_sample_frac)
        self._ho_buf: list[SMDPTransition] = []
        self._stay_buf: list[SMDPTransition] = []
        self._ho_ptr = 0
        self._stay_ptr = 0

    def __len__(self) -> int:
        return len(self._ho_buf) + len(self._stay_buf)

    def push(self, tr: SMDPTransition) -> None:
        if tr.is_handover_event:
            if len(self._ho_buf) < self.cap_ho:
                self._ho_buf.append(tr)
            else:
                self._ho_buf[self._ho_ptr] = tr
            self._ho_ptr = (self._ho_ptr + 1) % self.cap_ho
        else:
            if len(self._stay_buf) < self.cap_stay:
                self._stay_buf.append(tr)
            else:
                self._stay_buf[self._stay_ptr] = tr
            self._stay_ptr = (self._stay_ptr + 1) % self.cap_stay

    def sample_transitions(self, batch_size: int, rng: np.random.Generator) -> list[SMDPTransition]:
        n_ho_avail = len(self._ho_buf)
        n_st_avail = len(self._stay_buf)
        if n_ho_avail + n_st_avail == 0:
            raise RuntimeError("Cannot sample from empty replay buffer.")
        if batch_size <= 0:
            return []

        if n_ho_avail > 0 and n_st_avail > 0:
            n_ho = min(n_ho_avail, max(1, int(round(batch_size * self.ho_sample_frac))))
            n_st = batch_size - n_ho
            idx_ho = rng.integers(0, n_ho_avail, size=n_ho)
            idx_st = rng.integers(0, n_st_avail, size=n_st)
            return [self._ho_buf[i] for i in idx_ho] + [self._stay_buf[i] for i in idx_st]
        elif n_ho_avail > 0:
            idx = rng.integers(0, n_ho_avail, size=batch_size)
            return [self._ho_buf[i] for i in idx]
        else:
            idx = rng.integers(0, n_st_avail, size=batch_size)
            return [self._stay_buf[i] for i in idx]

    @staticmethod
    def collate_transitions(batch: list[SMDPTransition]) -> dict[str, np.ndarray]:
        obs_b = collate_cell_graphs([tr.obs for tr in batch])
        next_obs_b = collate_cell_graphs([tr.next_obs for tr in batch])
        return {
            "obs": obs_b,
            "next_obs": next_obs_b,
            "action": np.array([tr.action for tr in batch], dtype=np.int64),
            "reward": np.array([tr.reward_acc for tr in batch], dtype=np.float32),
            "delta_t": np.array([tr.delta_t for tr in batch], dtype=np.float32),
            "done": np.array([1.0 if tr.done else 0.0 for tr in batch], dtype=np.float32),
        }

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        return self.collate_transitions(self.sample_transitions(batch_size, rng))


class FrozenCostReplay:
    """Compact on-policy SMDP intervals for a *frozen* feature extractor.

    Only executed, representable actions start/end intervals. A masked fallback
    or outage still contributes to the previous action's elapsed time and cost.
    Time-limit tails are discarded. No change to the legacy reward replay.
    """

    def __init__(self, cells: int, feature_dim: int, gamma: float, capacity: int = 32768):
        self.gamma = gamma
        self.features = np.empty((capacity, feature_dim), np.float32)
        self.next_features = np.empty_like(self.features)
        self.cost = np.empty(capacity, np.float32)
        self.discount = np.empty(capacity, np.float32)
        self.size = self.cursor = 0
        self.pending = np.zeros((cells, feature_dim), np.float32)
        self.valid = np.zeros(cells, bool)
        self.returns = np.zeros(cells, np.float64)
        self.steps = np.zeros(cells, np.int64)
        self.observed = np.zeros(cells, bool)
        self.reset_episode()

    def reset_episode(self):
        self.valid.fill(False)
        self.returns.fill(0)
        self.steps.fill(0)
        self.observed.fill(False)
        self.accepted = self.empty = self.unassigned = self.masked = 0

    def step(self, executed, service, admission, triggered):
        """Close old intervals before crediting the current second to the new decision."""
        for m in triggered:
            if m not in executed:
                if admission.new_cell_sat_id[m] < 0:
                    self.unassigned += 1
                else:
                    self.masked += 1
        for m, feature in executed.items():
            if self.valid[m] and self.observed[m]:
                i = self.cursor
                self.features[i] = self.pending[m]
                self.next_features[i] = feature
                self.cost[i] = self.returns[m]
                self.discount[i] = self.gamma ** int(self.steps[m])
                self.cursor = (i + 1) % len(self.cost)
                self.size = min(self.size + 1, len(self.cost))
                self.accepted += 1
            elif self.valid[m]:
                self.empty += 1
            self.pending[m] = feature
            self.valid[m] = True
            self.observed[m] = False
            self.returns[m] = 0.0
            self.steps[m] = 0
        exits = service.cell_served_rt_pkts + service.cell_expired_rt_pkts
        measured = self.valid & (exits > 1e-9)
        self.observed |= measured
        self.returns[measured] += self.gamma ** self.steps[measured] * service.cell_rt_drop_rate[measured]
        self.steps[self.valid] += 1

    def sample(self, rng, batch_size):
        if not self.size:
            raise ValueError("No completed RT intervals")
        i = rng.integers(0, self.size, size=batch_size)
        return self.features[i], self.next_features[i], self.cost[i], self.discount[i]
