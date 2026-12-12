# -*- coding: utf-8 -*-
"""Unified capacity-constrained matching layer and exact per-second outage lower bound.

Enables controlled apples-to-apples comparison under identical hard-capacity coordination
(fixing untriggered visible cells k_n^fix, respecting V_geo and J=14, and committing via
atomic batch validation so feasible full-load swaps/chains are never falsely rejected):
  - Handcrafted linear/convex edge weights  (MCMF-HO-Atomic)
  - Learned scalar expected HGAT Q-values   (MA-HGDQN + Coord)
  - Learned risk-sensitive HGAT CVaR values (TRA-HGDRL + Coord)
"""

from typing import Callable
import networkx as nx
import numpy as np

from handover.baselines import BaseHandoverPolicy, MCMFHOPolicy
from handover.dynamic_env import DynamicLEOHandoverEnv, EnvStepOutput
from handover.hgat_qrdqn import DRLHandoverAgent


def compute_step_outage_lower_bound(out: EnvStepOutput, env: DynamicLEOHandoverEnv) -> int:
    """Compute exact per-second minimum possible outage cell-seconds fixing untriggered visible cells."""
    snap = out.snap
    trig = out.trigger
    j_cap = env.cfg.J
    n_act, m_cnt = snap.V_geo.shape
    trig_cells = np.flatnonzero(trig.i_trig > 0)
    if len(trig_cells) == 0:
        return 0
    if n_act == 0:
        return len(trig_cells)

    untrig_mask = trig.i_trig == 0
    k_fix = out.Z[:, untrig_mask].sum(axis=1).astype(np.int32)

    G = nx.DiGraph()
    for n in range(n_act):
        rem = max(0, j_cap - int(k_fix[n]))
        if rem > 0:
            G.add_edge(("sat", n), "T", capacity=rem)
    for raw_m in trig_cells:
        m = int(raw_m)
        G.add_edge("S", ("cell", m), capacity=1)
        for raw_n in np.flatnonzero(snap.V_geo[:, m] == 1):
            G.add_edge(("cell", m), ("sat", int(raw_n)), capacity=1)

    if "S" not in G or "T" not in G:
        return len(trig_cells)
    max_connected = int(nx.maximum_flow_value(G, "S", "T"))
    return max(0, len(trig_cells) - max_connected)


def solve_capacity_matching(
    out: EnvStepOutput,
    env: DynamicLEOHandoverEnv,
    trig_cells: np.ndarray,
    edge_utilities: dict[int, dict[int, float]],
    sat_arc_cost_fn: Callable[[int, int, int, float], float] | None = None,
    cost_scale: int = 1000,
    m_big: float = 1000.0,
) -> tuple[np.ndarray, list[list[int]]]:
    """Unified triggered-subset min-cost max-flow capacity matcher maximizing total edge utility.

    Fixes untriggered cells' occupied slots k_n^fix, enforces hard per-satellite capacity
    sum_m x_{m,n} <= J - k_n^fix, prioritizes maximum feasible connectivity first (via
    overflow cost m_big), and maximizes sum_{m} utility(m, n) - sum_{n,l} sat_arc_cost(n, l).

    Args:
        trig_cells:      1D array of triggered cell indices
        edge_utilities:  dict[cell_m -> dict[local_sat_n -> utility_float]] (higher is better)
        sat_arc_cost_fn: optional fn(sat_n, k_fix_n, l_1based, rho_fix_n) -> marginal cost >= 0
    """
    cfg = env.cfg
    snap = out.snap
    trig = out.trigger
    n_act, m_cnt = snap.V_geo.shape
    j_cap = cfg.J

    prop = np.full(m_cnt, -1, dtype=np.int32)
    fallbacks: list[list[int]] = [[] for _ in range(m_cnt)]

    if len(trig_cells) == 0 or n_act == 0:
        return prop, fallbacks

    sat_id_to_local = {int(sid): i for i, sid in enumerate(snap.active_sat_ids)}
    cur_local = np.array(
        [sat_id_to_local.get(int(sid), -1) if sid >= 0 else -1 for sid in out.cell_sat_id],
        dtype=np.int32,
    )

    untrig_mask = trig.i_trig == 0
    Z_fix = out.Z[:, untrig_mask]
    k_fix = Z_fix.sum(axis=1).astype(np.int32)
    rho_fix = (Z_fix * out.d_nm[:, untrig_mask]).sum(axis=1) / float(cfg.K_MAX)

    G = nx.MultiDiGraph()
    n_trig = len(trig_cells)
    G.add_node("S", demand=-n_trig)
    G.add_node("T", demand=n_trig)

    for n in range(n_act):
        rem = max(0, j_cap - int(k_fix[n]))
        if rem <= 0:
            continue
        if sat_arc_cost_fn is None:
            # All remaining capacity on sat n has zero extra handcrafted cost
            G.add_edge(("sat", n), "T", key=0, capacity=rem, weight=0)
        else:
            kf = int(k_fix[n])
            rf = float(rho_fix[n])
            for l in range(1, rem + 1):
                c_arc = float(sat_arc_cost_fn(n, kf, l, rf))
                G.add_edge(("sat", n), "T", key=l, capacity=1, weight=int(round(cost_scale * c_arc)))

    overflow_w = int(round(cost_scale * m_big))
    for raw_m in trig_cells:
        m = int(raw_m)
        c_node = ("cell", m)
        G.add_edge("S", c_node, key=0, capacity=1, weight=0)
        G.add_edge(c_node, "T", key=0, capacity=1, weight=overflow_w)

        u_map = edge_utilities.get(m, {})
        vis = np.flatnonzero(snap.V_geo[:, m] == 1)
        ranked: list[tuple[float, int]] = []
        for raw_n in vis:
            n = int(raw_n)
            util = float(u_map.get(n, -50.0))
            G.add_edge(c_node, ("sat", n), key=0, capacity=1, weight=int(round(-cost_scale * util)))
            ranked.append((-util, n))
        ranked.sort(key=lambda x: x[0])
        fallbacks[m] = [n for _, n in ranked]

    flow_dict = nx.min_cost_flow(G)

    for raw_m in trig_cells:
        m = int(raw_m)
        c_node = ("cell", m)
        chosen_n = -1
        for nbr, key_flows in flow_dict.get(c_node, {}).items():
            if nbr == "T":
                continue
            if sum(key_flows.values()) > 0:
                chosen_n = int(nbr[1])
                break
        if chosen_n < 0:
            prop[m] = -1
        elif chosen_n == int(cur_local[m]) and bool(trig.stay_allowed[m]):
            prop[m] = -1
        else:
            prop[m] = chosen_n

    return prop, fallbacks


class CoordinatedValuePolicy(BaseHandoverPolicy):
    """Wraps any DRLHandoverAgent with the unified capacity-constrained atomic batch matcher.

    Uses the network's exact learned action values (expected Q for MA-HGDQN, adaptive CVaR-Q
    for TRA-HGDRL) as edge utilities in solve_capacity_matching(), augmented with an OOD
    physical overload barrier aligned to smooth_load_norm's linear-to-log breakpoint x0 = 2.5:
      - Inside the linear in-distribution regime (d_nm <= x0, rho_fix <= x0): barrier is
        strictly zero, preserving pure learned HGAT + CVaR preferences and never penalizing Stay.
      - Above x0 (extreme shadowing or exact 3D Bessel inter-satellite CCI spikes): linear
        overload penalties compensate for logarithmic feature compression and Q-value saturation.
    Traffic-blind ablations (agent.traffic_aware == False) automatically disable load barriers.
    """

    bypass_trigger_gate = False
    use_atomic_batch = True

    def __init__(
        self,
        agent: DRLHandoverAgent,
        name: str | None = None,
        sat_bal_tiebreak: float = 0.0,
        ood_thresh: float = 2.5,
        ood_d_weight: float = 1.5,
        ood_rho_weight: float = 0.75,
    ):
        self.agent = agent
        self.name = name if name is not None else f"{agent.name}+Coord"
        self.sat_bal_tiebreak = float(sat_bal_tiebreak)
        self.ood_thresh = float(ood_thresh)
        self.ood_d_weight = float(ood_d_weight)
        self.ood_rho_weight = float(ood_rho_weight)

    def reset(self) -> None:
        self.agent.reset()

    def _use_ood_barrier(self) -> bool:
        return bool(getattr(self.agent, "traffic_aware", True))

    def _build_sat_cost_fn(self) -> Callable[[int, int, int, float], float] | None:
        use_ood = self._use_ood_barrier() and (self.ood_rho_weight > 0.0)
        use_tie = self.sat_bal_tiebreak > 0.0
        if not (use_ood or use_tie):
            return None
        w_tie = self.sat_bal_tiebreak
        w_rho = self.ood_rho_weight
        x0 = self.ood_thresh

        def _sat_cost(_n: int, kf: int, l: int, rf: float) -> float:
            c = w_tie * float(kf + l) if use_tie else 0.0
            if use_ood and rf > x0:
                c += w_rho * (rf - x0)
            return c

        return _sat_cost

    def _build_edge_utilities(
        self,
        out: EnvStepOutput,
        env: DynamicLEOHandoverEnv,
        trig_cells: np.ndarray,
        obs_list: list,
        masked_scores: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> dict[int, dict[int, float]]:
        cfg = env.cfg
        snap = out.snap
        trig = out.trigger
        eps = float(getattr(self.agent, "epsilon", 0.0)) if rng is not None else 0.0
        use_d_barrier = self._use_ood_barrier() and (self.ood_d_weight > 0.0)
        w_d = self.ood_d_weight
        x0 = self.ood_thresh

        edge_utilities: dict[int, dict[int, float]] = {}
        for idx, raw_m in enumerate(trig_cells):
            m = int(raw_m)
            obs_m = obs_list[idx]
            scores_m = masked_scores[idx]
            vis = np.flatnonzero(snap.V_geo[:, m] == 1)
            u_map: dict[int, float] = {}

            valid_acts = [a for a in range(len(scores_m)) if obs_m.action_mask[a] > 0.5]
            valid_vals = [float(scores_m[a]) for a in valid_acts]
            min_valid = min(valid_vals) if valid_vals else -10.0

            # Map valid learned actions (Stay -> cur_sat_local; 1..C -> cand_local_sats[c])
            if obs_m.action_mask[0] > 0.5 and obs_m.cur_sat_local >= 0 and snap.V_geo[obs_m.cur_sat_local, m] == 1:
                u_map[int(obs_m.cur_sat_local)] = float(scores_m[0])

            for c in range(len(obs_m.cand_local_sats)):
                sat_loc = int(obs_m.cand_local_sats[c])
                if sat_loc >= 0 and obs_m.action_mask[1 + c] > 0.5:
                    u_map[sat_loc] = float(scores_m[1 + c])

            # Assign strict fallback utility to remaining visible satellites (below all valid learned actions,
            # well above overflow -1000.0) so maximum connectivity is preserved without distorting learned preferences.
            for raw_n in vis:
                n = int(raw_n)
                if n not in u_map:
                    if n == obs_m.cur_sat_local and (
                        not trig.stay_allowed[m] or (trig.i_force[m] == 1 and snap.rvt_s[n, m] <= cfg.T_cov_s)
                    ):
                        u_map[n] = min_valid - 80.0
                    elif snap.rvt_s[n, m] <= cfg.T_cov_s:
                        u_map[n] = min_valid - 40.0
                    else:
                        u_map[n] = min_valid - 15.0 + 0.5 * min(float(snap.rvt_s[n, m]) / 120.0, 1.0)

            # OOD physical per-link overload barrier (strictly zero when d_nm <= x0 = 2.5)
            if use_d_barrier:
                for n in list(u_map.keys()):
                    d_ex = float(out.d_nm[n, m]) - x0
                    if d_ex > 0.0:
                        u_map[n] -= w_d * d_ex

            # Capacity-feasible epsilon-exploration: boost a random valid action before MCMF matching
            if eps > 0.0 and rng is not None and len(valid_acts) > 1 and float(rng.random()) < eps:
                a_rand = int(rng.choice(valid_acts))
                sat_rand = int(obs_m.cur_sat_local) if a_rand == 0 else int(obs_m.cand_local_sats[a_rand - 1])
                if sat_rand in u_map:
                    u_map[sat_rand] = max(u_map.values()) + 2.5

            edge_utilities[m] = u_map
        return edge_utilities

    def select_actions(
        self, out: EnvStepOutput, env: DynamicLEOHandoverEnv
    ) -> tuple[np.ndarray, list[list[int]] | None]:
        cfg = env.cfg
        trig_cells, obs_list, masked_scores = self.agent.score_triggered_cells(out, env)
        if len(trig_cells) == 0:
            return np.full(cfg.M, -1, dtype=np.int32), [[] for _ in range(cfg.M)]

        edge_utilities = self._build_edge_utilities(out, env, trig_cells, obs_list, masked_scores, rng=None)
        sat_cost_fn = self._build_sat_cost_fn()

        return solve_capacity_matching(
            out=out,
            env=env,
            trig_cells=trig_cells,
            edge_utilities=edge_utilities,
            sat_arc_cost_fn=sat_cost_fn,
        )

    def select_actions_with_obs(
        self,
        out: EnvStepOutput,
        env: DynamicLEOHandoverEnv,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, list[list[int]], dict[int, tuple]]:
        """Coordinated rollout helper returning (prop, fallbacks, decisions) with exact matched discrete actions."""
        cfg = env.cfg
        trig_cells, obs_list, masked_scores = self.agent.score_triggered_cells(out, env)
        if len(trig_cells) == 0:
            return np.full(cfg.M, -1, dtype=np.int32), [[] for _ in range(cfg.M)], {}

        edge_utilities = self._build_edge_utilities(out, env, trig_cells, obs_list, masked_scores, rng=rng)
        sat_cost_fn = self._build_sat_cost_fn()

        prop, fallbacks = solve_capacity_matching(
            out=out,
            env=env,
            trig_cells=trig_cells,
            edge_utilities=edge_utilities,
            sat_arc_cost_fn=sat_cost_fn,
        )

        decisions: dict[int, tuple] = {}
        for idx, raw_m in enumerate(trig_cells):
            m = int(raw_m)
            obs_m = obs_list[idx]
            chosen_sat = int(prop[m])
            if chosen_sat < 0:
                if obs_m.action_mask[0] > 0.5:
                    decisions[m] = (obs_m, 0)
            else:
                matches = np.flatnonzero(obs_m.cand_local_sats == chosen_sat)
                if len(matches) > 0:
                    act = 1 + int(matches[0])
                    if obs_m.action_mask[act] > 0.5:
                        decisions[m] = (obs_m, act)
        return prop, fallbacks, decisions


class MCMFAtomicPolicy(MCMFHOPolicy):
    """MCMF-HO evaluated with atomic batch commit (exact same admission path as CoordinatedValuePolicy)."""

    name = "MCMF-HO(Atomic)"
    use_atomic_batch = True
