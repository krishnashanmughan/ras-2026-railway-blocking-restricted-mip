#!/usr/bin/env python3
"""
candidate_engine.py -- Facility-location-informed hub selection for consolidation candidate
generation.

WHY THIS EXISTS (diagnosed this session, not a guess):
  scc_aware_candidates() and build_zbb_candidates() both pick their hub_pool purely by a
  static yard score (tracks * capacity^0.8), independent of WHERE the thin demand that
  actually needs consolidating is geographically concentrated. Measured against the real
  Benders output: l1x0.5 and l2x0.5 both have ~83/69 unserved classification commodities from
  a demand profile with median vol_ratio 0.167 (same distribution in l3), but l3x0.5 has 373 --
  4.5x more -- despite an IDENTICAL physical network (yard count, track/capacity stats, link
  distances all confirmed equal across layers). The only real difference is l3's demand.csv
  carries 383 more, thinner classification bundles (2013 vs 1630) than l1/l2. A hub pool
  chosen purely by capacity score has no way to notice that these extra thin bundles cluster
  in specific parts of the network that the capacity-only pool doesn't cover.

THE FIX: weighted k-medoids clustering (PAM-style), using REAL shortest-path distance as the
metric and commodity volume as the weight, run over the origin/destination points of exactly
the commodities that need consolidating (volume < their own C4 floor). This is the classical
uncapacitated hub-location / p-median formulation (Campbell 1994; O'Kelly's hub median model):
minimize sum of weighted distances from each demand point to its nearest hub. It directly
targets where consolidation potential is geometrically concentrated, which a capacity ranking
cannot see. Medoids are restricted to yards that are structurally valid hubs (tracks > 0,
capacity > 0) so the result is always usable downstream.

This module only picks WHERE the hubs are. It plugs into the existing candidate-generation
functions as an ADDITIONAL set of hubs unioned into their existing hub_pool -- it doesn't
replace or remove anything already working.
"""

from __future__ import annotations
import numpy as np
from collections import defaultdict
from typing import List, Set, Dict, Tuple, Any


def select_consolidation_hubs(inst, thin_commodities, k, max_iter=15, seed=42) -> List[str]:
    """Weighted k-medoids over the (orig, dest) points of `thin_commodities`, weighted by
    volume, distance = real shortest-path distance (inst.od_dist_matrix). Returns up to k
    yard IDs restricted to valid hub candidates (tracks > 0 and capacity > 0).

    Deterministic: seeding picks the highest-weighted distinct points first (no randomness),
    matching the rest of this pipeline's DETERMINISTIC convention.
    """
    if k <= 0 or not thin_commodities:
        return []

    dist = inst.od_dist_matrix
    yidx = inst.yard_to_idx

    candidate_mask_idx = np.array(sorted(
        yidx[y] for y, info in inst.yard_info.items() if info.tracks > 0 and info.capacity > 0
    ))
    if len(candidate_mask_idx) == 0:
        return []
    candidate_set = set(candidate_mask_idx.tolist())

    points = []
    weights = []
    for b in thin_commodities:
        oi = yidx.get(b.orig)
        di = yidx.get(b.dest)
        if oi is not None:
            points.append(oi)
            weights.append(b.volume * 0.5)
        if di is not None:
            points.append(di)
            weights.append(b.volume * 0.5)
    if not points:
        return []
    points = np.array(points, dtype=np.int64)
    weights = np.array(weights, dtype=np.float64)

    # Deterministic seeding: aggregate weight per distinct point, take the top-k (by weight)
    # that are themselves valid hub candidates; if that's not enough, fall back to the
    # highest-weight points' NEAREST valid candidate hub so every seed is usable.
    uniq_points, inv = np.unique(points, return_inverse=True)
    point_weight = np.zeros(len(uniq_points), dtype=np.float64)
    np.add.at(point_weight, inv, weights)
    order = np.argsort(-point_weight)

    medoids: List[int] = []
    seen: Set[int] = set()
    for oi in order:
        y_idx = int(uniq_points[oi])
        cand = y_idx if y_idx in candidate_set else int(candidate_mask_idx[np.argmin(dist[y_idx, candidate_mask_idx])])
        if cand not in seen:
            medoids.append(cand)
            seen.add(cand)
        if len(medoids) >= k:
            break
    if not medoids:
        return []
    medoids_arr = np.array(medoids, dtype=np.int64)

    for _ in range(max_iter):
        d_to_medoids = dist[np.ix_(points, medoids_arr)]
        d_to_medoids = np.where(np.isfinite(d_to_medoids), d_to_medoids, 1e12)
        assign = np.argmin(d_to_medoids, axis=1)

        new_medoids = medoids_arr.copy()
        changed = False
        for ci in range(len(medoids_arr)):
            mask = assign == ci
            if not np.any(mask):
                continue
            cluster_points = points[mask]
            cluster_weights = weights[mask]
            # PAM-style medoid update, search restricted to this cluster's own member points
            # (plus current medoid) intersected with valid hub candidates -- keeps the update
            # O(cluster_size) instead of O(n_yards) per cluster per iteration.
            trial = np.unique(np.concatenate([cluster_points, medoids_arr[ci:ci + 1]]))
            trial = trial[np.isin(trial, candidate_mask_idx)]
            if len(trial) == 0:
                continue
            d_trial = dist[np.ix_(trial, cluster_points)]
            d_trial = np.where(np.isfinite(d_trial), d_trial, 1e12)
            costs = (d_trial * cluster_weights).sum(axis=1)
            best = int(trial[np.argmin(costs)])
            if best != int(medoids_arr[ci]):
                changed = True
            new_medoids[ci] = best
        medoids_arr = new_medoids
        if not changed:
            break

    return [inst.yards[i] for i in medoids_arr]


def bin_cover_assign(inst, thin_commodities, hub_pool, alpha=0.60, max_rounds=60) -> Dict[Any, List[Tuple[str, str, str]]]:
    """Greedy bin-covering with a REAL exclusive assignment (each commodity gets one hub).

    Why this replaces the potential-based check in bin_cover_thin_demand(): that version marks a
    commodity "covered" if its two legs clear C4 when summed over EVERY thin commodity that
    could use them. Measured on l3x0.5, widening the radius lifted that count from 911 to 1431
    and all 1431 were seeded -- yet served volume did not move at all, because the commodities
    that "could" share a leg actually scattered across different hubs, so no leg accumulated its
    floor and the routes were stripped downstream. Potential volume is an upper bound, not a
    plan.

    This builds an actual plan. Each round scores every hub by how much volume it could cover
    among the still-unassigned commodities, where "cover" is evaluated to a FIXPOINT: compute
    the per-leg volumes, drop the commodities whose legs fall short, recompute (dropping shrinks
    the legs, which can drop more), and repeat until the surviving set is self-consistent. The
    best hub is then committed and its commodities removed from the pool. Concentrating demand
    on progressively fewer hubs is exactly what C4 rewards, and the greedy pick-the-largest-
    coverage rule is the standard bin-covering/set-cover heuristic that carries the usual
    constant-factor guarantee.
    """
    from Mark_13.config import min_block_volume

    yidx = inst.yard_to_idx
    dist = inst.od_dist_matrix

    compat: Dict[Any, List[str]] = {}
    b_by_cid = {}
    for b in thin_commodities:
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        o_idx, d_idx = yidx.get(b.orig), yidx.get(b.dest)
        if o_idx is None or d_idx is None:
            continue
        sp = dist[o_idx, d_idx]
        if not np.isfinite(sp) or sp <= 0:
            continue
        b_by_cid[cid] = b
        hubs = []
        for h in hub_pool:
            if h == b.orig or h == b.dest:
                continue
            h_idx = yidx.get(h)
            if h_idx is None:
                continue
            if dist[o_idx, h_idx] + dist[h_idx, d_idx] <= (1.0 + alpha) * sp + 1e-4:
                hubs.append(h)
        if hubs:
            compat[cid] = hubs
    if not compat:
        return {}

    by_hub = defaultdict(list)
    for cid, hubs in compat.items():
        for h in hubs:
            by_hub[h].append(cid)

    floor_cache: Dict[Tuple[str, str], float] = {}

    def floor_of(u: str, v: str) -> float:
        key = (u, v)
        f = floor_cache.get(key)
        if f is None:
            d = inst.od_dist_lookup.get(u, {}).get(v, np.inf)
            f = np.inf if not np.isfinite(d) else min_block_volume(d, inst.settings)
            floor_cache[key] = f
        return f

    def survivors(h: str, cids) -> list:
        """Fixpoint: keep only commodities whose both legs clear C4 using this hub."""
        cur = list(cids)
        while cur:
            oleg, dleg = defaultdict(float), defaultdict(float)
            for cid in cur:
                b = b_by_cid[cid]
                oleg[b.orig] += b.volume
                dleg[b.dest] += b.volume
            nxt = [cid for cid in cur
                   if oleg[b_by_cid[cid].orig] >= floor_of(b_by_cid[cid].orig, h)
                   and dleg[b_by_cid[cid].dest] >= floor_of(h, b_by_cid[cid].dest)]
            if len(nxt) == len(cur):
                return cur
            cur = nxt
        return cur

    unassigned = set(compat.keys())
    result: Dict[Any, List[Tuple[str, str, str]]] = {}
    for _ in range(max_rounds):
        best_h, best_set, best_score = None, None, 0.0
        for h in sorted(by_hub.keys()):  # deterministic
            cand = [cid for cid in by_hub[h] if cid in unassigned]
            if not cand:
                continue
            keep = survivors(h, cand)
            if not keep:
                continue
            score = sum(b_by_cid[cid].volume for cid in keep)
            if score > best_score:
                best_h, best_set, best_score = h, keep, score
        if not best_h:
            break
        for cid in best_set:
            b = b_by_cid[cid]
            result[cid] = [(b.orig, best_h, b.commodity), (best_h, b.dest, b.commodity)]
            unassigned.discard(cid)
        if not unassigned:
            break
    return result


def bin_cover_thin_demand(inst, thin_commodities, hub_pool, alpha=0.10, margin=1.0,
                          hub_capacity_share=None) -> Dict[Any, List[Tuple[str, str, str]]]:
    """Greedy bin-covering pre-grouping for thin classification demand.

    WHY: C4's minimum block volume is structurally a *bin covering* problem (fill a container
    to AT LEAST a quota, the mirror image of ordinary bin packing's "at most a capacity") over
    which candidate hub-bridge legs get enough combined volume from independent thin
    commodities to legally open. Bin covering has a well-known simple-greedy 2-approximation
    (Csirik/Johnson/Kenyon and follow-on work) -- a well-grounded reason to believe a direct
    greedy construction of "which commodities should share which leg" will reliably find good
    groupings, rather than leaving that coordination question to the Benders master/subproblem
    loop, which was diagnosed this session to barely search at all (converges in 2-3 of a
    25-iteration budget, effectively returning close to its naive starting guess of
    all-commodities-go-direct). Earlier attempts to feed that loop BETTER raw candidates (more
    hubs) made results WORSE, not better, because the loop can't reliably exploit them -- so
    instead of trying to fix the search, this pre-computes a proven-good grouping and hands it
    to the loop as its STARTING point, where `best_upper_bound` tracking (which already keeps
    whatever the first iteration finds if later cuts don't improve on it) will keep it.

    Approach: for each thin commodity, find every hub in `hub_pool` reachable within `alpha`
    circuitous stretch of its own direct shortest path. For each candidate (orig, hub) leg and
    (hub, dest) leg, sum the volume of every thin commodity that COULD use it -- a commodity is
    "bin-covering confirmed" through hub h only if BOTH of its legs independently accumulate
    enough compatible volume to clear their own C4 floor. This is a potential/sufficiency check
    (mirrors the existing `potential_vol` pattern already used elsewhere in this codebase for
    C4 pre-filtering), not a binding assignment -- the actual solver still decides whether to
    use it; this only makes sure a genuinely good option is visible and pre-validated instead of
    hoping the search stumbles onto the same conclusion independently.

    Returns: {cid: [(orig, hub, ctype), (hub, dest, ctype)]} for every thin commodity that has
    at least one hub with both legs confirmed (first such hub found, by hub_pool order).
    """
    from Mark_13.config import min_block_volume

    yidx = inst.yard_to_idx
    dist = inst.od_dist_matrix

    compat: Dict[Any, List[str]] = {}
    b_by_cid = {}
    for b in thin_commodities:
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        o_idx = yidx.get(b.orig)
        d_idx = yidx.get(b.dest)
        if o_idx is None or d_idx is None:
            continue
        sp = dist[o_idx, d_idx]
        if not np.isfinite(sp) or sp <= 0:
            continue
        b_by_cid[cid] = b
        hubs_ok = []
        for h in hub_pool:
            if h == b.orig or h == b.dest:
                continue
            h_idx = yidx.get(h)
            if h_idx is None:
                continue
            total = dist[o_idx, h_idx] + dist[h_idx, d_idx]
            if total <= (1.0 + alpha) * sp + 1e-4:
                hubs_ok.append(h)
        if hubs_ok:
            compat[cid] = hubs_ok

    orig_leg_vol = defaultdict(float)
    dest_leg_vol = defaultdict(float)
    for cid, hubs_ok in compat.items():
        b = b_by_cid[cid]
        for h in hubs_ok:
            orig_leg_vol[(b.orig, h)] += b.volume
            dest_leg_vol[(h, b.dest)] += b.volume

    # `margin` scales the C4 floor a leg must clear on POTENTIAL volume. At margin=1.0 a leg
    # qualifies if it would exactly reach its floor assuming every compatible commodity chose
    # it -- fine for deciding what to SEED (an over-optimistic extra option costs nothing if
    # unused), but too weak for deciding what to WITHHOLD, where being wrong strands the
    # commodity with no fallback. A margin above 1 demands the leg have volume to spare, so it
    # still clears when some of those commodities route elsewhere.
    confirmed_orig_legs = set()
    for (o, h), vol in orig_leg_vol.items():
        d = inst.od_dist_lookup.get(o, {}).get(h, np.inf)
        if np.isfinite(d) and vol >= margin * min_block_volume(d, inst.settings):
            confirmed_orig_legs.add((o, h))

    confirmed_dest_legs = set()
    for (h, dd), vol in dest_leg_vol.items():
        d = inst.od_dist_lookup.get(h, {}).get(dd, np.inf)
        if np.isfinite(d) and vol >= margin * min_block_volume(d, inst.settings):
            confirmed_dest_legs.add((h, dd))

    result: Dict[Any, List[Tuple[str, str, str]]] = {}
    for cid, hubs_ok in compat.items():
        b = b_by_cid[cid]
        for h in hubs_ok:
            if (b.orig, h) in confirmed_orig_legs and (h, b.dest) in confirmed_dest_legs:
                result[cid] = [(b.orig, h, b.commodity), (h, b.dest, b.commodity)]
                break

    if hub_capacity_share is None:
        return result

    # Hub handling capacity (C3) is a SHARED, FINITE resource and bridging spends it. Measured
    # on l3x0.5: bridging 893 commodities succeeded (98% of them got served) yet the case still
    # lost $37.1M, because total served volume FELL by 4,623 cars -- handling cost rose $3.7M
    # and the displaced traffic pushed unserved car-miles up 5.4M. Every bridged commodity adds
    # one reclassification at its hub, so on the layer with the most thin demand the bridges
    # crowd out other traffic competing for the same yards.
    #
    # So this is a knapsack, not a feasibility question: spend each hub's capacity on the
    # commodities that repay it best. The benefit of bridging one commodity is the stress
    # penalty avoided minus what serving it costs:
    #     benefit = v*(5*d_od)  -  v*(d_o->h + d_h->d)  -  v*handling(h)
    # and the capacity it consumes at the hub is exactly v. The volume cancels, so the value
    # per unit of hub capacity is simply
    #     5*d_od - (d_o->h + d_h->d) - handling(h)
    # i.e. long-haul commodities on short bridges through cheap hubs are the ones worth
    # spending capacity on. Rank by that and stop at each hub's budget.
    M = float(inst.settings.get("stress_penalty_M", 5.0))
    per_hub: Dict[str, list] = defaultdict(list)
    for cid, path in result.items():
        b = b_by_cid[cid]
        h = path[0][1]
        d_od = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 0.0)
        d1 = inst.od_dist_lookup.get(b.orig, {}).get(h, 0.0)
        d2 = inst.od_dist_lookup.get(h, {}).get(b.dest, 0.0)
        hc = inst.yard_info[h].handling_cost if h in inst.yard_info else 0.0
        per_hub[h].append((M * d_od - (d1 + d2) - hc, cid, b.volume))

    kept: Dict[Any, List[Tuple[str, str, str]]] = {}
    for h, items in per_hub.items():
        budget = (inst.yard_info[h].capacity if h in inst.yard_info else 0.0) * hub_capacity_share
        items.sort(key=lambda t: (-t[0], t[1]))  # best value per unit capacity first, deterministic
        used = 0.0
        for value, cid, vol in items:
            if value <= 0:
                break
            if used + vol > budget:
                continue
            used += vol
            kept[cid] = result[cid]
    return kept
