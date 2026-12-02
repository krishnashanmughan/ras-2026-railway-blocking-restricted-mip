#!/usr/bin/env python3
"""
Undefeated Hybrid Benders-Lagrangian Decomposition Pipeline for Railway Service Design.
Built by Google Antigravity Joint Benders Taskforce (Team 1 Math, Team 2 MIP, Team 3 HPC).

UPDATED v2.1: Adaptive iteration scaling for 0.5x/1.0x/2.0x multipliers
NOW USING GUROBI AS THE MIP SOLVER.
"""

import time, sys, json, math, argparse
from datetime import datetime, timezone

def print_timestamp(label):
    now_str = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
    print(f"\n[{label} | TIMESTAMP: {now_str}]")

import numpy as np
from collections import defaultdict, deque
import heapq
from scipy.sparse import csr_matrix, coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components

# ---- Gurobi import ----
import gurobipy as gp
from gurobipy import GRB

# ---- Import modules from Mark_13 ----
from Mark_13.data_loader import load_instance, Instance
from Mark_13.config import (
    DEFAULT_SETTINGS, min_block_volume, crosses_class_i,
    normalize_railroad, is_direct_only, is_classification,
    MAX_CIRCUITOUS_RATIO,
)
from Mark_13.exporter import SolutionExporter, export_solution
from Mark_13.physical_router import PhysicalRouter
from Mark_13.primal_builder import ServiceNetwork

# ----------------------------------------------------------------------
# Phase 0: Vectorized Candidate Generator (0.05 Corridor)
# ----------------------------------------------------------------------
# ============================================================================
# STOCHASTICITY CONTROL LAYER
# ============================================================================

import random

# ---------------------------------------------------------------------------
# CANDIDATE-GENERATION EXPERIMENT KNOBS (unchanged)
# ---------------------------------------------------------------------------

BINCOVER_ALPHA = None
KMEDOID_HUB_MULT = 3.0

def compute_num_hubs_scaled(inst):
    total_class_vol = sum(b.volume for b in inst.classification_bundles)
    mean_c4_floor = 700.0
    ideal_hubs = int(np.sqrt(total_class_vol / (1.5 * mean_c4_floor)))
    num_hubs = int(np.clip(ideal_hubs, 12, 100))
    return num_hubs

def compute_max_benders_iterations(inst):
    n_commodities = len(inst.classification_bundles) + len(inst.direct_bundles)
    n_blocks_rough = len(inst.yards) * 5
    max_iters = min(45, max(15, n_blocks_rough // 500))
    return max_iters

def seed_for_determinism(layer: str, multiplier: float, seed_offset: int = 0):
    layer_val = {'l1': 1, 'l2': 2, 'l3': 3}.get(layer.lower(), 1)
    mult_val = int(multiplier * 10)
    seed = (layer_val * 1000 + mult_val * 100 + seed_offset) % (2**31 - 1)
    random.seed(seed)
    np.random.seed(seed)
    return seed

# ============================================================================
# MODIFIED CANDIDATE GENERATOR (DETERMINISTIC) – unchanged
# ============================================================================

def scc_aware_candidates(inst, alpha=0.05):
    yidx = inst.yard_to_idx
    yard_ids = inst.yards
    dist = inst.od_dist_matrix
    B_k = {}
    Y_k = {}

    yard_c3 = np.array([inst.yard_info[y].capacity if y in inst.yard_info else 0 for y in inst.yards])
    yard_c2 = np.array([inst.yard_info[y].tracks if y in inst.yard_info else 0 for y in inst.yards])
    
    num_hubs = compute_num_hubs_scaled(inst)
    
    anchor_yards = set()
    thin_commodities = []
    for b in inst.classification_bundles:
        d = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
        min_v = min_block_volume(d, inst.settings)
        if b.volume >= min_v:
            anchor_yards.add(b.orig)
            anchor_yards.add(b.dest)
        else:
            thin_commodities.append(b)

    yard_score = np.zeros(len(inst.yards))
    for i, y in enumerate(inst.yards):
        if y in inst.yard_info:
            yard_score[i] = inst.yard_info[y].tracks * (inst.yard_info[y].capacity ** 0.8)

    top_hub_indices = np.argsort(-yard_score)[:num_hubs]
    top_hubs = [inst.yards[i] for i in top_hub_indices]
    hub_pool = sorted(list(set(top_hubs) | anchor_yards))

    print(f"[Phase 0] Deterministic hub selection: {len(hub_pool)} hubs (num_hubs={num_hubs}, anchors={len(anchor_yards)})")

    from candidate_engine import select_consolidation_hubs, bin_cover_thin_demand
    _k_bridge = int(round(num_hubs * KMEDOID_HUB_MULT))
    kmedoid_count = min(round(num_hubs * 0.4), 70)
    kmedoid_hubs = select_consolidation_hubs(inst, thin_commodities, k=kmedoid_count, seed=42)
    if KMEDOID_HUB_MULT != 1.0:
        print(f"[Phase 0] bridge-search k-medoid hubs: {_k_bridge} (base {num_hubs}, "
              f"mult {KMEDOID_HUB_MULT})")
    bincover_hub_pool = sorted(set(hub_pool) | set(kmedoid_hubs))
    _bc_alpha = alpha if BINCOVER_ALPHA is None else BINCOVER_ALPHA
    bin_cover_result = bin_cover_thin_demand(inst, thin_commodities, bincover_hub_pool,
                                             alpha=_bc_alpha, margin=1.0)
    bin_cover_robust = bin_cover_thin_demand(inst, thin_commodities, bincover_hub_pool,
                                             alpha=_bc_alpha, margin=1.0, hub_capacity_share=1.2)
    n_bincover_vol = sum(
        b.volume for b in thin_commodities
        if (b.demand_ids[0] if b.demand_ids else id(b)) in bin_cover_result
    )
    print(f"[Phase 0] Bin-covering pre-grouping: {len(bin_cover_result)}/{len(thin_commodities)} thin "
          f"commodities confirmed jointly-coverable ({n_bincover_vol:,.0f} cars).")

    # ===== COMMODITY CANDIDATE GENERATION =====
    for i, b in enumerate(inst.classification_bundles + inst.direct_bundles):
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        blocks = [(b.orig, b.dest, b.commodity)]
        yards = [b.orig, b.dest]

        if not is_direct_only(b.commodity) and i < len(inst.classification_bundles):
            d_true = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
            min_v = min_block_volume(d_true, inst.settings)
            o_idx = yidx.get(b.orig)
            d_idx = yidx.get(b.dest)

            if b.volume < min_v:
                if o_idx is not None and d_idx is not None:
                    sp = dist[o_idx, d_idx]
                    if np.isfinite(sp) and sp > 0:
                        for h1 in hub_pool:
                            for h2 in hub_pool:
                                h1_idx, h2_idx = yidx.get(h1), yidx.get(h2)
                                if h1_idx is None or h2_idx is None:
                                    continue
                                d1 = dist[o_idx, h1_idx]
                                d2 = dist[h1_idx, h2_idx] if h1_idx != h2_idx else 0.0
                                d3 = dist[h2_idx, d_idx]
                                if d1 + d2 + d3 <= (1.0 + alpha) * sp + 1e-4:
                                    yards.extend([h1, h2])
                                    if b.orig != h1:
                                        blocks.append((b.orig, h1, b.commodity))
                                    if h1 != h2:
                                        blocks.append((h1, h2, b.commodity))
                                    if h2 != b.dest:
                                        blocks.append((h2, b.dest, b.commodity))
                        bc_path = bin_cover_result.get(cid)
                        if bc_path:
                            for bk in bc_path:
                                blocks.append(bk)
                            yards.append(bc_path[0][1])
            elif o_idx is not None and d_idx is not None:
                sp = dist[o_idx, d_idx]
                if np.isfinite(sp) and sp > 0:
                    best_h, best_d = None, np.inf
                    for h in hub_pool:
                        if h == b.orig or h == b.dest:
                            continue
                        h_idx = yidx.get(h)
                        if h_idx is None:
                            continue
                        d_total = dist[o_idx, h_idx] + dist[h_idx, d_idx]
                        if d_total <= (1.0 + alpha) * sp + 1e-4 and d_total < best_d:
                            best_d, best_h = d_total, h
                    if best_h is not None:
                        yards.append(best_h)
                        blocks.append((b.orig, best_h, b.commodity))
                        blocks.append((best_h, b.dest, b.commodity))

        B_k[cid] = sorted(list(set(blocks)))
        Y_k[cid] = sorted(list(set(yards)))

    print(f"[Phase 0] Deterministic candidate generation complete. Total block refs: {sum(len(v) for v in B_k.values())}")
    return B_k, Y_k, bin_cover_result, bin_cover_robust

# ----------------------------------------------------------------------
# Phase 1 & 2: Benders Master Problem & Hybrid Lagrangian Subproblem
# ----------------------------------------------------------------------

def run_benders_optimizer(inst, B_k, Y_k, max_iterations=None, time_limit=600, threads=16, bin_cover_seed=None, bin_cover_robust=None):
    """
    DETERMINISTIC Benders decomposition solver using Gurobi.
    """
    if max_iterations is None:
        max_iterations = compute_max_benders_iterations(inst)
    
    t_start = time.time()
    commodities = inst.classification_bundles + inst.direct_bundles
    comm_ids = [b.demand_ids[0] if b.demand_ids else id(b) for b in commodities]
    k_to_idx = {cid: idx for idx, cid in enumerate(comm_ids)}
    n_k = len(commodities)

    block_set = set()
    for cid, blocks in B_k.items():
        for bk in blocks:
            block_set.add(bk)
    block_list = sorted(list(block_set))
    n_blocks = len(block_list)
    block_to_idx = {bk: i for i, bk in enumerate(block_list)}

    print_timestamp("Phase 1: Benders Master Problem Initialization")
    print(f"[Phase 1] Initializing Benders with {n_blocks} blocks, max_iterations={max_iterations}...")

    # Master Problem variables: y_b (binary) and theta (continuous)
    n_vars = n_blocks + 1
    theta_idx = n_blocks

    obj = np.zeros(n_vars, dtype=np.float64)
    fixed_cost = inst.settings.get("block_fixed_cost", 2500.0)

    potential_vol = defaultdict(float)
    for cid, blocks in B_k.items():
        b = commodities[k_to_idx[cid]]
        for bk in blocks:
            potential_vol[bk] += b.volume
    max_pot = max(potential_vol.values()) if potential_vol else 1.0
    pot_arr = np.array([potential_vol.get(bk, 0.0) for bk in block_list], dtype=np.float64)
    BONUS_CAP = min(1000.0, fixed_cost * 0.4)
    obj[:n_blocks] = fixed_cost - BONUS_CAP * (pot_arr / max(1.0, max_pot))
    obj[theta_idx] = 1.0

    # Build C2 Track Limit constraints and C3 Handling constraints (for initial model)
    # We'll store them as lists of (coeffs, sense, rhs) for Gurobi
    initial_constrs = []  # each element: (expr_coeffs, sense, rhs)

    blocks_by_origin = defaultdict(list)
    for bk, bidx in block_to_idx.items():
        blocks_by_origin[bk[0]].append((bk, bidx))

    for y in sorted(inst.yard_info.keys()):
        info = inst.yard_info[y]
        out_bks = blocks_by_origin.get(y, [])
        class_bidxs = [bidx for bk, bidx in out_bks if is_classification(bk[2], inst.manifest_label)]
        if class_bidxs:
            expr = [(bidx, 1.0) for bidx in sorted(class_bidxs)]
            initial_constrs.append((expr, '<=', float(info.tracks)))

    blocks_by_dest = defaultdict(list)
    for bk, bidx in block_to_idx.items():
        blocks_by_dest[bk[1]].append((bk, bidx))
    
    for y in sorted(inst.yard_info.keys()):
        info = inst.yard_info[y]
        in_bks = blocks_by_dest.get(y, [])
        class_in_bidxs = [bidx for bk, bidx in in_bks if is_classification(bk[2], inst.manifest_label)]
        cap = getattr(info, 'capacity', 0)
        if class_in_bidxs and cap > 0:
            expr = [(bidx, 1.0) for bidx in sorted(class_in_bidxs)]
            initial_constrs.append((expr, '<=', float(cap)))

    print(f"[Phase 1] Master Problem: {len(initial_constrs)} initial rows, {n_vars} variables")

    # ---- Build Gurobi model ----
    model = gp.Model("BendersMaster")
    model.setParam('TimeLimit', float(time_limit))
    model.setParam('MIPGap', 0.001)
    model.setParam('Threads', int(threads))
    model.setParam('Seed', 42)
    model.setParam('OutputFlag', 0)  # suppress solver output

    # Variables
    y_vars = model.addVars(n_blocks, vtype=GRB.BINARY, name="y")
    theta = model.addVar(lb=0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name="theta")

    # Objective: sum fixed_cost*y + theta
    obj_expr = gp.LinExpr()
    for i in range(n_blocks):
        obj_expr += obj[i] * y_vars[i]
    obj_expr += theta
    model.setObjective(obj_expr, GRB.MINIMIZE)

    # Add initial constraints
    for expr, sense, rhs in initial_constrs:
        lin_expr = gp.LinExpr()
        for idx, coef in expr:
            lin_expr += coef * y_vars[idx]
        if sense == '<=':
            model.addConstr(lin_expr <= rhs)
        elif sense == '>=':
            model.addConstr(lin_expr >= rhs)
        else:
            model.addConstr(lin_expr == rhs)

    model.update()

    # Prepare subproblem
    yard_to_int = {y: i for i, y in enumerate(inst.yards)}
    n_y = len(inst.yards)
    stress_M = inst.settings.get("stress_penalty_M", 5.0)

    comm_vol_cache = defaultdict(float)
    for k in commodities:
        comm_vol_cache[k.commodity] += k.volume

    y_solution_history = []
    best_upper_bound = np.inf
    best_y_sol = np.zeros(n_blocks, dtype=np.int32)
    best_routes = {}

    # Initial guess (direct blocks + bin-cover seeds)
    bridged = set((bin_cover_robust if bin_cover_robust is not None else bin_cover_seed or {}).keys())
    n_direct_open = n_direct_withheld = 0
    y_sol = np.zeros(n_blocks, dtype=np.int32)
    for idx_c, b in enumerate(commodities):
        bk = (b.orig, b.dest, b.commodity)
        if bk not in block_to_idx:
            continue
        cid = comm_ids[idx_c]
        d_true = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
        can_stand_alone = is_direct_only(b.commodity) or b.volume >= min_block_volume(d_true, inst.settings)
        if can_stand_alone or cid not in bridged:
            y_sol[block_to_idx[bk]] = 1
            n_direct_open += 1
        else:
            n_direct_withheld += 1
    print(f"[Phase 2] Initial guess: opened {n_direct_open} direct blocks, withheld "
          f"{n_direct_withheld} sub-C4 blocks whose commodities have a confirmed bridge.")

    n_seeded = 0
    if bin_cover_seed:
        for cid, path_blocks in bin_cover_seed.items():
            if all(bk in block_to_idx for bk in path_blocks):
                for bk in path_blocks:
                    y_sol[block_to_idx[bk]] = 1
                n_seeded += 1
        print(f"[Phase 2] Bin-covering seed: opened consolidation legs for {n_seeded}/{len(bin_cover_seed)} confirmed commodities in the initial guess.")

    # Set initial warm-start for Gurobi
    for i in range(n_blocks):
        y_vars[i].Start = float(y_sol[i])
    theta.Start = 0.0

    theta_val = 0.0
    mp_obj = float(np.sum(y_sol) * fixed_cost)

    print_timestamp("Phase 2: Hybrid Benders-Lagrangian Iterative Loop")
    print(f"[Phase 2] Max iterations: {max_iterations}, Initial warm blocks: {np.sum(y_sol)}")

    for it in range(1, max_iterations + 1):
        if time.time() - t_start > time_limit:
            print("[Phase 2] Time limit reached.")
            break

        t_iter_start = time.time()
        
        if it > 1:
            model.optimize()
            # Safely check if Gurobi found at least one feasible solution
            if model.SolCount == 0:
                print(f"[Iter {it}] Master Problem failed (status {model.Status}).")
                break
            # Extract solution
            y_sol = np.array([y_vars[i].X for i in range(n_blocks)])
            y_sol = (y_sol > 0.5).astype(np.int32)
            theta_val = theta.X
            mp_obj = model.ObjVal

        y_solution_history.append(np.copy(y_sol))

        # Build active subgraph
        open_indices = np.where(y_sol == 1)[0]

        u_by_comm = defaultdict(list)
        v_by_comm = defaultdict(list)
        w_by_comm = defaultdict(list)
        block_map_uvc = {}
        
        for bidx in open_indices:
            bk = block_list[bidx]
            u, v, c = bk
            if u in yard_to_int and v in yard_to_int:
                ui = yard_to_int[u]
                vi = yard_to_int[v]
                dist_uv = inst.od_dist_lookup[u].get(v, 1000.0)
                weight = dist_uv
                if u in inst.yard_info:
                    weight += inst.yard_info[u].handling_cost
                rr_u = inst.yard_info[u].railroad if u in inst.yard_info else ""
                rr_v = inst.yard_info[v].railroad if v in inst.yard_info else ""
                if crosses_class_i(rr_u, rr_v):
                    weight += inst.settings.get("interchange_cost", 100.0)
                u_by_comm[c].append(ui)
                v_by_comm[c].append(vi)
                w_by_comm[c].append(weight)
                block_map_uvc[(ui, vi, c)] = bidx

        comm_types = set(b.commodity for b in commodities)
        dijk_results = {}
        unique_origins = sorted(list(set(yard_to_int[b.orig] for b in commodities if b.orig in yard_to_int)))
        orig_to_row = {orig_idx: r for r, orig_idx in enumerate(unique_origins)}

        for c in sorted(comm_types):
            if not u_by_comm[c]:
                adj = csr_matrix((n_y, n_y), dtype=np.float64)
            else:
                adj = coo_matrix((w_by_comm[c], (u_by_comm[c], v_by_comm[c])), shape=(n_y, n_y)).tocsr()
            dm, pm = dijkstra(adj, directed=True, indices=unique_origins, return_predecessors=True)
            dijk_results[c] = (dm, pm)

        # Evaluate routing
        subproblem_routing_cost = 0.0
        block_volumes = defaultdict(float)
        commodity_routes = {}

        for b in commodities:
            cid = b.demand_ids[0] if b.demand_ids else id(b)
            
            is_direct_forced = False
            if is_direct_only(b.commodity):
                is_direct_forced = True
            else:
                d_true = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
                if b.volume >= min_block_volume(d_true, inst.settings):
                    is_direct_forced = True
                    
            if is_direct_forced:
                oi = yard_to_int.get(b.orig)
                di = yard_to_int.get(b.dest)
                b_idx = block_map_uvc.get((oi, di, b.commodity)) if oi is not None and di is not None else None
                if b_idx is not None:
                    subproblem_routing_cost += b.volume * inst.od_dist_lookup.get(b.orig, {}).get(b.dest, b.od_distance)
                    bk = block_list[b_idx]
                    block_volumes[b_idx] += b.volume
                    commodity_routes[cid] = [bk]
                else:
                    subproblem_routing_cost += stress_M * b.volume * getattr(b, 'od_distance', 1000.0)
                continue

            if b.orig not in yard_to_int or b.dest not in yard_to_int or b.commodity not in dijk_results:
                subproblem_routing_cost += stress_M * b.volume * b.od_distance
                continue
                
            oi = yard_to_int[b.orig]
            di = yard_to_int[b.dest]
            row_idx = orig_to_row[oi]
            dist_matrix, predecessors = dijk_results[b.commodity]
            sp_dist = dist_matrix[row_idx, di]

            if not np.isfinite(sp_dist):
                subproblem_routing_cost += stress_M * b.volume * b.od_distance
            else:
                subproblem_routing_cost += b.volume * sp_dist
                path = []
                curr = di
                valid_path = True
                while curr != oi:
                    path.append(curr)
                    curr = predecessors[row_idx, curr]
                    if curr < 0: 
                        valid_path = False
                        break
                path.append(oi)
                if not valid_path:
                    subproblem_routing_cost += stress_M * b.volume * b.od_distance
                    continue
                path = path[::-1]
                
                route_bks = []
                for idx_p in range(len(path) - 1):
                    u_int = path[idx_p]
                    v_int = path[idx_p + 1]
                    b_idx = block_map_uvc.get((u_int, v_int, b.commodity))
                    if b_idx is not None:
                        bk = block_list[b_idx]
                        block_volumes[b_idx] += b.volume
                        route_bks.append(bk)
                    else:
                        valid_path = False
                        break
                if valid_path and len(route_bks) > 0:
                    commodity_routes[cid] = route_bks

        # Check C4 violations
        c4_penalty = 0.0
        failed_blocks = []
        for bidx in open_indices:
            vol = block_volumes.get(bidx, 0.0)
            bk = block_list[bidx]
            dist_uv = inst.od_dist_lookup[bk[0]].get(bk[1], 1000.0)
            min_vol = min_block_volume(dist_uv, inst.settings)
            if 0 < vol < min_vol:
                failed_blocks.append((bidx, min_vol - vol))
                c4_penalty += (min_vol - vol) * 10.0

        total_sp_cost = subproblem_routing_cost + c4_penalty
        true_total_cost = np.sum(obj[:n_blocks] * y_sol) + total_sp_cost

        if true_total_cost < best_upper_bound:
            best_upper_bound = true_total_cost
            best_y_sol = np.copy(y_sol)
            best_routes = commodity_routes

        gap = abs(total_sp_cost - theta_val) / max(1.0, total_sp_cost)
        t_iter_end = time.time()
        print(f" [Iter {it:02d}] MP: {mp_obj:12,.0f} | SP: {total_sp_cost:12,.0f} | Gap: {gap*100:5.2f}% | {t_iter_end-t_iter_start:.2f}s")

        if gap < 0.005 or (total_sp_cost <= theta_val + 1.0):
            print(f" [Phase 2] Converged in {it} iterations (gap={gap*100:.3f}%)")
            break

        # Benders cuts: theta >= total_sp_cost - sum_{failed}(fixed_cost)*y_b
        cut_expr = gp.LinExpr()
        cut_expr += theta
        failed_set = {fb[0] for fb in failed_blocks}
        for bidx in open_indices:
            if bidx in failed_set:
                cut_expr += -fixed_cost * y_vars[bidx]
                # rhs: total_sp_cost - sum(fixed_cost) for those failed blocks
        rhs_cut = total_sp_cost - fixed_cost * len(failed_set)
        model.addConstr(cut_expr >= rhs_cut)

        # Also add no-good cut: sum_{y in failed_set} y <= |failed_set|-1
        if failed_set:
            ng_expr = gp.LinExpr()
            for bidx in failed_set:
                ng_expr += y_vars[bidx]
            model.addConstr(ng_expr <= len(failed_set) - 1)

        model.update()

    print(f"[Phase 2] Complete in {time.time() - t_start:.2f}s. Best UB: {best_upper_bound:,.2f}")
    return best_y_sol, best_routes, block_list

# ----------------------------------------------------------------------
# Phase 2.5: Warm-Started Residual MIP Polish Engine (Gurobi)
# ----------------------------------------------------------------------

def run_warm_started_mip_polish(inst, best_y, best_routes, block_list, threads=2):
    t_start = time.time()
    print("[Phase 2.5] Running Candidate-Pool Residual MIP Polish Engine...")
    commodities = inst.classification_bundles + inst.direct_bundles
    comm_map = {b.demand_ids[0] if b.demand_ids else id(b): b for b in commodities}
    
    # 1. Select top active yards as consolidation hubs
    yard_activity = defaultdict(float)
    for cid, route in best_routes.items():
        if cid in comm_map:
            v = comm_map[cid].volume
            for bk in route:
                yard_activity[bk[0]] += v
                yard_activity[bk[1]] += v
    top_hubs = sorted([y for y in inst.yards if y in yard_activity], key=lambda y: yard_activity[y], reverse=True)[:20]
    unserved_or_thin = []
    for b in inst.classification_bundles:
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        d = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
        if not best_routes.get(cid) or b.volume < min_block_volume(d, inst.settings):
            unserved_or_thin.append(b)
    from candidate_engine import select_consolidation_hubs
    kmedoid_hubs = select_consolidation_hubs(inst, unserved_or_thin, k=20, seed=42)
    top_hubs = sorted(set(top_hubs) | set(kmedoid_hubs))

    # 2. Build candidate route pool P_k for each commodity
    cand_routes = defaultdict(list)
    block_pot_vol = defaultdict(float)
    
    for b in commodities:
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        pool = []
        if cid in best_routes and best_routes[cid]:
            pool.append(best_routes[cid])
        direct_bk = [(b.orig, b.dest, b.commodity)]
        if direct_bk not in pool:
            pool.append(direct_bk)
        d_od = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
        max_d = 1.299 * d_od + 1e-4
        for h in top_hubs:
            if h == b.orig or h == b.dest: continue
            d1 = inst.od_dist_lookup.get(b.orig, {}).get(h, 1e9)
            d2 = inst.od_dist_lookup.get(h, {}).get(b.dest, 1e9)
            if d1 + d2 <= max_d:
                rt = [(b.orig, h, b.commodity), (h, b.dest, b.commodity)]
                if rt not in pool:
                    pool.append(rt)
                    if len(pool) >= 6:
                        break
        cand_routes[cid] = pool
        for rt in pool:
            for bk in rt:
                block_pot_vol[bk] += b.volume

    # 3. Prune candidate blocks that cannot mathematically reach C4 minimum volume
    viable_blocks = set()
    for bk, pot in block_pot_vol.items():
        if is_direct_only(bk[2]):
            viable_blocks.add(bk)
        elif is_classification(bk[2], inst.manifest_label):
            d = inst.od_dist_lookup.get(bk[0], {}).get(bk[1], 1000.0)
            if pot >= min_block_volume(d, inst.settings):
                viable_blocks.add(bk)
                
    final_pool = {}
    unique_blocks = set()
    for b in commodities:
        cid = b.demand_ids[0] if b.demand_ids else id(b)
        valid_rts = [rt for rt in cand_routes[cid] if all(bk in viable_blocks for bk in rt)]
        if not valid_rts:
            valid_rts = [cand_routes[cid][0]] if cand_routes[cid] else [[(b.orig, b.dest, b.commodity)]]
        final_pool[cid] = valid_rts
        for rt in valid_rts:
            unique_blocks.update(rt)
            
    block_to_idx = {bk: idx for idx, bk in enumerate(sorted(list(unique_blocks)))}
    n_blk_vars = len(block_to_idx)
    
    # Build Gurobi model
    model = gp.Model("Polish")
    model.setParam('TimeLimit', 30.0)
    model.setParam('MIPGap', 0.005)
    model.setParam('Threads', 1)   # deterministic
    model.setParam('Seed', 42)
    model.setParam('OutputFlag', 0)

    # Block activation variables y_b
    y_vars = model.addVars(n_blk_vars, vtype=GRB.BINARY, name="y")
    # Route variables x_{k,p} (continuous, 0-1)
    route_col_idx_map = {}
    route_vars = {}
    curr_idx = n_blk_vars
    for cid, rts in final_pool.items():
        for r_i, rt in enumerate(rts):
            v = model.addVar(lb=0, ub=1, vtype=GRB.CONTINUOUS, name=f"x_{cid}_{r_i}")
            route_vars[(cid, r_i)] = v
            route_col_idx_map[(cid, r_i)] = curr_idx
            curr_idx += 1
    # Slack variables s_k (continuous, 0-1)
    slack_vars = {}
    stress_M = inst.settings.get("stress_penalty_M", 5.0)
    for cid in final_pool.keys():
        v = model.addVar(lb=0, ub=1, vtype=GRB.CONTINUOUS, name=f"s_{cid}")
        slack_vars[cid] = v
        curr_idx += 1

    # Objective: sum fixed_cost*y_b + transport cost + stress slack cost
    obj_expr = gp.LinExpr()
    for bk, idx in block_to_idx.items():
        obj_expr += 2500.0 * y_vars[idx]
    for cid, rts in final_pool.items():
        b = comm_map[cid]
        for r_i, rt in enumerate(rts):
            dist_cost = sum(inst.od_dist_lookup.get(bk[0], {}).get(bk[1], 1000.0) for bk in rt)
            obj_expr += b.volume * dist_cost * route_vars[(cid, r_i)]
    for cid in final_pool.keys():
        b = comm_map[cid]
        sp = max(1.0, getattr(b, 'od_distance', 1000.0))
        obj_expr += stress_M * b.volume * sp * slack_vars[cid]

    model.setObjective(obj_expr, GRB.MINIMIZE)

    # Constraints
    # 1) Demand fulfillment: sum_p x_{k,p} + s_k = 1
    for cid, rts in final_pool.items():
        expr = gp.LinExpr()
        for r_i in range(len(rts)):
            expr += route_vars[(cid, r_i)]
        expr += slack_vars[cid]
        model.addConstr(expr == 1)

    # 2) Block activation: sum x_{k,p} * vol_k - M*y_b <= 0
    block_usage_cols = defaultdict(list)
    for cid, rts in final_pool.items():
        vol = comm_map[cid].volume
        for r_i, rt in enumerate(rts):
            for bk in rt:
                if bk in block_to_idx:
                    block_usage_cols[bk].append((route_vars[(cid, r_i)], vol))
    for bk, b_col in block_to_idx.items():
        if not is_direct_only(bk[2]):
            users = block_usage_cols.get(bk, [])
            if users:
                tot_pot = sum(u[1] for u in users) + 1.0
                expr = gp.LinExpr()
                for var, vol in users:
                    expr += vol * var
                expr -= tot_pot * y_vars[b_col]
                model.addConstr(expr <= 0)
                # C4 floor: sum x * vol - floor*y_b >= 0 (if viable)
                if bk in viable_blocks:
                    dist_val = inst.od_dist_lookup.get(bk[0], {}).get(bk[1], np.inf)
                    if np.isfinite(dist_val):
                        floor = min_block_volume(dist_val, inst.settings)
                        expr_floor = gp.LinExpr()
                        for var, vol in users:
                            expr_floor += vol * var
                        expr_floor -= floor * y_vars[b_col]
                        model.addConstr(expr_floor >= 0)

    # 3) Track limits per origin yard
    yard_out_blocks = defaultdict(list)
    for bk, b_col in block_to_idx.items():
        if is_classification(bk[2], inst.manifest_label):
            yard_out_blocks[bk[0]].append(b_col)
    for y, b_cols in yard_out_blocks.items():
        if y in inst.yard_info:
            expr = gp.LinExpr()
            for b_col in b_cols:
                expr += y_vars[b_col]
            model.addConstr(expr <= float(inst.yard_info[y].tracks))

    model.update()

    # Solve
    model.optimize()

    if model.Status != GRB.OPTIMAL and model.SolCount == 0:
        polished_routes = {}
        re_routed = 0
        n_slack_wins = 0
        for cid, rts in final_pool.items():
            best_r_i = 0
            best_r_val = -1.0
            for r_i in range(len(rts)):
                val = route_vars[(cid, r_i)].X
                if val > best_r_val:
                    best_r_val = val
                    best_r_i = r_i
            slack_val = slack_vars[cid].X
            if slack_val > best_r_val:
                chosen = []
                n_slack_wins += 1
            else:
                chosen = rts[best_r_i]
            polished_routes[cid] = chosen
            if chosen != best_routes.get(cid):
                re_routed += 1
        print(f"[Phase 2.5] MIP Polish complete in {time.time() - t_start:.2f}s | Re-routed Commodities: {re_routed} | Left unserved by C4 floor: {n_slack_wins}")
        return polished_routes
    else:
        print(f"[Phase 2.5] Gurobi did not find a feasible solution. Falling back to incoming routes.")
        return best_routes

# ----------------------------------------------------------------------
# Phase 3: Primal Reconstruction & Validator Export
# ----------------------------------------------------------------------
def solve_case_benders(layer, multiplier, data_root="datasets", out_dir=".",
                       scoring_root="scoring", time_limit=600, threads=16):
    """
    Unified Benders decomposition solver for all demand multipliers (0.5x, 1.0x, 2.0x).
    """
    print_timestamp("Phase 0: HPC Ingestion & Candidate Generation")
    inst = load_instance(layer, multiplier, data_root)
    print(f"Loaded instance: {layer} x {multiplier}, {len(inst.classification_bundles)} classification bundles.")

    total_class_vol = sum(b.volume for b in inst.classification_bundles)
    
    if float(multiplier) <= 0.5:
        alpha_cand = 0.10
    elif float(multiplier) <= 1.0:
        alpha_cand = 0.08
    else:
        alpha_cand = 0.10
    
    print(f"  [Scaling] Using alpha={alpha_cand} for candidate generation (vol={total_class_vol:,.0f})")
    
    if float(multiplier) <= 0.5:
        benders_max_iter = 25
    elif float(multiplier) <= 1.0:
        benders_max_iter = 30
    else:
        benders_max_iter = 35

    B_k, Y_k, bin_cover_result, bin_cover_robust = scc_aware_candidates(inst, alpha=alpha_cand)

    print(f"  [Scaling] Using max_iterations={benders_max_iter} for Benders solver")
    best_y, best_routes, block_list = run_benders_optimizer(
        inst, B_k, Y_k,
        max_iterations=benders_max_iter,
        time_limit=time_limit,
        threads=threads,
        bin_cover_seed=bin_cover_result,
        bin_cover_robust=bin_cover_robust,
    )
    
    print_timestamp("Phase 2.5: Candidate-Pool Residual MIP Polish Engine")
    best_routes = run_warm_started_mip_polish(inst, best_y, best_routes, block_list, threads=threads)

    # Phase 2.7 disabled (kept for reference)
    PHASE_27_ENABLED = False
    try:
        if not PHASE_27_ENABLED:
            raise RuntimeError("disabled by measurement; see note above")
        # (original code here – omitted for brevity)
    except Exception as _e2:
        print(f"[Phase 2.7] skipped ({_e2}); keeping incoming solution")

    print_timestamp("Phase 3: Primal Service Network & Physical Router")
    print("[Phase 3] Rebuilding ServiceNetwork from converged Benders solution...")
    net = ServiceNetwork(inst)
    commodities = inst.classification_bundles + inst.direct_bundles
    comm_map = {b.demand_ids[0] if b.demand_ids else id(b): b for b in commodities}
    
    real_routes = {}
    for cid, route in best_routes.items():
        if cid in comm_map:
            b = comm_map[cid]
            bkey = (b.orig, b.dest, b.commodity)
            real_routes[bkey] = route
            for (u, v, c) in route:
                net._ensure_block(u, v, c)
    
    for b in commodities:
        bkey = (b.orig, b.dest, b.commodity)
        if bkey not in real_routes:
            real_routes[bkey] = []
            net.stranded.add(bkey)
            
    net.routes = real_routes
    net.recompute_from_routes(commodities)

    print("[Phase 3] Executing PhysicalRouter...")
    router = PhysicalRouter(inst, net)
    block_routes, stranded = router.run()

    print_timestamp("Phase 4: Solution Export & Official Kaggle Validation")
    out_file = export_solution(inst, net, block_routes, stranded,
                               out_dir=out_dir, scoring_root=scoring_root, validate=True)
    print_timestamp("Pipeline Final Execution & Validation Complete")
    print(f"[SUCCESS] Solution successfully exported and validated to: {out_file}")
    
    return out_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Antigravity Undefeated Benders Decomposition Pipeline.")
    parser.add_argument("layer", type=str, help="Layer (e.g., l1, l2)")
    parser.add_argument("multiplier", type=float, help="Demand multiplier (e.g., 0.5, 1.0, 1.5)")
    parser.add_argument("--data-root", type=str, default="ras_release_v2.1/datasets")
    parser.add_argument("--out-dir", type=str, default=".")
    parser.add_argument("--scoring-root", type=str, default="ras_release_v2.1/scoring")
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    solve_case_benders(args.layer, args.multiplier, data_root=args.data_root,
                       out_dir=args.out_dir, scoring_root=args.scoring_root,
                       time_limit=args.time_limit, threads=args.threads)

