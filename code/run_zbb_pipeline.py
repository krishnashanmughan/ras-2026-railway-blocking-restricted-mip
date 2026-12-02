#!/usr/bin/env python3
"""
Restricted MIP for Zero-Based Blocking (ZBB) MIP Pipeline (v4.0 - Ultra-Compact Sub-0.22 Engine).
Now uses Gurobi as the sole MIP solver.
"""

import time, sys, json, math, argparse
import numpy as np
from collections import defaultdict, deque
from scipy.sparse import csr_matrix, coo_matrix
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

# ---- Import Benders Discovery Engine (will also be adapted to Gurobi) ----
from run_benders_pipeline import scc_aware_candidates, run_benders_optimizer, solve_case_benders

# ----------------------------------------------------------------------
# 1. ZBB Candidate Generation (unchanged)
# ----------------------------------------------------------------------

def build_zbb_candidates(inst, alpha=0.22, num_hubs=42, max_k=5):
    yidx = inst.yard_to_idx
    yard_ids = inst.yards
    n_y = inst.n_yards
    dist = inst.od_dist_matrix

    yard_scores = []
    yard_scores_dict = {}
    for y, info in inst.yard_info.items():
        score = info.tracks * (info.capacity ** 0.8) if info.capacity > 0 else 0
        yard_scores_dict[y] = score
        if score > 0:
            yard_scores.append((score, y))

    yard_scores.sort(reverse=True)
    hub_set = set([y for score, y in yard_scores[:num_hubs]])
    mega_hubs_count = min(num_hubs, 80)
    mega_hubs = [y for score, y in yard_scores[:mega_hubs_count]]

    thin_for_hubs = []
    for b in inst.classification_bundles:
        d = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
        if b.volume < min_block_volume(d, inst.settings):
            thin_for_hubs.append(b)
    from candidate_engine import select_consolidation_hubs
    kmedoid_count = min(round(num_hubs * 0.4), 50)
    kmedoid_hubs = select_consolidation_hubs(inst, thin_for_hubs, k=kmedoid_count, seed=42)
    hub_set = hub_set | set(kmedoid_hubs)

    print(f"  [ZBB v4.0 Network] Locked {len(hub_set)} core hub anchors ({len(mega_hubs)} Mega-Hubs, +{len(kmedoid_hubs)} k-medoid). Expanding with K={max_k} adaptive corridors...")

    B_k = {}
    Y_k = {}
    all_commodities = inst.classification_bundles + inst.direct_bundles
    comm_ids = [b.demand_ids[0] if b.demand_ids else idx for idx, b in enumerate(all_commodities)]

    for idx_b, b in enumerate(all_commodities):
        cid = comm_ids[idx_b]
        o_idx = yidx[b.orig]
        d_idx = yidx[b.dest]
        sp = dist[o_idx, d_idx]
        if not np.isfinite(sp) or sp <= 0:
            continue
            
        ctype = b.commodity
        is_direct = any(k in str(ctype).lower() for k in ("intermodal", "automobile", "multilevel", "auto"))
        
        blocks = []
        corridor_yards = set()
        blocks.append((b.orig, b.dest, ctype))
        corridor_yards.update([b.orig, b.dest])
        
        if not is_direct:
            floor = min_block_volume(sp, inst.settings)
            is_thick = (b.volume >= floor)
            if is_thick:
                max_allowed_dist = max((1.0 + 0.15) * sp, sp + 50.0)
            else:
                max_allowed_dist = max((1.0 + 0.60) * sp, sp + 300.0)
                
            orig_rr = getattr(inst.yard_info.get(b.orig), "railroad", "")
            dest_rr = getattr(inst.yard_info.get(b.dest), "railroad", "")
            hub_candidates = []
            for h in hub_set:
                h_idx = yidx[h]
                total_d = dist[o_idx, h_idx] + dist[h_idx, d_idx]
                if total_d <= max_allowed_dist:
                    stretch_penalty = total_d / max(sp, 1.0)
                    cap_score = yard_scores_dict.get(h, 1.0)
                    hub_rr = getattr(inst.yard_info.get(h), "railroad", "")
                    hc = getattr(inst.yard_info.get(h), "handling_cost", 20.0)
                    hc_factor = max(1.0, hc / 15.0)
                    n_crossings = int(crosses_class_i(orig_rr, hub_rr)) + int(crosses_class_i(hub_rr, dest_rr))
                    interchange_penalty = 1.0 + 0.20 * n_crossings
                    pref_score = cap_score / ((stretch_penalty ** 1.5) * interchange_penalty * hc_factor)
                    hub_candidates.append((pref_score, h))

            hub_candidates.sort(reverse=True, key=lambda x: x[0])
            valid_hubs = set()
            for _, h in hub_candidates[:max(20, max_k)]:
                valid_hubs.add(h)
                corridor_yards.add(h)
                if h != b.orig:
                    blocks.append((b.orig, h, ctype))
                if h != b.dest:
                    blocks.append((h, b.dest, ctype))

            candidate_yards = []
            for y_idx_int, y_name in enumerate(yard_ids):
                if y_name == b.orig or y_name == b.dest or y_name in valid_hubs: continue
                d_oy = dist[o_idx, y_idx_int]
                d_yd = dist[y_idx_int, d_idx]
                if d_oy + d_yd <= max_allowed_dist:
                    stretch_penalty = (d_oy + d_yd) / max(sp, 1.0)
                    cap_score = yard_scores_dict.get(y_name, 1.0)
                    pref_score = cap_score / (stretch_penalty ** 1.5)
                    candidate_yards.append((pref_score, y_name))

            candidate_yards.sort(reverse=True, key=lambda x: x[0])
            for _, k_yard in candidate_yards[:max_k]:
                valid_hubs.add(k_yard)
                corridor_yards.add(k_yard)
                blocks.append((b.orig, k_yard, ctype))
                blocks.append((k_yard, b.dest, ctype))
            
            if not is_thick:
                for h in mega_hubs[:8]:
                    if h != b.orig and h != b.dest and h not in valid_hubs:
                        h_idx = yidx[h]
                        tot_d = dist[o_idx, h_idx] + dist[h_idx, d_idx]
                        if tot_d <= max_allowed_dist:
                            valid_hubs.add(h)
                            corridor_yards.add(h)
                            blocks.append((b.orig, h, ctype))
                            blocks.append((h, b.dest, ctype))
            
            for h1 in mega_hubs:
                if h1 not in valid_hubs or h1 == b.orig or h1 == b.dest: continue
                h1_idx = yidx[h1]
                for h2 in mega_hubs:
                    if h1 == h2 or h2 not in valid_hubs or h2 == b.orig or h2 == b.dest: continue
                    h2_idx = yidx[h2]
                    if dist[o_idx, h1_idx] < dist[o_idx, h2_idx]:
                        if (dist[o_idx, h1_idx] + dist[h1_idx, h2_idx] + dist[h2_idx, d_idx]) <= max_allowed_dist:
                            blocks.append((b.orig, h1, ctype))
                            blocks.append((h1, h2, ctype))
                            blocks.append((h2, b.dest, ctype))
                            corridor_yards.add(h1)
                            corridor_yards.add(h2)
                        
        B_k[cid] = list(set(blocks))
        Y_k[cid] = list(corridor_yards)

    return B_k, Y_k

def get_dist(inst, u, v):
    yidx = getattr(inst, 'yard_to_idx', {})
    if u in yidx and v in yidx:
        d = inst.od_dist_matrix[yidx[u], yidx[v]]
        if np.isfinite(d) and d > 0:
            return float(d)
    d = inst.od_dist_lookup.get(u, {}).get(v, np.inf)
    return float(d) if np.isfinite(d) and d > 0 else 1000.0

def prefilter_infeasible_blocks(inst, B_k, commodities):
    comm_ids = [b.demand_ids[0] if b.demand_ids else i for i, b in enumerate(commodities)]
    k_to_idx = {cid: idx for idx, cid in enumerate(comm_ids)}

    potential_vol = defaultdict(float)
    for cid, blocks in B_k.items():
        b = commodities[k_to_idx[cid]]
        for bk in blocks:
            potential_vol[bk] += b.volume

    infeasible_blocks = set()
    for bk, max_vol in potential_vol.items():
        u, v, c = bk
        dist_val = get_dist(inst, u, v)
        if not np.isfinite(dist_val) or dist_val <= 0:
            infeasible_blocks.add(bk)
            continue
        floor = min_block_volume(dist_val, inst.settings)
        if max_vol < floor:
            infeasible_blocks.add(bk)

    if infeasible_blocks:
        for cid in list(B_k.keys()):
            B_k[cid] = [bk for bk in B_k[cid] if bk not in infeasible_blocks]
        print(f"  [C4 PreFilter] Dropped {len(infeasible_blocks)} blocks that can never clear C4 floor.")
    else:
        print(f"  [C4 PreFilter] All candidate blocks are potentially C4-feasible.")

    return B_k

# ----------------------------------------------------------------------
# 2. Build MIP Model with Gurobi
# ----------------------------------------------------------------------

def build_gurobi_model_zbb(inst, B_k, Y_k, time_limit=150, mip_gap=0.001, threads=16):
    print("  [MIP Matrix] Building Gurobi model...")
    commodities = inst.classification_bundles + inst.direct_bundles
    comm_ids = [b.demand_ids[0] if b.demand_ids else i for i, b in enumerate(commodities)]
    k_to_idx = {cid: idx for idx, cid in enumerate(comm_ids)}
    n_k = len(commodities)

    block_keys = set()
    for k, blocks in B_k.items():
        for (u, v, c) in blocks:
            block_keys.add((u, v, c))
    block_keys = list(block_keys)
    n_blocks = len(block_keys)

    x_pairs = []
    for cid, blocks in B_k.items():
        for bk in blocks:
            x_pairs.append((cid, bk))
    n_x = len(x_pairs)
    n_y = n_blocks
    n_s = n_k
    n_vars = n_x + n_y + n_s

    x_idx = {pair: i for i, pair in enumerate(x_pairs)}
    y_idx = {bk: n_x + i for i, bk in enumerate(block_keys)}
    s_idx = {cid: n_x + n_y + i for i, cid in enumerate(comm_ids)}

    obj = np.zeros(n_vars)
    for bk, bidx in y_idx.items():
        obj[bidx] = inst.settings.get("block_fixed_cost", 2500.0)
    
    M = inst.settings.get("stress_penalty_M", 5.0)
    for cid, sidx in s_idx.items():
        b = commodities[k_to_idx[cid]]
        sp = get_dist(inst, b.orig, b.dest)
        if sp <= 0.0:
            sp = getattr(b, 'od_distance', 1000.0)
        obj[sidx] = M * b.volume * sp
        
    for (cid, bk), xidx_val in x_idx.items():
        u, v, c = bk
        b = commodities[k_to_idx[cid]]
        vol = b.volume
        dist_val = get_dist(inst, u, v)
        cost = dist_val * vol * inst.settings.get("transport_cost_coefficient", 1.0)
        if u != b.orig and u in inst.yard_info:
            cost += inst.yard_info[u].handling_cost * vol
        rr_u = inst.yard_info[u].railroad if u in inst.yard_info else ""
        rr_v = inst.yard_info[v].railroad if v in inst.yard_info else ""
        if crosses_class_i(rr_u, rr_v):
            cost += inst.settings.get("interchange_cost", 100.0) * vol
        obj[xidx_val] = cost

    # Build rows
    rows = []
    row_lb = []
    row_ub = []

    def add_row(expr, lb, ub):
        r = len(row_lb)
        for col, coeff in expr:
            rows.append((r, col, coeff))
        row_lb.append(lb)
        row_ub.append(ub)

    # C1: Flow conservation for each commodity
    for cid in comm_ids:
        k = commodities[k_to_idx[cid]]
        o = k.orig; d = k.dest
        
        blocks_by_u = defaultdict(list)
        blocks_by_v = defaultdict(list)
        for bk in B_k.get(cid, []):
            blocks_by_u[bk[0]].append(bk)
            blocks_by_v[bk[1]].append(bk)
            
        out_blocks = blocks_by_u.get(o, [])
        expr_out = [(x_idx[(cid, bk)], 1.0) for bk in out_blocks]
        expr_s = [(s_idx[cid], 1.0)] if k.od_distance > 0 else []
        add_row(expr_out + expr_s, 1.0, 1.0)
        
        in_blocks = blocks_by_v.get(d, [])
        expr_in = [(x_idx[(cid, bk)], 1.0) for bk in in_blocks]
        expr_s = [(s_idx[cid], 1.0)] if k.od_distance > 0 else []
        add_row(expr_in + expr_s, 1.0, 1.0)
        
        for y in Y_k.get(cid, []):
            if y == o or y == d: continue
            out = blocks_by_u.get(y, [])
            inn = blocks_by_v.get(y, [])
            expr = [(x_idx[(cid, bk)], 1.0) for bk in out] + [(x_idx[(cid, bk)], -1.0) for bk in inn]
            if expr:
                add_row(expr, 0.0, 0.0)

    # C1.5: Visit limits
    for cid in comm_ids:
        blocks_by_u = defaultdict(list)
        blocks_by_v = defaultdict(list)
        for bk in B_k.get(cid, []):
            blocks_by_u[bk[0]].append(bk)
            blocks_by_v[bk[1]].append(bk)
            
        for y in Y_k.get(cid, []):
            out_blocks = blocks_by_u.get(y, [])
            in_blocks = blocks_by_v.get(y, [])
            if out_blocks:
                expr = [(x_idx[(cid, bk)], 1.0) for bk in out_blocks]
                add_row(expr, -np.inf, 1.0)
            if in_blocks:
                expr = [(x_idx[(cid, bk)], 1.0) for bk in in_blocks]
                add_row(expr, -np.inf, 1.0)

    # C1.8: x <= y
    for (cid, bk), xi in x_idx.items():
        yi = y_idx[bk]
        add_row([(xi, 1.0), (yi, -1.0)], -np.inf, 0.0)

    # C2: Track Capacity
    blocks_by_origin = defaultdict(list)
    for bk in y_idx.keys():
        blocks_by_origin[bk[0]].append(bk)

    for y, info in inst.yard_info.items():
        class_blocks = [bk for bk in blocks_by_origin[y] if is_classification(bk[2], inst.manifest_label)]
        if class_blocks:
            expr = [(y_idx[bk], 1.0) for bk in class_blocks]
            cap = info.tracks
            add_row(expr, -np.inf, cap)

    # C3: Handling capacity
    handling_exprs = defaultdict(list)
    for (cid, bk), xi in x_idx.items():
        u, v, c = bk
        k = commodities[k_to_idx[cid]]
        if u != k.orig:
            handling_exprs[u].append((xi, k.volume))
            
    for i, info in inst.yard_info.items():
        if i in handling_exprs:
            add_row(handling_exprs[i], -np.inf, info.capacity)

    # C4: Block Volume
    x_by_block = defaultdict(list)
    for (cid, bk), xi in x_idx.items():
        x_by_block[bk].append((cid, xi))
        
    volume_by_ctype = defaultdict(float)
    for k in commodities:
        volume_by_ctype[k.commodity] += k.volume
        
    for bk, yi in y_idx.items():
        u, v, c = bk
        dist_val = get_dist(inst, u, v)
        if not np.isfinite(dist_val) or dist_val <= 0: continue
        floor = min_block_volume(dist_val, inst.settings)
        
        U_b = volume_by_ctype[c]
        if U_b <= 0: U_b = 1e9
                  
        expr_upper = []
        expr_lower = []
        for cid, xi in x_by_block.get(bk, []):
            vol = commodities[k_to_idx[cid]].volume
            expr_upper.append((xi, vol))
            expr_lower.append((xi, vol))
            
        expr_upper.append((yi, -U_b))
        expr_lower.append((yi, -floor))
        
        if len(expr_upper) > 1:
            add_row(expr_upper, -np.inf, 0.0)
            add_row(expr_lower, 0.0, np.inf)

    # Create Gurobi model
    model = gp.Model("ZBB")
    model.setParam('TimeLimit', time_limit)
    model.setParam('MIPGap', mip_gap)
    model.setParam('Threads', threads)
    model.setParam('Seed', 42)
    model.setParam('MIPFocus', 1)
    model.setParam('Heuristics', 0.3)
    model.setParam('ImproveStartGap', 0.05)
    # Add variables
    vars_dict = {}
    for i in range(n_vars):
        vars_dict[i] = model.addVar(lb=0, ub=1, vtype=GRB.BINARY, name=f"v_{i}")
    model.update()

    # Set objective
    obj_expr = gp.LinExpr(obj.tolist(), vars_dict.values())
    model.setObjective(obj_expr, GRB.MINIMIZE)

    # Add constraints
    # Group rows by index
    row_coeffs = {r: [] for r in range(len(row_lb))}
    for r, col, val in rows:
        row_coeffs[r].append((col, val))

    for r in range(len(row_lb)):
        lb = row_lb[r]
        ub = row_ub[r]
        coeffs = row_coeffs[r]
        if not coeffs:
            continue
        expr = gp.LinExpr([c for _, c in coeffs], [vars_dict[col] for col, _ in coeffs])
        if lb == ub:
            model.addConstr(expr == lb)
        elif lb == -np.inf:
            model.addConstr(expr <= ub)
        elif ub == np.inf:
            model.addConstr(expr >= lb)
        else:
            model.addConstr(expr <= ub)
            model.addConstr(expr >= lb)

    model.update()
    return model, {'x': x_idx, 'y': y_idx, 's': s_idx, 'n_x': n_x, 'n_y': n_y, 'n_s': n_s}

# ----------------------------------------------------------------------
# 3. Main ZBB Orchestrator
# ----------------------------------------------------------------------

def solve_case_zbb(layer, multiplier, data_root="datasets", out_dir=".",
                    scoring_root="scoring", time_limit=150, mip_gap=0.001, threads=16):
    
    t_start_total = time.time()
    inst = load_instance(layer, multiplier, data_root)
    print(f"\n[ZBB v4.0 Heavy Solver] Loaded instance: {layer} x {multiplier}, {len(inst.classification_bundles)} classification bundles.")

    all_commodities = inst.classification_bundles + inst.direct_bundles

        # --- Multiplier-specific hub settings ---
    if layer == "l1":
        alpha, num_hubs, max_k = 0.26, 90, 10
    elif layer == "l2":
        alpha, num_hubs, max_k = 0.28, 100, 10
    else:  # l3
        if multiplier == 0.5:
            alpha, num_hubs, max_k = 0.31, 90, 20
        elif multiplier == 1.0:
            alpha, num_hubs, max_k = 0.31, 130, 20
        else:  # 2.0
            alpha, num_hubs, max_k = 0.31, 130, 35

    B_k, Y_k = build_zbb_candidates(inst, alpha=alpha, num_hubs=num_hubs, max_k=max_k)

    # Benders pre-solve for warm start (uses Gurobi after we adapt run_benders_pipeline)
    benders_routes = {}
    try:
        from run_benders_pipeline import (
            scc_aware_candidates as _scc, run_benders_optimizer as _bend,
            run_warm_started_mip_polish as _polish,
        )
        from Mark_13.exporter import _enforce_feasibility as _repair
        _t_seed = time.time()
        _Bk, _Yk, _bc, _bcr = _scc(inst, alpha=0.15)
        _by, _routes, _blocks = _bend(inst, _Bk, _Yk, max_iterations=25, time_limit=60,
                                      threads=threads, bin_cover_seed=_bc, bin_cover_robust=_bcr)
        _routes = _polish(inst, _by, _routes, _blocks, threads=2)
        _bmap = {(b.orig, b.dest, b.commodity): b for b in inst.classification_bundles}
        _cls, _dir = {}, {}
        _cid_of = {}
        for _i, _b in enumerate(all_commodities):
            _cid_of[(_b.orig, _b.dest, _b.commodity)] = (_b.demand_ids[0] if _b.demand_ids else _i)
        for _cid, _rt in _routes.items():
            _b = next((x for x in all_commodities
                       if (x.demand_ids[0] if x.demand_ids else None) == _cid), None)
            if _b is None or not _rt:
                continue
            (_dir if is_direct_only(_b.commodity) else _cls)[(_b.orig, _b.dest, _b.commodity)] = _rt
        _cls = _repair(_cls, _bmap, inst)
        for _key, _rt in list(_cls.items()) + list(_dir.items()):
            _c = _cid_of.get(_key)
            if _c is not None:
                benders_routes[_c] = _rt
        _added = 0
        for _cid, _rt in benders_routes.items():
            _cur = B_k.setdefault(_cid, [])
            _yd = set(Y_k.get(_cid, []))
            for _bk in _rt:
                if _bk not in _cur:
                    _cur.append(_bk); _added += 1
                _yd.update((_bk[0], _bk[1]))
            Y_k[_cid] = list(_yd)
        print(f"  [Benders Seed] {len(benders_routes)} routed commodities, +{_added} blocks into pool "
              f"({time.time()-_t_seed:.1f}s)")
              
        yard_scores = []
        for y, info in inst.yard_info.items():
            score = info.tracks * (info.capacity ** 0.8) if info.capacity > 0 else 0
            if score > 0: yard_scores.append((score, y))
        yard_scores.sort(reverse=True)
        
        thin_for_hubs = []
        for b in inst.classification_bundles:
            d = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
            if b.volume < min_block_volume(d, inst.settings):
                thin_for_hubs.append(b)
        from candidate_engine import select_consolidation_hubs
        kmedoid_count = min(round(num_hubs * 0.4), 50)
        kmedoid_hubs = select_consolidation_hubs(inst, thin_for_hubs, k=kmedoid_count, seed=42)
        active_benders_hubs = set([y for score, y in yard_scores[:6]]) | set(kmedoid_hubs[:6])
        
        thick_blocks = []
        for b in all_commodities:
            if is_direct_only(b.commodity): continue
            thick_blocks.append((b.volume, b.orig, b.dest))
        thick_blocks.sort(reverse=True, key=lambda x: x[0])
        backbone_nodes = set()
        for vol, o, d in thick_blocks[:50]:
            backbone_nodes.add(o)
            backbone_nodes.add(d)
        backbone_list = list(backbone_nodes)
        
        _injected = 0
        dist = inst.od_dist_matrix
        yidx = inst.yard_to_idx
        for _i, _b in enumerate(all_commodities):
            _cid = _b.demand_ids[0] if _b.demand_ids else _i
            if is_direct_only(_b.commodity): continue
            o_idx, d_idx = yidx.get(_b.orig), yidx.get(_b.dest)
            if o_idx is None or d_idx is None: continue
            sp = dist[o_idx, d_idx]
            if not np.isfinite(sp) or sp <= 0: continue
            
            _cur = B_k.setdefault(_cid, [])
            _yd = set(Y_k.get(_cid, []))
            
            local_hubs = set(active_benders_hubs)
            bb_scores = []
            for h in backbone_list:
                if h == _b.orig or h == _b.dest: continue
                h_idx = yidx.get(h)
                if h_idx is None: continue
                d_total = dist[o_idx, h_idx] + dist[h_idx, d_idx]
                bb_scores.append((d_total, h))
            bb_scores.sort()
            for d_val, h in bb_scores[:2]:
                local_hubs.add(h)
            
            for h in local_hubs:
                if h == _b.orig or h == _b.dest: continue
                h_idx = yidx.get(h)
                if h_idx is None: continue
                d_total = dist[o_idx, h_idx] + dist[h_idx, d_idx]
                if d_total <= 2.25 * sp:
                    _bk1, _bk2 = (_b.orig, h, _b.commodity), (h, _b.dest, _b.commodity)
                    if _bk1 not in _cur or _bk2 not in _cur:
                        if _bk1 not in _cur: _cur.append(_bk1)
                        if _bk2 not in _cur: _cur.append(_bk2)
                        _yd.update([_b.orig, h, _b.dest])
                        _injected += 2
            Y_k[_cid] = list(_yd)
        print(f"  [Intelligent Injection] Added {_injected} Benders-aware deep detour blocks.")

    except Exception as e:
        print(f"  [Benders Seed] skipped ({e}); falling back to direct-only warm start")
        benders_routes = {}

    B_k = prefilter_infeasible_blocks(inst, B_k, all_commodities)

    # --- Build Gurobi model ---
    model, var_info = build_gurobi_model_zbb(inst, B_k, Y_k, time_limit=time_limit, mip_gap=mip_gap, threads=threads)

    # Prepare warm-start array
    warm_arr = np.zeros(var_info['n_x'] + var_info['n_y'] + var_info['n_s'])
    comm_ids = [b.demand_ids[0] if b.demand_ids else idx for idx, b in enumerate(all_commodities)]

    n_from_benders = 0
    for idx_b, b in enumerate(all_commodities):
        cid = comm_ids[idx_b]
        rt = benders_routes.get(cid)
        if rt and all((cid, bk) in var_info['x'] and bk in var_info['y'] for bk in rt):
            for bk in rt:
                warm_arr[var_info['x'][(cid, bk)]] = 1.0
                warm_arr[var_info['y'][bk]] = 1.0
            warm_arr[var_info['s'][cid]] = 0.0
            n_from_benders += 1
            continue
        is_direct = any(k in str(b.commodity).lower() for k in ("intermodal", "automobile", "multilevel", "auto"))
        dir_bk = (b.orig, b.dest, b.commodity)
        if is_direct and (cid, dir_bk) in var_info['x'] and dir_bk in var_info['y']:
            warm_arr[var_info['x'][(cid, dir_bk)]] = 1.0
            warm_arr[var_info['y'][dir_bk]] = 1.0
            warm_arr[var_info['s'][cid]] = 0.0
        else:
            warm_arr[var_info['s'][cid]] = 1.0
    print(f"  [Warm-Start] {n_from_benders} commodities seeded from Benders, remainder direct-only/unserved.")

    # Set warm-start values in Gurobi
    vars_list = model.getVars()
    for i, var in enumerate(vars_list):
        var.Start = warm_arr[i]

    # Solve
    print(f"\n[Phase 3] Launching Gurobi MIP Optimizer (Time budget: {time_limit}s)...")
    t0 = time.time()
    model.optimize()
    t1 = time.time()
    print(f"[Phase 3 Complete] Gurobi finished optimization in {t1-t0:.2f}s | Status: {model.Status}")

    # Extract solution
    from Mark_13.primal_builder import ServiceNetwork
    net = ServiceNetwork(inst)
    k_to_idx = {cid: idx for idx, cid in enumerate(comm_ids)}
    b_by_cid = {cid: all_commodities[idx] for cid, idx in k_to_idx.items()}

    if model.Status == GRB.OPTIMAL or model.SolCount > 0:
        sol_vals = model.getAttr('X', model.getVars())
        x_val = np.array([sol_vals[i] for i in range(var_info['n_x'])])
        y_val = np.array([sol_vals[var_info['n_x'] + i] for i in range(var_info['n_y'])])
        for bk, yi in var_info['y'].items():
            if y_val[yi - var_info['n_x']] > 0.5:
                net._ensure_block(bk[0], bk[1], bk[2])
        for (cid, bk), xi in var_info['x'].items():
            if x_val[xi] > 0.5:
                b = b_by_cid[cid]
                route_key = (b.orig, b.dest, b.commodity)
                if route_key not in net.routes:
                    net.routes[route_key] = []
                net.routes[route_key].append(bk)
    else:
        print("  [Warning] Gurobi did not return a feasible solution; defaulting to direct block recovery.")

    # Reconstruct routes (same as original)
    for route_key, edges in net.routes.items():
        if not edges: continue
        o, d, _ = route_key
        adj = {u: edge for edge in edges for u, v, c in [edge]}
        sorted_edges = []
        cur = o
        while cur in adj:
            edge = adj[cur]
            sorted_edges.append(edge)
            cur = edge[1]
            if len(sorted_edges) > len(edges): break
        if len(sorted_edges) == len(edges) and sorted_edges and sorted_edges[-1][1] == d:
            net.routes[route_key] = sorted_edges
        else:
            net.routes[route_key] = []

    for b in all_commodities:
        k = (b.orig, b.dest, b.commodity)
        if k not in net.routes:
            net.routes[k] = []

    # Pre-Export Feasibility Rescue Loop (unchanged)
    open_blocks = set()
    used_tracks = defaultdict(int)
    for edges in net.routes.values():
        for edge in edges:
            if edge not in open_blocks:
                open_blocks.add(edge)
                used_tracks[edge[0]] += 1
                
    used_handling = defaultdict(float)
    for b in all_commodities:
        k = (b.orig, b.dest, b.commodity)
        edges = net.routes.get(k)
        if edges and len(edges) > 1:
            for edge in edges[:-1]:
                used_handling[edge[1]] += b.volume
                
    stranded_thin = []
    for b in all_commodities:
        k = (b.orig, b.dest, b.commodity)
        if not net.routes.get(k) and not is_direct_only(b.commodity):
            sp_dist = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1e9)
            if np.isfinite(sp_dist) and sp_dist > 0:
                if b.volume < min_block_volume(sp_dist, inst.settings):
                    stranded_thin.append(b)
                    
    yard_scores = []
    for y, info in inst.yard_info.items():
        if info.capacity <= 0: continue
        if info.tracks - used_tracks.get(y, 0) <= 0: continue
        yard_scores.append((info.capacity, y))
    yard_scores.sort(reverse=True)
    hub_pool = [y for c, y in yard_scores]
    
    dist = inst.od_dist_matrix
    yidx = inst.yard_to_idx
    compat = {}
    for b in stranded_thin:
        o_idx, d_idx = yidx.get(b.orig), yidx.get(b.dest)
        if o_idx is None or d_idx is None: continue
        sp = dist[o_idx, d_idx]
        hubs = []
        for h in hub_pool:
            if h == b.orig or h == b.dest: continue
            h_idx = yidx.get(h)
            if dist[o_idx, h_idx] + dist[h_idx, d_idx] <= 2.2 * sp + 1e-4:
                hubs.append(h)
        if hubs: compat[id(b)] = hubs
        
    by_hub = defaultdict(list)
    for bid, hubs in compat.items():
        for h in hubs: by_hub[h].append(bid)
        
    b_by_id = {id(b): b for b in stranded_thin}
    
    def floor_of(u, v):
        d = inst.od_dist_lookup.get(u, {}).get(v, np.inf)
        return np.inf if not np.isfinite(d) else min_block_volume(d, inst.settings)
        
    def survivors(h, bids):
        cur = list(bids)
        while cur:
            oleg, dleg = defaultdict(float), defaultdict(float)
            for bid in cur:
                b = b_by_id[bid]
                oleg[b.orig] += b.volume
                dleg[b.dest] += b.volume
            nxt = []
            for bid in cur:
                b = b_by_id[bid]
                bk1 = (b.orig, h, b.commodity)
                bk2 = (h, b.dest, b.commodity)
                leg1_safe = (bk1 in open_blocks) or (oleg[b.orig] >= floor_of(b.orig, h))
                leg2_safe = (bk2 in open_blocks) or (dleg[b.dest] >= floor_of(h, b.dest))
                if leg1_safe and leg2_safe:
                    nxt.append(bid)
            if len(nxt) == len(cur): return cur
            cur = nxt
        return cur

    rescued_count = 0
    unassigned = set(compat.keys())
    for _ in range(60):
        best_h, best_set, best_score = None, None, 0.0
        for h in hub_pool:
            cand = [bid for bid in by_hub[h] if bid in unassigned]
            if not cand: continue
            keep = survivors(h, cand)
            if not keep: continue
            
            vol_req = sum(b_by_id[bid].volume for bid in keep)
            if used_handling.get(h, 0) + vol_req > inst.yard_info[h].capacity:
                continue
                
            needed_outbound_h = set()
            needed_outbound_origs = defaultdict(int)
            for bid in keep:
                b = b_by_id[bid]
                bk1 = (b.orig, h, b.commodity)
                bk2 = (h, b.dest, b.commodity)
                if bk1 not in open_blocks:
                    needed_outbound_origs[b.orig] = 1 
                if bk2 not in open_blocks:
                    needed_outbound_h.add(b.dest)
                    
            valid_origs = True
            for o in needed_outbound_origs:
                if used_tracks.get(o, 0) >= inst.yard_info[o].tracks:
                    valid_origs = False
                    break
            if not valid_origs: continue
            
            if used_tracks.get(h, 0) + len(needed_outbound_h) > inst.yard_info[h].tracks:
                continue
            
            score = vol_req
            if score > best_score:
                best_h, best_set, best_score = h, keep, score
                
        if not best_h: break
        
        for bid in best_set:
            b = b_by_id[bid]
            bk1, bk2 = (b.orig, best_h, b.commodity), (best_h, b.dest, b.commodity)
            net.routes[(b.orig, b.dest, b.commodity)] = [bk1, bk2]
            unassigned.discard(bid)
            if bk1 not in open_blocks:
                open_blocks.add(bk1)
                used_tracks[b.orig] += 1
            if bk2 not in open_blocks:
                open_blocks.add(bk2)
                used_tracks[best_h] += 1
            rescued_count += 1
        used_handling[best_h] += best_score

    for b in all_commodities:
        k = (b.orig, b.dest, b.commodity)
        if net.routes.get(k) or is_direct_only(b.commodity): continue
        sp_dist = inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1e9)
        if sp_dist <= 0 or not np.isfinite(sp_dist): continue
        for y in inst.yards:
            if y == b.orig or y == b.dest: continue
            blk1, blk2 = (b.orig, y, b.commodity), (y, b.dest, b.commodity)
            if blk1 in open_blocks and blk2 in open_blocks:
                d1 = inst.od_dist_lookup.get(b.orig, {}).get(y, 1e5)
                d2 = inst.od_dist_lookup.get(y, {}).get(b.dest, 1e5)
                if d1 + d2 <= 2.2 * sp_dist:
                    net.routes[k] = [blk1, blk2]
                    rescued_count += 1
                    break
                    
    if rescued_count > 0:
        print(f"  [Pre-Export Rescue] Successfully re-routed {rescued_count} stranded commodities via dynamic residual bin-covering & open trunklines.")

    net.recompute_from_routes(all_commodities)
    router = PhysicalRouter(inst, net)
    block_routes, stranded = router.run()

    out_file = export_solution(inst, net, block_routes, stranded,
                               out_dir=out_dir, scoring_root=scoring_root, validate=True)
    print(f"Solution successfully exported to {out_file} (Total Case Time: {time.time() - t_start_total:.2f}s)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layer", help="l1, l2, l3")
    parser.add_argument("multiplier", type=float, help="0.5, 1.0, 2.0")
    parser.add_argument("--data-root", default="../ras_release_v2.1/datasets")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--scoring-root", default="../ras_release_v2.1/scoring")
    parser.add_argument("--time-limit", type=int, default=150)
    parser.add_argument("--mip-gap", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    solve_case_zbb(args.layer, args.multiplier,
                    args.data_root, args.out_dir,
                    args.scoring_root,
                    args.time_limit, args.mip_gap, args.threads)



