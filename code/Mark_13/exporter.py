# ----------------------------------------------------------------------------
# ras_solver/exporter.py – Phase 4: Final JSON Assembly & Validator Self-Check
#
# Mark 4 Two-Layer Service Network Architecture
#
# CRITICAL FIXES APPLIED:
#   - Direct Block C4 floor filter maintained.
#   - Component 1 & 2 Vocabulary Sync: Uses `export_block_type_label` for 
#     block design to maintain C8 "Mixed Block" compliance.
#   - Kaggle Metric Sync: Pre-computes and maps the EXACT string casing from 
#     demand.csv into Component 2 (Blocking Sequence) to satisfy Rule 9b.
#   - NaN sanitisation in commodity IDs and volumes.
# ----------------------------------------------------------------------------

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict, deque
import heapq
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .config import scale_tag, export_block_type_label, is_classification, is_direct_only, min_block_volume
from .data_loader import Instance, SuperDemand
from .primal_builder import ServiceNetwork
from .physical_router import BlockKey, PathDict

CommodityKey = Tuple[str, str, str]

def _recompute_class_vol(class_routes: Dict[CommodityKey, List[BlockKey]],
                         bmap: Dict[CommodityKey, SuperDemand]) -> Dict[BlockKey, float]:
    vol = defaultdict(float)
    for bkey, rt in class_routes.items():
        b = bmap.get(bkey)
        if not b: continue
        for blk in rt:
            vol[blk] += b.volume
    return dict(vol)

def _find_dijkstra_path_over_open_blocks(
    orig: str,
    dest: str,
    comm: str,
    open_blocks: Set[BlockKey],
    vol: float,
    inst: Instance,
    yard_handling: Optional[Dict[str, float]] = None,
    exclude_yards: Optional[Set[str]] = None,
    max_dist_factor: float = 2.2,
) -> Optional[List[BlockKey]]:
    """Find the shortest multi-hop block path from orig to dest over open_blocks using heapq Dijkstra.

    Args:
        orig: Origin yard ID string.
        dest: Destination yard ID string.
        comm: Commodity type string.
        open_blocks: Set of open BlockKey tuples (u, v, comm).
        vol: Commodity volume.
        inst: Problem instance containing yard capacity and distance lookup.
        yard_handling: Optional dict tracking current handling load at yards.
        exclude_yards: Optional set of yard IDs to bypass as intermediate yards.
        max_dist_factor: Factor to scale direct OD distance cap (default 10.0).

    Returns:
        List of BlockKey tuples forming path from orig to dest, or None if not found.
    """
    if orig == dest:
        return []

    adj = defaultdict(list)
    for u, v, c in open_blocks:
        if c == comm:
            d = inst.od_dist_lookup.get(u, {}).get(v, 1.0)
            if d <= 0:
                d = 0.1
            adj[u].append((v, d, (u, v, c)))

    if orig not in adj:
        return None

    od_dist = inst.od_dist_lookup.get(orig, {}).get(dest, 0.0)
    max_dist = max_dist_factor * od_dist + 1e4 if od_dist > 0 else 1e9

    pq: List[Tuple[float, int, str, List[BlockKey]]] = [(0.0, 0, orig, [])]
    visited: Dict[str, float] = {}

    while pq:
        d, hops, u, path = heapq.heappop(pq)

        if u == dest:
            return path

        if hops >= 10 or d > max_dist:
            continue

        if u in visited and visited[u] <= d:
            continue
        visited[u] = d

        for v, edge_d, blk in adj.get(u, []):
            if any(b[0] == v for b in path):
                continue
            if exclude_yards and v in exclude_yards and v != dest:
                continue
            if yard_handling is not None and v != dest:
                if v in inst.yard_info:
                    cap = inst.yard_info[v].capacity
                    if yard_handling.get(v, 0.0) + vol > cap:
                        continue

            heapq.heappush(pq, (d + edge_d, hops + 1, v, path + [blk]))

    return None


def _enforce_feasibility(class_routes: Dict[CommodityKey, List[BlockKey]],
                         bmap: Dict[CommodityKey, SuperDemand],
                         inst: Instance) -> Dict[CommodityKey, List[BlockKey]]:
    """Enforce feasibility on classification routes for min-volume (C4), track limits (C2),
    and yard handling capacities (C3).

    When a classification block is removed due to C4, C2, or C3, affected commodities are NOT
    simply deleted. Instead, non-destructive multi-hop Dijkstra rerouting is attempted
    over the remaining valid open blocks for all unrescued commodities.

    Args:
        class_routes: Mapping from CommodityKey to list of BlockKey tuples representing routes.
        bmap: Mapping from CommodityKey to SuperDemand objects.
        inst: Problem instance containing yard capacity, track limits, distance lookup, etc.

    Returns:
        Dict mapping CommodityKey to feasibility-repaired list of BlockKey tuples.
    """
    routes = dict(class_routes)
    yard_info = inst.yard_info

    def dist(k: BlockKey) -> float:
        return inst.od_dist_lookup.get(k[0], {}).get(k[1], 0.0)

    for iteration in range(1000):
        bvol = defaultdict(float)
        blk_to_commodities = defaultdict(set)
        for bkey, rt in routes.items():
            b = bmap.get(bkey)
            if not b: continue
            for blk in rt:
                bvol[blk] += b.volume
                blk_to_commodities[blk].add(bkey)

        # C4 Filter — sort by damage (fewest affected commodities first)
        bad = [(blk, len(blk_to_commodities[blk])) for blk, v in bvol.items()
               if is_classification(blk[2], inst.manifest_label)
               and 0 < v < inst.block_min_volume(blk[0], blk[1])]
        if bad:
            # Fix least-damaging violations first to minimize cascade
            bad.sort(key=lambda x: x[1])
            worst_blk = bad[0][0]

            valid_open_blocks = set(bvol.keys()) - {worst_blk}
            affected_bkeys = list(blk_to_commodities[worst_blk])

            for bkey in affected_bkeys:
                b = bmap.get(bkey)
                if not b:
                    routes.pop(bkey, None)
                    continue
                # Non-destructive multi-hop Dijkstra rerouting over remaining valid open blocks
                new_rt = _find_dijkstra_path_over_open_blocks(
                    b.orig, b.dest, b.commodity, valid_open_blocks, b.volume, inst
                )
                if new_rt:
                    routes[bkey] = new_rt
                else:
                    routes.pop(bkey, None)
            continue

        # C2 Filter — track capacity limits at yards
        blocks_out = defaultdict(set)
        for blk, v in bvol.items():
            if v > 0 and is_classification(blk[2], inst.manifest_label):
                blocks_out[blk[0]].add(blk)

        dropblk = set()
        for y, blks in blocks_out.items():
            tr = yard_info[y].tracks if y in yard_info else 10**9
            if len(blks) > tr:
                # Keep highest-value blocks (volume * distance)
                ordered = sorted(blks, key=lambda k: bvol[k] * max(dist(k), 1.0))
                dropblk.update(ordered[:len(blks) - tr])

        if dropblk:
            valid_open_blocks = set(bvol.keys()) - dropblk
            affected_bkeys = [bk for bk, rt in routes.items() if any(b in dropblk for b in rt)]

            for bkey in affected_bkeys:
                b = bmap.get(bkey)
                if not b:
                    routes.pop(bkey, None)
                    continue
                # Non-destructive multi-hop Dijkstra rerouting over remaining valid open blocks
                new_rt = _find_dijkstra_path_over_open_blocks(
                    b.orig, b.dest, b.commodity, valid_open_blocks, b.volume, inst
                )
                if new_rt:
                    routes[bkey] = new_rt
                else:
                    routes.pop(bkey, None)
            continue

        # C3 Filter — handling capacity limits
        handling = defaultdict(float)
        units_at = defaultdict(list)
        for bkey, rt in routes.items():
            b = bmap.get(bkey)
            if not b: continue
            for i in range(len(rt) - 1):
                y = rt[i][1]
                handling[y] += b.volume
                units_at[y].append(bkey)

        over = [y for y, load in handling.items() if y in yard_info and load > yard_info[y].capacity]
        if over:
            valid_open_blocks = {blk for blk, v in bvol.items() if v > 0}
            over_set = set(over)

            affected_c3 = []
            for y in over:
                for bk in set(units_at[y]):
                    if bk not in affected_c3:
                        affected_c3.append(bk)
            affected_c3.sort(key=lambda bk: bmap[bk].volume if bk in bmap else 0.0)

            for bkey in affected_c3:
                old_rt = routes.get(bkey)
                if not old_rt: continue
                b = bmap.get(bkey)
                if not b: continue

                overloaded_used = {old_rt[i][1] for i in range(len(old_rt) - 1) if old_rt[i][1] in over_set and handling[old_rt[i][1]] > yard_info[old_rt[i][1]].capacity}
                if not overloaded_used:
                    continue

                # Attempt Dijkstra rerouting over open blocks that bypass yard y or fit capacity before dropping
                new_rt = _find_dijkstra_path_over_open_blocks(
                    b.orig, b.dest, b.commodity, valid_open_blocks, b.volume, inst,
                    yard_handling=handling, exclude_yards=overloaded_used
                )
                if not new_rt:
                    curr_overloaded = {y for y in over if handling[y] > yard_info[y].capacity}
                    new_rt = _find_dijkstra_path_over_open_blocks(
                        b.orig, b.dest, b.commodity, valid_open_blocks, b.volume, inst,
                        yard_handling=handling, exclude_yards=curr_overloaded
                    )
                if new_rt:
                    for i in range(len(old_rt) - 1):
                        handling[old_rt[i][1]] -= b.volume
                    for i in range(len(new_rt) - 1):
                        handling[new_rt[i][1]] += b.volume
                    routes[bkey] = new_rt

            # If any yards remain overloaded after rerouting attempts, drop smallest commodities
            over_remaining = [y for y in over if handling[y] > yard_info[y].capacity]
            if over_remaining:
                drop = set()
                for y in over_remaining:
                    cap = yard_info[y].capacity
                    load = handling[y]
                    for bkey in sorted(set(units_at[y]), key=lambda bk: bmap[bk].volume if bk in bmap else 0.0):
                        if load <= cap: break
                        if bkey in drop: continue
                        rt = routes.get(bkey)
                        if rt and any(rt[i][1] == y for i in range(len(rt) - 1)):
                            load -= bmap[bkey].volume
                            drop.add(bkey)
                for bk in drop: routes.pop(bk, None)
            continue
        break

    # Hard guarantee, not just a soft cap: the repair loop above is bounded at 1000
    # iterations and fixes one violation category per pass, so on a large/slow-converging
    # instance it could in principle exhaust its budget while a violation still remains --
    # silently returning routes that fail the official validator's C2/C3/C4 checks and flip
    # an entire case from valid to invalid (dropped from the scoring ladder entirely, far
    # worse than the under-service that dropping a few commodities here costs).
    #
    # This also closes a SEPARATE, previously-unguarded gap: downstream, this function's
    # caller aggregates `block_vol` (which feeds both the exported block_volume field and
    # every C4 floor check) by summing every route's volume unconditionally, but the actual
    # Component-2 emission (export()'s _emit() call site) silently SKIPS any route whose
    # first block doesn't start at the commodity's own origin or whose last block doesn't
    # end at its destination. A route that is resource-feasible (passes every check in the
    # loop above) but structurally malformed -- e.g. left unsorted after a route-ordering
    # step upstream failed silently -- would count toward a block's C4-clearing volume here
    # while contributing ZERO actual volume to the real exported sequence, making a block
    # LOOK like it clears its floor when the validator's own recomputation (from Component 2
    # only, not our internal bookkeeping) would find it doesn't. Enforcing structural
    # validity here, not just resource feasibility, guarantees this function's return value
    # actually matches what its caller assumes.
    while True:
        bvol = defaultdict(float)
        blk_to_commodities = defaultdict(set)
        to_drop: Set[CommodityKey] = set()

        for bkey, rt in routes.items():
            b = bmap.get(bkey)
            if not b:
                continue
            if not rt or rt[0][0] != b.orig or rt[-1][1] != b.dest:
                to_drop.add(bkey)
                continue
            # Rule 1b (no_subtour): a blocking sequence may not revisit a yard. Checked here
            # because NOTHING else in this pipeline enforces it -- the repair loop above covers
            # C2/C3/C4 only, and the rescue/consolidation stages downstream (Patch H hub
            # consolidation, Patch J/K pooling) compose routes as [o->h1, h1->h2, h2->d]
            # without ever verifying the composition doesn't fold back on itself. Demonstrated,
            # not hypothetical: widening the bridge radius produced
            # "10223 -> 10023 -> 10223 -> 10247" and the official validator failed the whole
            # case on 1b. An invalid case is scored as UNSOLVED, which costs far more than the
            # under-service of dropping one commodity here. The short 1.299x bridge cap has
            # been masking this by keeping bridges too short to double back; this makes the
            # guarantee explicit instead of incidental.
            yards_visited = [rt[0][0]] + [blk[1] for blk in rt]
            if len(set(yards_visited)) != len(yards_visited):
                to_drop.add(bkey)
                continue
            for blk in rt:
                bvol[blk] += b.volume
                blk_to_commodities[blk].add(bkey)

        for blk, v in bvol.items():
            if is_classification(blk[2], inst.manifest_label) and 0 < v < inst.block_min_volume(blk[0], blk[1]):
                to_drop.update(blk_to_commodities[blk])

        blocks_out = defaultdict(set)
        for blk, v in bvol.items():
            if v > 0 and is_classification(blk[2], inst.manifest_label):
                blocks_out[blk[0]].add(blk)
        for y, blks in blocks_out.items():
            tr = yard_info[y].tracks if y in yard_info else 10**9
            if len(blks) > tr:
                ordered = sorted(blks, key=lambda k: bvol[k] * max(dist(k), 1.0))
                for blk in ordered[:len(blks) - tr]:
                    to_drop.update(blk_to_commodities[blk])

        handling = defaultdict(float)
        for bkey, rt in routes.items():
            b = bmap.get(bkey)
            if not b or bkey in to_drop:
                continue
            for i in range(len(rt) - 1):
                handling[rt[i][1]] += b.volume
        for y, load in handling.items():
            if y in yard_info and load > yard_info[y].capacity:
                for bkey, rt in routes.items():
                    if bkey in to_drop:
                        continue
                    if any(rt[i][1] == y for i in range(len(rt) - 1)):
                        to_drop.add(bkey)

        if not to_drop:
            break
        for bk in to_drop:
            routes.pop(bk, None)

    return routes


class SolutionExporter:
    def __init__(self, inst: Instance, net: ServiceNetwork,
                 block_routes: Dict[BlockKey, PathDict],
                 stranded_commodities: List[CommodityKey],
                 out_dir: str = ".", scoring_root: str = "scoring",
                 validate: bool = True):
        self.inst = inst
        self.net = net
        self.block_routes = block_routes
        self.stranded = stranded_commodities
        self.out_dir = Path(out_dir)
        self.scoring_root = Path(scoring_root)
        self.validate = validate
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.block_id_map: Dict[BlockKey, int] = {}
        self.validator_path = self.scoring_root / "fast_validator_v2_0.py"
        self.od_matrix_path = self.scoring_root / "od_distance_matrix.csv"
        self.verbose = getattr(self.inst, "verbose", True)

        # Pre-compute valid IDs AND their exact official case string (for Kaggle Metric 9b tuple check)
        self.valid_commodity_ids = set()
        self.cid_to_official_type = {}
        
        id_col = next((c for c in ['commodity_id', 'demand_id'] if c in self.inst.demand_df.columns), None)
        type_col = next((c for c in ['commodity_type', 'block_type'] if c in self.inst.demand_df.columns), None)
        
        if id_col:
            for _, row in self.inst.demand_df.iterrows():
                try:
                    did_val = row[id_col]
                    if pd.isna(did_val):
                        continue
                    cid = int(float(did_val))
                    self.valid_commodity_ids.add(cid)
                    if type_col and not pd.isna(row[type_col]):
                        self.cid_to_official_type[cid] = str(row[type_col]).strip()
                except Exception:
                    pass
                    
        if self.verbose and self.valid_commodity_ids:
            print(f"  [Exporter] Loaded {len(self.valid_commodity_ids)} valid commodity IDs.")

    def _build_inputs(self) -> Dict:
        # Create a copy to avoid mutating the master instance DataFrame
        demand_df = self.inst.demand_df.copy()
        
        # Rename columns to the schema expected by the validator
        rename_map = {}
        col_set = set(demand_df.columns)
        if "demand_id" in col_set and "commodity_id" not in col_set:
            rename_map["demand_id"] = "commodity_id"
        if "origin_yard" in col_set and "origin_yard_id" not in col_set:
            rename_map["origin_yard"] = "origin_yard_id"
        if "destination_yard_id" in col_set and "dest_yard_id" not in col_set:
            rename_map["destination_yard_id"] = "dest_yard_id"
        if "block_type" in col_set and "commodity_type" not in col_set:
            rename_map["block_type"] = "commodity_type"
        if rename_map:
            demand_df = demand_df.rename(columns=rename_map)
        
        # Ensure types are correct for JSON serialization
        if "commodity_id" in demand_df.columns:
            demand_df["commodity_id"] = demand_df["commodity_id"].astype(int)
        if "commodity_type" in demand_df.columns:
            demand_df["commodity_type"] = demand_df["commodity_type"].astype(str)

        nodes_json = json.loads(self.inst.nodes_df.to_json(orient="records"))
        links_json = json.loads(self.inst.links_df.to_json(orient="records"))
        demands_json = json.loads(demand_df.to_json(orient="records"))

        settings_json = dict(self.inst.settings)
        settings_json["demand_multiplier"] = float(self.inst.multiplier)

        return {
            "settings": settings_json,
            "nodes": nodes_json,
            "links": links_json,
            "demands": demands_json,
        }

    def _residual_recovery(self, class_routes: Dict[CommodityKey, List[BlockKey]], bmap: Dict[CommodityKey, SuperDemand]) -> Dict[CommodityKey, List[BlockKey]]:
        import time
        t0 = time.time()
        
        surviving_blocks = set()
        handling_usage = defaultdict(float)
        link_usage = defaultdict(float)
        served_bkeys = set(class_routes.keys())
        
        for bkey, rt in class_routes.items():
            b = bmap.get(bkey)
            if not b: continue
            for blk in rt:
                surviving_blocks.add(blk)
                if blk in self.block_routes:
                    for lid in self.block_routes[blk]["links"]:
                        link_usage[lid] += b.volume
            for i in range(len(rt) - 1):
                y = rt[i][1]
                handling_usage[y] += b.volume
                
        remaining_c3 = {}
        for y, info in self.inst.yard_info.items():
            remaining_c3[y] = max(0.0, info.capacity - handling_usage.get(y, 0.0))
            
        remaining_c5 = {}
        for lid, cap in self.inst.link_capacity.items():
            remaining_c5[lid] = max(0.0, cap - link_usage.get(lid, 0.0))
            
        stranded_bkeys = [k for k in bmap.keys() if k not in served_bkeys and not is_direct_only(k[2])]
        stranded_bundles = [bmap[k] for k in stranded_bkeys if k in bmap]
        stranded_bundles.sort(key=lambda b: b.volume, reverse=True)
        
        # =========================================================================
        # PATCH G: POOLED DIRECT-BLOCK RECOVERY
        # =========================================================================
        from .config import min_block_volume
        from scipy.sparse.csgraph import dijkstra
        from scipy.sparse import csr_matrix
        import numpy as np

        yard_outbound = defaultdict(set)
        for (u, v, comm) in surviving_blocks:
            yard_outbound[u].add((v, comm))
            
        remaining_c2 = {}
        for i, y in enumerate(self.inst.yards):
            used = len(yard_outbound[y])
            remaining_c2[y] = max(0, int(self.inst.yard_tracks_arr[i]) - used)
            
        still_stranded = []
        rec_direct = 0
        
        for b in stranded_bundles:
            floor = min_block_volume(b.od_distance, self.inst.settings)
            
            # 1. Does it clear C4 on its own?
            if b.volume >= floor:
                # 2. Check C2 (Tracks) at origin
                if remaining_c2.get(b.orig, 0) > 0:
                    # 3. Check C3 (Handling) at destination
                    # For direct blocks, destination handling isn't usually a bottleneck, but we check anyway
                    if remaining_c3.get(b.dest, self.inst.yard_info[b.dest].capacity if b.dest in self.inst.yard_info else 1e9) >= 0: # C3 is just a check, destination handling is always required
                        
                        # 4. Check C5 via Dijkstra on masked physical graph
                        w = self.inst.csr_length.copy()
                        for i, lid_idx in enumerate(self.inst.csr_link_idx):
                            lid = self.inst.unique_link_ids[lid_idx]
                            if remaining_c5.get(lid, 0.0) < b.volume:
                                w[i] = np.inf
                                
                        num_nodes = len(self.inst.node_index)
                        graph = csr_matrix((w, (self.inst.csr_row, self.inst.csr_col)), shape=(num_nodes, num_nodes))
                        
                        u_node = self.inst.node_index.get(b.orig)
                        d_node = self.inst.node_index.get(b.dest)
                        
                        if u_node is not None and d_node is not None:
                            dist_arr, pred_arr = dijkstra(graph, directed=False, indices=[u_node], return_predecessors=True)
                            dist_arr = dist_arr[0]
                            pred_arr = pred_arr[0]
                            
                            if np.isfinite(dist_arr[d_node]) and dist_arr[d_node] <= 1.299 * b.od_distance + 1e-4:
                                links = []
                                nodes = [self.inst.idx_to_node[d_node]]
                                cur = d_node
                                while cur != u_node and cur >= 0:
                                    p = pred_arr[cur]
                                    if p < 0: break
                                    n1, n2 = self.inst.idx_to_node[p], self.inst.idx_to_node[cur]
                                    lid = self.inst.node_pair_to_link.get((n1, n2)) or self.inst.node_pair_to_link.get((n2, n1))
                                    if lid: links.append(lid)
                                    nodes.append(n1)
                                    cur = p
                                    
                                if cur == u_node:
                                    # Enforce strict C5 link capacity check
                                    if all(remaining_c5.get(l_id, 1e9) >= b.volume for l_id in links):
                                        links.reverse()
                                        nodes.reverse()
                                        blk = (b.orig, b.dest, b.commodity)
                                        
                                        # Create the block
                                        class_routes[(b.orig, b.dest, b.commodity)] = [blk]
                                        surviving_blocks.add(blk)
                                        self.block_routes[blk] = {"links": links, "nodes": nodes, "dist": dist_arr[d_node]}
                                        
                                        # Deduct resources
                                        remaining_c2[b.orig] -= 1
                                        for lid in links:
                                            remaining_c5[lid] -= b.volume
                                            
                                        served_bkeys.add((b.orig, b.dest, b.commodity))
                                        rec_direct += 1
                                        continue
                                        
            still_stranded.append(b)
            
        stranded_bundles = still_stranded
        if self.verbose:
            print(f"  [Exporter] _pooled_direct_recovery: Rescued {rec_direct} thick commodities as new direct blocks.")
        # =========================================================================

        # =========================================================================
        # PATCH H: HUB-AND-SPOKE TRUNK CONSOLIDATION ENGINE
        # =========================================================================
        rec_hub = 0
        
        comm_types = set(b.commodity for b in stranded_bundles)
        hubs = sorted([y for y in self.inst.yards if remaining_c2.get(y,0) >= 2], 
                      key=lambda y: remaining_c3.get(y,0), reverse=True)[:32]
                      
        still_stranded_hub = []
        
        for comm in comm_types:
            c_bundles = [b for b in stranded_bundles if b.commodity == comm]
            if not c_bundles: continue
            
            # Map orig to best h1, dest to best h2
            orig_h1 = {}
            for b in c_bundles:
                if b.orig not in orig_h1:
                    best_h1, best_d = None, 1e9
                    for h in hubs:
                        d = self.inst.od_dist_lookup.get(b.orig, {}).get(h, 1e9)
                        if d < best_d: best_d, best_h1 = d, h
                    orig_h1[b.orig] = best_h1
                    
            dest_h2 = {}
            for b in c_bundles:
                if b.dest not in dest_h2:
                    best_h2, best_d = None, 1e9
                    for h in hubs:
                        d = self.inst.od_dist_lookup.get(h, {}).get(b.dest, 1e9)
                        if d < best_d: best_d, best_h2 = d, h
                    dest_h2[b.dest] = best_h2
            
            pair_bundles = defaultdict(list)
            for b in c_bundles:
                h1 = orig_h1.get(b.orig)
                h2 = dest_h2.get(b.dest)
                if h1 and h2:
                    d1 = self.inst.od_dist_lookup.get(b.orig, {}).get(h1, 1e9) if b.orig != h1 else 0
                    d2 = self.inst.od_dist_lookup.get(h1, {}).get(h2, 1e9) if h1 != h2 else 0
                    d3 = self.inst.od_dist_lookup.get(h2, {}).get(b.dest, 1e9) if h2 != b.dest else 0
                    # C6 is checked per BLOCK against that block's own two-endpoint shortest
                    # path (fast_validator_v2_0.py), not against the full commodity trip. Each
                    # of the up-to-3 segments built below (ensure_block) is routed at its own
                    # true shortest-path distance, so it's independently C6-compliant regardless
                    # of the aggregate d1+d2+d3 vs. the full-trip od_distance. Only reject
                    # obviously-unreachable pairs (d1/d2/d3 == 1e9 sentinel).
                    if d1 < 1e9 and d2 < 1e9 and d3 < 1e9:
                        pair_bundles[(h1, h2)].append(b)
                    else:
                        still_stranded_hub.append(b)
                else:
                    still_stranded_hub.append(b)
                    
            for (h1, h2), grp in pair_bundles.items():
                # Try to build blocks: orig->h1, h1->h2, h2->dest
                orig_vol = defaultdict(float)
                dest_vol = defaultdict(float)
                trunk_vol = 0.0
                for b in grp:
                    orig_vol[b.orig] += b.volume
                    dest_vol[b.dest] += b.volume
                    if h1 != h2: trunk_vol += b.volume
                    
                # Iterative C4 filtering
                accepted = list(grp)
                changed = True
                while changed:
                    changed = False
                    orig_vol.clear()
                    dest_vol.clear()
                    trunk_vol = 0.0
                    for b in accepted:
                        orig_vol[b.orig] += b.volume
                        dest_vol[b.dest] += b.volume
                        if h1 != h2: trunk_vol += b.volume
                        
                    new_acc = []
                    for b in accepted:
                        ok = True
                        if b.orig != h1:
                            if (b.orig, h1, comm) not in surviving_blocks:
                                d = self.inst.od_dist_lookup.get(b.orig, {}).get(h1, 1e9)
                                if orig_vol[b.orig] < min_block_volume(d, self.inst.settings): ok = False
                        if b.dest != h2:
                            if (h2, b.dest, comm) not in surviving_blocks:
                                d = self.inst.od_dist_lookup.get(h2, {}).get(b.dest, 1e9)
                                if dest_vol[b.dest] < min_block_volume(d, self.inst.settings): ok = False
                        if h1 != h2:
                            if (h1, h2, comm) not in surviving_blocks:
                                d = self.inst.od_dist_lookup.get(h1, {}).get(h2, 1e9)
                                if trunk_vol < min_block_volume(d, self.inst.settings): ok = False
                                
                        if ok:
                            new_acc.append(b)
                        else:
                            changed = True
                    accepted = new_acc
                    
                if not accepted:
                    still_stranded_hub.extend(grp)
                    continue
                    
                # Track C2
                req_c2 = defaultdict(int)
                for b in accepted:
                    if b.orig != h1 and (b.orig, h1, comm) not in surviving_blocks:
                        req_c2[b.orig] = 1
                if h1 != h2 and (h1, h2, comm) not in surviving_blocks:
                    req_c2[h1] += 1
                for b in accepted:
                    if b.dest != h2 and (h2, b.dest, comm) not in surviving_blocks:
                        req_c2[h2] += 1
                        
                c2_ok = True
                for y, req in req_c2.items():
                    if remaining_c2.get(y, 0) < req: c2_ok = False
                    
                if not c2_ok:
                    still_stranded_hub.extend(accepted)
                    continue
                    
                # Track C3
                h1_load = sum(b.volume for b in accepted if b.orig != h1)
                h2_load = sum(b.volume for b in accepted if b.dest != h2)
                
                if remaining_c3.get(h1, 0) < h1_load or remaining_c3.get(h2, 0) < h2_load:
                    still_stranded_hub.extend(accepted)
                    continue
                    
                # Commit!
                for y, req in req_c2.items(): remaining_c2[y] -= req
                remaining_c3[h1] -= h1_load
                remaining_c3[h2] -= h2_load
                
                # Register blocks
                def ensure_block(u, v, c, vol):
                    blk = (u, v, c)
                    if blk in surviving_blocks: return True
                    num_nodes = len(self.inst.node_index)
                    w = self.inst.csr_length.copy()
                    graph = csr_matrix((w, (self.inst.csr_row, self.inst.csr_col)), shape=(num_nodes, num_nodes))
                    u_node = self.inst.node_index.get(u)
                    v_node = self.inst.node_index.get(v)
                    if u_node is not None and v_node is not None:
                        dist_arr, pred_arr = dijkstra(graph, directed=False, indices=[u_node], return_predecessors=True)
                        dist_arr, pred_arr = dist_arr[0], pred_arr[0]
                        if np.isfinite(dist_arr[v_node]):
                            links = []
                            nodes = [self.inst.idx_to_node[v_node]]
                            cur = v_node
                            while cur != u_node and cur >= 0:
                                p = pred_arr[cur]
                                if p < 0: break
                                n1, n2 = self.inst.idx_to_node[p], self.inst.idx_to_node[cur]
                                lid = self.inst.node_pair_to_link.get((n1, n2)) or self.inst.node_pair_to_link.get((n2, n1))
                                if lid: links.append(lid)
                                nodes.append(n1)
                                cur = p
                            if cur == u_node:
                                links.reverse()
                                nodes.reverse()
                                self.block_routes[blk] = {"links": links, "nodes": nodes, "dist": dist_arr[v_node]}
                                surviving_blocks.add(blk)
                                return True
                    return False

                for b in accepted:
                    route = []
                    ok = True
                    if b.orig != h1:
                        if not ensure_block(b.orig, h1, comm, b.volume): ok = False
                        else: route.append((b.orig, h1, comm))
                    if h1 != h2:
                        if not ensure_block(h1, h2, comm, b.volume): ok = False
                        else: route.append((h1, h2, comm))
                    if b.dest != h2:
                        if not ensure_block(h2, b.dest, comm, b.volume): ok = False
                        else: route.append((h2, b.dest, comm))
                        
                    if ok and route:
                        class_routes[(b.orig, b.dest, b.commodity)] = route
                        served_bkeys.add((b.orig, b.dest, b.commodity))
                        rec_hub += 1
                    else:
                        still_stranded_hub.append(b)
                        
        stranded_bundles = still_stranded_hub
        if self.verbose:
            print(f"  [Exporter] PATCH H: Hub Consolidation rescued {rec_hub} commodities.")
        # =========================================================================
        
        sb_lookup = set(surviving_blocks)
        
        rec1 = 0
        rec2 = 0
        
        # Build adjacency list of surviving blocks for Dijkstra
        adj = defaultdict(list)
        for (u, v, comm) in sb_lookup:
            # We only care about classification blocks since direct are 1-hop only
            if is_classification(comm, self.inst.manifest_label):
                adj[u].append((v, comm))
                
        for b in stranded_bundles:
            # Dijkstra to find shortest physical path over surviving blocks
            import heapq
            # Priority queue: (phys_dist, current_node, path_of_blocks)
            pq = [(0.0, b.orig, [])]
            visited = {}
            best_path = None
            
            # C6 is validated per BLOCK, not per commodity chain (see fast_validator_v2_0.py's
            # per-block check). Each hop's edge weight below is that hop's own shortest-path
            # distance, so any block chained here is C6-compliant on its own merits. This bound
            # is a search-tractability safety valve only, not a correctness constraint.
            max_dist = 1.299 * getattr(b, 'od_distance', 1e9) + 10000.0

            while pq:
                d, u, path = heapq.heappop(pq)
                
                if d > max_dist:
                    continue
                    
                if u == b.dest:
                    best_path = path
                    break
                    
                if u in visited and visited[u] <= d:
                    continue
                visited[u] = d
                
                for v, comm in adj.get(u, []):
                    if comm != b.commodity:
                        continue
                        
                    # Check C3 handling capacity at v (unless v is destination)
                    if v != b.dest and remaining_c3.get(v, 0.0) < b.volume:
                        continue
                        
                    # Check C5 link capacity
                    blk = (u, v, comm)
                    c5_ok = True
                    if blk in self.block_routes:
                        for lid in self.block_routes[blk]["links"]:
                            if remaining_c5.get(lid, 0.0) < b.volume:
                                c5_ok = False
                                break
                    if not c5_ok:
                        continue
                        
                    edge_dist = self.inst.od_dist_lookup.get(u, {}).get(v, 1e9)
                    if d + edge_dist <= max_dist:
                        heapq.heappush(pq, (d + edge_dist, v, path + [blk]))
                        
            if not best_path:
                floor = min_block_volume(b.od_distance, self.inst.settings)
                if b.volume >= floor and remaining_c2.get(b.orig, 1) > 0:
                    w = self.inst.csr_length.copy()
                    num_nodes = len(self.inst.node_index)
                    graph = csr_matrix((w, (self.inst.csr_row, self.inst.csr_col)), shape=(num_nodes, num_nodes))
                    u_node = self.inst.node_index.get(b.orig)
                    d_node = self.inst.node_index.get(b.dest)
                    if u_node is not None and d_node is not None:
                        dist_arr, pred_arr = dijkstra(graph, directed=False, indices=[u_node], return_predecessors=True)
                        dist_arr, pred_arr = dist_arr[0], pred_arr[0]
                        if np.isfinite(dist_arr[d_node]) and dist_arr[d_node] <= 1.299 * b.od_distance + 1e-4:
                            links = []
                            nodes = [self.inst.idx_to_node[d_node]]
                            cur = d_node
                            while cur != u_node and cur >= 0:
                                p = pred_arr[cur]
                                if p < 0: break
                                n1, n2 = self.inst.idx_to_node[p], self.inst.idx_to_node[cur]
                                lid = self.inst.node_pair_to_link.get((n1, n2)) or self.inst.node_pair_to_link.get((n2, n1))
                                if lid: links.append(lid)
                                nodes.append(n1)
                                cur = p
                            if cur == u_node:
                                if all(remaining_c5.get(l_id, 1e9) >= b.volume for l_id in links):
                                    links.reverse()
                                    nodes.reverse()
                                    blk = (b.orig, b.dest, b.commodity)
                                    best_path = [blk]
                                    self.block_routes[blk] = {"links": links, "nodes": nodes, "dist": dist_arr[d_node]}
                                    remaining_c2[b.orig] -= 1

            if best_path:
                class_routes[(b.orig, b.dest, b.commodity)] = best_path
                for blk in best_path:
                    v = blk[1]
                    if v != b.dest:
                        remaining_c3[v] -= b.volume
                    if blk in self.block_routes:
                        for lid in self.block_routes[blk]["links"]:
                            remaining_c5[lid] -= b.volume
                if len(best_path) == 1:
                    rec1 += 1
                elif len(best_path) == 2:
                    rec2 += 1
                else:
                    # Let's count n-hop in rec2 for now
                    rec2 += 1
                
        if self.verbose:
            print(f"  [Exporter] _residual_recovery: Dijkstra recovered {rec1+rec2} commodities (1-hop={rec1}, multi={rec2}), time={time.time() - t0:.2f}s")
            
        # ----------------------------------------------------------------------
        # PATCH I: HYBRID JUMPSTART BRIDGE RECOVERY ENGINE
        # Rescues classification traffic stranded by C4 min-volume filters (especially in 0.5x cases)
        # by bridging into/out of the existing open block network using short hops.
        # ----------------------------------------------------------------------
        still_stranded = [b for k, b in bmap.items() if k not in class_routes]
        if still_stranded:
            t_patch = time.time()
            still_stranded.sort(key=lambda b: b.volume, reverse=True)
            
            num_nodes = len(self.inst.node_index)
            w = self.inst.csr_length.copy()
            graph = csr_matrix((w, (self.inst.csr_row, self.inst.csr_col)), shape=(num_nodes, num_nodes))
            
            def _try_open_bridge_block(u, v, c, required_vol):
                if remaining_c2.get(u, 0) < 1:
                    return False
                d_uv = self.inst.od_dist_lookup.get(u, {}).get(v, 1e9)
                if not np.isfinite(d_uv) or d_uv >= 1e9:
                    return False
                if required_vol < min_block_volume(d_uv, self.inst.settings):
                    return False
                
                blk = (u, v, c)
                if blk in surviving_blocks:
                    return True
                if blk in self.block_routes:
                    if all(remaining_c5.get(l_id, 1e9) >= required_vol for l_id in self.block_routes[blk]["links"]):
                        surviving_blocks.add(blk)
                        remaining_c2[u] -= 1
                        return True
                    return False
                
                u_idx = self.inst.node_index.get(u)
                v_idx = self.inst.node_index.get(v)
                if u_idx is None or v_idx is None:
                    return False
                
                dist_arr, pred_arr = dijkstra(graph, directed=False, indices=[u_idx], return_predecessors=True)
                dist_arr, pred_arr = dist_arr[0], pred_arr[0]
                if not np.isfinite(dist_arr[v_idx]):
                    return False
                
                links, nodes = [], [self.inst.idx_to_node[v_idx]]
                cur = v_idx
                while cur != u_idx and cur >= 0:
                    p = pred_arr[cur]
                    if p < 0: break
                    n1, n2 = self.inst.idx_to_node[p], self.inst.idx_to_node[cur]
                    lid = self.inst.node_pair_to_link.get((n1, n2)) or self.inst.node_pair_to_link.get((n2, n1))
                    if lid: links.append(lid)
                    nodes.append(n1)
                    cur = p
                
                if cur != u_idx:
                    return False
                if not all(remaining_c5.get(l_id, 1e9) >= required_vol for l_id in links):
                    return False
                
                links.reverse()
                nodes.reverse()
                self.block_routes[blk] = {"links": links, "nodes": nodes, "dist": dist_arr[v_idx]}
                surviving_blocks.add(blk)
                remaining_c2[u] -= 1
                return True

            adj_open = defaultdict(list)
            radj_open = defaultdict(list)
            for u_b, v_b, c_b in surviving_blocks:
                if is_classification(c_b, self.inst.manifest_label):
                    adj_open[u_b].append((v_b, c_b))
                    radj_open[v_b].append((u_b, c_b))
            
            rec_bridge = 0
            for b in list(still_stranded):
                if (b.orig, b.dest, b.commodity) in class_routes: continue
                vol = b.volume
                od_dist = b.od_distance
                # Search-tractability bound only -- C6 is per-block (see note above), and every
                # segment considered below is built/reused at its own true shortest-path
                # distance, so it's independently compliant regardless of this bound.
                max_d = 1.299 * od_dist + 10000.0
                best_route = None
                best_route_dist = 1e9
                
                # Strategy A: Tail Bridge (b.orig connected via open blocks to some Y, open block Y -> dest)
                reachable_from_orig = {b.orig: ([], 0.0)}
                q = deque([(b.orig, [], 0.0)])
                visited_orig = {b.orig}
                while q:
                    curr_y, curr_blks, curr_d = q.popleft()
                    if len(curr_blks) >= 3: continue
                    for next_y, blk_comm in adj_open.get(curr_y, []):
                        if blk_comm == b.commodity and next_y not in visited_orig:
                            if next_y != b.dest and remaining_c3.get(next_y, 0) < vol: continue
                            blk_tuple = (curr_y, next_y, blk_comm)
                            blk_dist = self.block_routes[blk_tuple]["dist"] if blk_tuple in self.block_routes else self.inst.od_dist_lookup.get(curr_y, {}).get(next_y, 1000.0)
                            new_d = curr_d + blk_dist
                            if new_d < max_d:
                                visited_orig.add(next_y)
                                new_blks = curr_blks + [blk_tuple]
                                reachable_from_orig[next_y] = (new_blks, new_d)
                                q.append((next_y, new_blks, new_d))
                
                for y, (pre_blks, pre_d) in reachable_from_orig.items():
                    final_blk = (y, b.dest, b.commodity)
                    d_y_dest = self.block_routes[final_blk]["dist"] if final_blk in self.block_routes else self.inst.od_dist_lookup.get(y, {}).get(b.dest, 1e9)
                    if pre_d + d_y_dest <= max_d:
                        if final_blk in surviving_blocks or _try_open_bridge_block(y, b.dest, b.commodity, vol):
                            if pre_d + d_y_dest < best_route_dist:
                                best_route_dist = pre_d + d_y_dest
                                best_route = pre_blks + [final_blk]
                
                # Strategy B: Head Bridge (open block orig -> Y, Y connected to dest via open blocks)
                if not best_route:
                    can_reach_dest = {b.dest: ([], 0.0)}
                    rq = deque([(b.dest, [], 0.0)])
                    visited_dest = {b.dest}
                    while rq:
                        curr_y, curr_blks, curr_d = rq.popleft()
                        if len(curr_blks) >= 3: continue
                        for prev_y, blk_comm in radj_open.get(curr_y, []):
                            if blk_comm == b.commodity and prev_y not in visited_dest:
                                if prev_y != b.orig and remaining_c3.get(prev_y, 0) < vol: continue
                                blk_tuple = (prev_y, curr_y, blk_comm)
                                blk_dist = self.block_routes[blk_tuple]["dist"] if blk_tuple in self.block_routes else self.inst.od_dist_lookup.get(prev_y, {}).get(curr_y, 1000.0)
                                new_d = curr_d + blk_dist
                                if new_d < max_d:
                                    visited_dest.add(prev_y)
                                    new_blks = [blk_tuple] + curr_blks
                                    can_reach_dest[prev_y] = (new_blks, new_d)
                                    rq.append((prev_y, new_blks, new_d))
                    
                    for y, (post_blks, post_d) in can_reach_dest.items():
                        first_blk = (b.orig, y, b.commodity)
                        d_orig_y = self.block_routes[first_blk]["dist"] if first_blk in self.block_routes else self.inst.od_dist_lookup.get(b.orig, {}).get(y, 1e9)
                        if d_orig_y + post_d <= max_d:
                            if first_blk in surviving_blocks or _try_open_bridge_block(b.orig, y, b.commodity, vol):
                                if d_orig_y + post_d < best_route_dist:
                                    best_route_dist = d_orig_y + post_d
                                    best_route = [first_blk] + post_blks
                
                # Strategy C: 2-Hop Regional Hub Discovery (orig -> Z -> dest)
                if not best_route and vol >= 350.0:
                    for Z in self.inst.yards:
                        if Z == b.orig or Z == b.dest: continue
                        if remaining_c3.get(Z, 0) < vol: continue
                        d1 = self.inst.od_dist_lookup.get(b.orig, {}).get(Z, 1e9)
                        if d1 >= 1e9 or vol < min_block_volume(d1, self.inst.settings): continue
                        d2 = self.inst.od_dist_lookup.get(Z, {}).get(b.dest, 1e9)
                        if d2 >= 1e9 or vol < min_block_volume(d2, self.inst.settings): continue
                        if d1 + d2 <= max_d:
                            blk1 = (b.orig, Z, b.commodity)
                            blk2 = (Z, b.dest, b.commodity)
                            if (blk1 in surviving_blocks or _try_open_bridge_block(b.orig, Z, b.commodity, vol)):
                                if (blk2 in surviving_blocks or _try_open_bridge_block(Z, b.dest, b.commodity, vol)):
                                    best_route = [blk1, blk2]
                                    break
                
                if best_route:
                    class_routes[(b.orig, b.dest, b.commodity)] = best_route
                    for blk in best_route:
                        v_blk = blk[1]
                        if v_blk != b.dest:
                            remaining_c3[v_blk] -= vol
                        if blk in self.block_routes:
                            for lid in self.block_routes[blk]["links"]:
                                remaining_c5[lid] -= vol
                        if blk not in surviving_blocks:
                            surviving_blocks.add(blk)
                            if is_classification(blk[2], self.inst.manifest_label):
                                adj_open[blk[0]].append((blk[1], blk[2]))
                                radj_open[blk[1]].append((blk[0], blk[2]))
                    rec_bridge += 1
            
            if self.verbose:
                print(f"  [Exporter] Patch I (Jumpstart Bridge) recovered {rec_bridge} additional commodities in {time.time() - t_patch:.2f}s")

            # =========================================================================
            # PATCH J & K: ORIGIN & DESTINATION POOLED TRUNK BRIDGING (300 HUBS)
            # =========================================================================
            t_patch_jk = time.time()
            rec_orig = 0
            rec_dest = 0
            yard_caps = {y: self.inst.yard_info[y].capacity if y in self.inst.yard_info else 0 for y in self.inst.yards}
            top_hubs = sorted(self.inst.yards, key=lambda y: yard_caps.get(y, 0), reverse=True)[:300]

            # --- PATCH J: ORIGIN POOLING ---
            unserved = [b for b in self.inst.classification_bundles if (b.orig, b.dest, b.commodity) not in class_routes]
            orig_pools = defaultdict(list)
            for b in unserved:
                orig_pools[(b.orig, b.commodity)].append(b)

            for (u, comm), pool in orig_pools.items():
                if not pool or remaining_c2.get(u, 0) < 1: continue
                tot_vol = sum(b.volume for b in pool)
                best_h = None
                best_served = []
                best_dist = 1e9
                for H in top_hubs:
                    if H == u: continue
                    d_uh = self.inst.od_dist_lookup.get(u, {}).get(H, 1e9)
                    if d_uh >= 1e9 or tot_vol < min_block_volume(d_uh, self.inst.settings): continue

                    served_pool = []
                    for b in pool:
                        if remaining_c3.get(H, 0) < b.volume and H != b.dest: continue
                        d_od = self.inst.od_dist_lookup.get(u, {}).get(b.dest, 1000.0)
                        # Search-tractability bound only -- see per-block C6 note above.
                        max_d = 1.299 * d_od + 10000.0
                        if d_uh >= max_d: continue
                        
                        if H == b.dest:
                            served_pool.append((b, [(u, H, comm)]))
                        elif (H, b.dest, comm) in surviving_blocks:
                            d_h_dest = self.inst.od_dist_lookup.get(H, {}).get(b.dest, 1e9)
                            if d_uh + d_h_dest <= max_d:
                                served_pool.append((b, [(u, H, comm), (H, b.dest, comm)]))
                        else:
                            d_h_dest = self.inst.od_dist_lookup.get(H, {}).get(b.dest, 1e9)
                            if d_uh + d_h_dest <= max_d and b.volume >= min_block_volume(d_h_dest, self.inst.settings) and remaining_c2.get(H, 0) > 0:
                                served_pool.append((b, [(u, H, comm), (H, b.dest, comm)], True))

                    if len(served_pool) > len(best_served) or (len(served_pool) == len(best_served) and len(served_pool) > 0 and d_uh < best_dist):
                        best_served = served_pool
                        best_h = H
                        best_dist = d_uh

                if best_h and len(best_served) > 0:
                    if _try_open_bridge_block(u, best_h, comm, tot_vol):
                        if is_classification(comm, self.inst.manifest_label):
                            adj_open[u].append((best_h, comm))
                            radj_open[best_h].append((u, comm))
                        for item in best_served:
                            b = item[0]
                            rt = item[1]
                            if len(item) == 3:
                                if not _try_open_bridge_block(best_h, b.dest, comm, b.volume): continue
                                if is_classification(comm, self.inst.manifest_label):
                                    adj_open[best_h].append((b.dest, comm))
                                    radj_open[b.dest].append((best_h, comm))
                            class_routes[(b.orig, b.dest, comm)] = rt
                            for blk in rt:
                                v_blk = blk[1]
                                if v_blk != b.dest: remaining_c3[v_blk] -= b.volume
                                if blk in self.block_routes:
                                    for lid in self.block_routes[blk]["links"]: remaining_c5[lid] -= b.volume
                                if blk not in surviving_blocks:
                                    surviving_blocks.add(blk)
                            rec_orig += 1

            # --- PATCH K: DESTINATION POOLING (MIRROR AGGREGATION) ---
            unserved_dest = [b for b in self.inst.classification_bundles if (b.orig, b.dest, b.commodity) not in class_routes]
            dest_pools = defaultdict(list)
            for b in unserved_dest:
                dest_pools[(b.dest, b.commodity)].append(b)

            for (v, comm), pool in dest_pools.items():
                if not pool: continue
                tot_vol = sum(b.volume for b in pool)
                best_h = None
                best_served = []
                best_dist = 1e9
                for H in top_hubs:
                    if H == v or remaining_c2.get(H, 0) < 1: continue
                    d_hv = self.inst.od_dist_lookup.get(H, {}).get(v, 1e9)
                    if d_hv >= 1e9 or tot_vol < min_block_volume(d_hv, self.inst.settings): continue

                    served_pool = []
                    for b in pool:
                        if remaining_c3.get(H, 0) < b.volume and H != b.orig: continue
                        d_od = self.inst.od_dist_lookup.get(b.orig, {}).get(v, 1000.0)
                        # Search-tractability bound only -- see per-block C6 note above.
                        max_d = 1.299 * d_od + 10000.0
                        if d_hv >= max_d: continue
                        
                        if H == b.orig:
                            served_pool.append((b, [(b.orig, v, comm)]))
                        elif (b.orig, H, comm) in surviving_blocks:
                            d_orig_h = self.inst.od_dist_lookup.get(b.orig, {}).get(H, 1e9)
                            if d_orig_h + d_hv <= max_d:
                                served_pool.append((b, [(b.orig, H, comm), (H, v, comm)]))
                        else:
                            d_orig_h = self.inst.od_dist_lookup.get(b.orig, {}).get(H, 1e9)
                            if d_orig_h + d_hv <= max_d and b.volume >= min_block_volume(d_orig_h, self.inst.settings) and remaining_c2.get(b.orig, 0) > 0:
                                served_pool.append((b, [(b.orig, H, comm), (H, v, comm)], True))

                    if len(served_pool) > len(best_served) or (len(served_pool) == len(best_served) and len(served_pool) > 0 and d_hv < best_dist):
                        best_served = served_pool
                        best_h = H
                        best_dist = d_hv

                if best_h and len(best_served) > 0:
                    if _try_open_bridge_block(best_h, v, comm, tot_vol):
                        if is_classification(comm, self.inst.manifest_label):
                            adj_open[best_h].append((v, comm))
                            radj_open[v].append((best_h, comm))
                        for item in best_served:
                            b = item[0]
                            rt = item[1]
                            if len(item) == 3:
                                if not _try_open_bridge_block(b.orig, best_h, comm, b.volume): continue
                                if is_classification(comm, self.inst.manifest_label):
                                    adj_open[b.orig].append((best_h, comm))
                                    radj_open[best_h].append((b.orig, comm))
                            class_routes[(b.orig, b.dest, comm)] = rt
                            for blk in rt:
                                v_blk = blk[1]
                                if v_blk != b.dest: remaining_c3[v_blk] -= b.volume
                                if blk in self.block_routes:
                                    for lid in self.block_routes[blk]["links"]: remaining_c5[lid] -= b.volume
                                if blk not in surviving_blocks:
                                    surviving_blocks.add(blk)
                            rec_dest += 1

            # =========================================================================
            # PATCH L: UNIVERSAL DIJKSTRA CIRCUITOUS RECOVERY (1.299x STRETCH)
            # =========================================================================
            rec_stretch = 0
            final_stranded = [b for b in self.inst.classification_bundles if (b.orig, b.dest, b.commodity) not in class_routes]
            for b in final_stranded:
                d_od = self.inst.od_dist_lookup.get(b.orig, {}).get(b.dest, 1000.0)
                # Search-tractability bound only -- see per-block C6 note above.
                max_d = 1.299 * d_od + 10000.0
                q = [(0.0, b.orig, [])]
                visited = {}
                found_rt = None
                while q:
                    d_cur, u_cur, path = heapq.heappop(q)
                    if u_cur == b.dest:
                        found_rt = path
                        break
                    if u_cur in visited and visited[u_cur] <= d_cur: continue
                    visited[u_cur] = d_cur
                    if len(path) >= 3: continue
                    for next_y, blk_comm in adj_open.get(u_cur, []):
                        if blk_comm == b.commodity and next_y not in visited:
                            if next_y != b.dest and remaining_c3.get(next_y, 0) < b.volume: continue
                            blk_tup = (u_cur, next_y, blk_comm)
                            d_blk = self.block_routes[blk_tup]["dist"] if blk_tup in self.block_routes else self.inst.od_dist_lookup.get(u_cur, {}).get(next_y, 1000.0)
                            if d_cur + d_blk <= max_d:
                                heapq.heappush(q, (d_cur + d_blk, next_y, path + [blk_tup]))
                if found_rt:
                    class_routes[(b.orig, b.dest, b.commodity)] = found_rt
                    for blk in found_rt:
                        v_blk = blk[1]
                        if v_blk != b.dest: remaining_c3[v_blk] -= b.volume
                        if blk in self.block_routes:
                            for lid in self.block_routes[blk]["links"]: remaining_c5[lid] -= b.volume
                    rec_stretch += 1

            if self.verbose:
                print(f"  [Exporter] Patches J/K/L recovered (OrigPool={rec_orig}, DestPool={rec_dest}, Stretch={rec_stretch}) commodities in {time.time() - t_patch_jk:.2f}s")

        return class_routes

    def export(self, filename: str = "solution_result.json") -> str:
        bmap = {(b.orig, b.dest, b.commodity): b for b in self.inst.classification_bundles}
        class_routes = {}
        direct_routes = {}
        
        for k, v in self.net.routes.items():
            if is_direct_only(k[2]):
                direct_routes[k] = v
            else:
                class_routes[k] = v

        # DIRECT BLOCK C4 FILTER
        direct_legal = {}
        direct_stranded_vol = 0.0
        for bkey, rt in direct_routes.items():
            b = next((d for d in self.inst.direct_bundles if (d.orig, d.dest, d.commodity) == bkey), None)
            if b:
                floor = min_block_volume(b.od_distance, self.inst.settings)
                if b.volume >= floor:
                    direct_legal[bkey] = rt
                else:
                    direct_stranded_vol += b.volume
        direct_routes = direct_legal

        # Feasibility repair on classification routes
        if self.verbose: print("  [Exporter] Starting _enforce_feasibility...")
        class_routes = _enforce_feasibility(class_routes, bmap, self.inst)
        if self.verbose: print("  [Exporter] Finished _enforce_feasibility.")
        # ATTRITION LEDGER -- the optimiser's in-memory objective was measured 25% ($456M on
        # l3x0.5) more optimistic than the shipped score, because everything below happens AFTER
        # the optimiser is done and it destroys commodities the optimiser counts as served. Count
        # the losses per stage so we know which constraint to teach the optimiser about.
        _att = [("after C2/C3/C4 enforce", len(class_routes))]

        # Residual capacity recovery
        if self.verbose: print("  [Exporter] Starting _residual_recovery...")
        class_routes = self._residual_recovery(class_routes, bmap)
        if self.verbose: print("  [Exporter] Finished _residual_recovery.")
        _att.append(("after residual_recovery", len(class_routes)))

        # Final feasibility cleanup to guarantee 100% PASS on C2, C3, and C4 check rules
        if self.verbose: print("  [Exporter] Running final feasibility check after recovery...")
        class_routes = _enforce_feasibility(class_routes, bmap, self.inst)
        if self.verbose: print("  [Exporter] Finished final feasibility check.")
        _att.append(("after 2nd enforce", len(class_routes)))

        # Enforce strict C5 Link Capacity Check to resolve overflows (Case 8 protection)
        link_loads = defaultdict(float)
        for bkey, rt in list(class_routes.items()) + list(direct_routes.items()):
            vol = bmap[bkey].volume if bkey in bmap else next((d.volume for d in self.inst.direct_bundles if (d.orig, d.dest, d.commodity) == bkey), 0.0)
            for blk in rt:
                if blk in self.block_routes:
                    for lid in self.block_routes[blk]["links"]:
                        link_loads[lid] += vol

        over_links = {lid for lid, load in link_loads.items() if lid in self.inst.link_capacity and load > self.inst.link_capacity[lid]}
        if over_links:
            if self.verbose: print(f"  [Exporter] C5 Link overflow detected on {len(over_links)} links. Resolving overflow...")
            for lid in list(over_links):
                cap = self.inst.link_capacity[lid]
                while link_loads[lid] > cap:
                    candidates = [bkey for bkey, rt in class_routes.items() if any(lid in self.block_routes.get(blk, {}).get("links", []) for blk in rt)]
                    if not candidates: break
                    drop_bkey = min(candidates, key=lambda k: bmap[k].volume if k in bmap else 1e9)
                    drop_vol = bmap[drop_bkey].volume if drop_bkey in bmap else 0.0
                    for blk in class_routes[drop_bkey]:
                        if blk in self.block_routes:
                            for l in self.block_routes[blk]["links"]: link_loads[l] -= drop_vol
                    del class_routes[drop_bkey]
            # Run one last quick check in case removing a commodity broke a C4 volume threshold
            class_routes = _enforce_feasibility(class_routes, bmap, self.inst)

        # FINAL C4 GUARANTEE -- last line of defence before the file is written.
        # Every repair above fixes one violation class and can re-break another; when the
        # MIP returns a poor solution the rescue loops run hard and a starved block can
        # survive to the output.  Observed on l3x0.5: Gurobi never closed the root relaxation
        # (gap 91%), 402 commodities were re-routed by the rescue pass, and the exported file
        # FAILED 4_min_block_volume with 22 violations.  An invalid case scores as UNSOLVED,
        # which drops the whole ladder interval -- far worse than the under-service of
        # releasing the commodities on a starved block.  Iterate to a fixed point, because
        # removing one route can starve the next block.
        for _c4_pass in range(1000):
            _bvol = defaultdict(float)
            for _bkey, _rt in list(class_routes.items()) + list(direct_routes.items()):
                _b = bmap.get(_bkey)
                if _b is None:
                    _b = next((d for d in self.inst.direct_bundles
                               if (d.orig, d.dest, d.commodity) == _bkey), None)
                if _b is None:
                    continue
                for _blk in _rt:
                    _bvol[_blk] += _b.volume
            _starved = set()
            for _blk, _v in _bvol.items():
                _d = self.inst.od_dist_lookup.get(_blk[0], {}).get(_blk[1], None)
                if _d is None or not np.isfinite(_d) or _d <= 0:
                    continue
                if 0 < _v < min_block_volume(_d, self.inst.settings):
                    _starved.add(_blk)
            if not _starved:
                break
            for _bkey in [k for k, rt in class_routes.items() if any(b in _starved for b in rt)]:
                del class_routes[_bkey]
            for _bkey in [k for k, rt in direct_routes.items() if any(b in _starved for b in rt)]:
                del direct_routes[_bkey]
            if self.verbose:
                print(f"  [Exporter] C4 guarantee: released routes on {len(_starved)} starved blocks")

        all_used_blocks = set()
        for rt in class_routes.values(): all_used_blocks.update(rt)
        for rt in direct_routes.values(): all_used_blocks.update(rt)

        final_blocks = [bk for bk in all_used_blocks if bk in self.block_routes]

        block_vol = defaultdict(float)
        for bkey, rt in class_routes.items():
            b = bmap.get(bkey)
            if b:
                for blk in rt: block_vol[blk] += b.volume
                
        for bkey, rt in direct_routes.items():
            b = next((d for d in self.inst.direct_bundles if (d.orig, d.dest, d.commodity) == bkey), None)
            if b:
                for blk in rt: block_vol[blk] += b.volume

        final_blocks = [bk for bk in final_blocks if block_vol.get(bk, 0.0) > 0]
        self.block_id_map = {bk: i+1 for i, bk in enumerate(final_blocks)}

        # ---- COMPONENT 1: Block Design ----
        blocks_json = []
        for bk in final_blocks:
            u, v, c = bk
            blocks_json.append({
                "block_id": self.block_id_map[bk],
                "from_yard_id": int(u),
                "to_yard_id": int(v),
                "block_type": export_block_type_label(c, self.inst.manifest_label),
                "block_volume": float(block_vol.get(bk, 0.0)),
            })

        # ---- COMPONENT 3: Physical Routes ----
        routes_json = []
        for bk in final_blocks:
            path = self.block_routes.get(bk)
            if path is None: continue
            routes_json.append({
                "block_id": self.block_id_map[bk],
                "from_yard_id": int(bk[0]),
                "physical_path_nodes": " -> ".join(str(x) for x in path.get("nodes", [bk[0], bk[1]])),
                "physical_path_links": " -> ".join(str(x) for x in path.get("links", [])),
            })

        # ---- COMPONENT 2: Blocking Sequence ----
        seqs_json = []

        def _emit(bundle, seq_str):
            for did, dvol in zip(bundle.demand_ids, bundle.demand_vols):
                # Sanitise commodity ID
                try:
                    if pd.isna(did) or did is None:
                        continue
                    cid = int(float(did))
                except (ValueError, TypeError):
                    if self.verbose:
                        print(f"  [Exporter] Skipping invalid commodity_id: {did}")
                    continue

                # Check against valid IDs
                if cid not in self.valid_commodity_ids:
                    if self.verbose:
                        print(f"  [Exporter] WARNING: skipping unknown commodity_id {cid}")
                    continue

                # Sanitise volume
                try:
                    vol = float(dvol)
                    if pd.isna(vol):
                        vol = 0.0
                except (ValueError, TypeError):
                    if self.verbose:
                        print(f"  [Exporter] Skipping invalid volume: {dvol}")
                    continue
                
                # Fetch official exact string casing (e.g. "Merchandise" instead of "merchandise")
                official_commodity_type = self.cid_to_official_type.get(cid, bundle.commodity)

                seqs_json.append({
                    "commodity_id": cid,
                    "commodity_type": official_commodity_type,
                    "origin_yard_id": int(bundle.orig),
                    "dest_yard_id": int(bundle.dest),
                    "volume": vol,
                    "blocking_sequence": seq_str,
                })

        for bkey, rt in class_routes.items():
            if not rt or any(blk not in self.block_id_map for blk in rt): continue
            b = bmap.get(bkey)
            if b:
                if rt[0][0] != b.orig or rt[-1][1] != b.dest: continue
                seq_str = " -> ".join(str(self.block_id_map[blk]) for blk in rt)
                _emit(b, seq_str)

        for bkey, rt in direct_routes.items():
            if not rt or any(blk not in self.block_id_map for blk in rt): continue
            b = next((d for d in self.inst.direct_bundles if (d.orig, d.dest, d.commodity) == bkey), None)
            if b:
                if len(rt) != 1 or rt[0][0] != b.orig or rt[0][1] != b.dest: continue
                _emit(b, str(self.block_id_map[rt[0]]))

        if self.verbose: print("  [Exporter] Generating JSON payloads...")
        output = {
            "inputs": self._build_inputs(),
            "outputs": {
                "1 Block Design": blocks_json,
                "2 Blocking Sequence": seqs_json,
                "3 Block Route": routes_json,
            }
        }

        out_path = self.out_dir / filename
        if self.verbose: print("  [Exporter] Writing JSON file to disk...")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        if self.verbose: print("  [Exporter] File write complete.")

        served_vol = sum(float(r["volume"]) for r in seqs_json)
        total_vol = sum(b.volume for b in self.inst.classification_bundles) + sum(b.volume for b in self.inst.direct_bundles)
        
        print(f"\n[PHASE 4] JSON ASSEMBLY & EXPORT")
        print("-" * 60)
        print(f"  Target File:        {out_path.name}")
        print(f"  Final Block Count:  {len(final_blocks)}")
        print(f"  Sequence Records:   {len(seqs_json)}")
        print(f"  Final Served Flow:  {served_vol:,.0f} / {total_vol:,.0f} ({(served_vol/total_vol)*100:.1f}%)")
        print("-" * 60)

        if self.validate: self._run_validator(out_path)
        return str(out_path)

    def _run_validator(self, json_path: Path) -> None:
        if not self.validator_path.exists():
            print(f"  [Validate] Validator not found at {self.validator_path}")
            return
            
        cmd = [sys.executable, str(self.validator_path), str(json_path)]
        if self.od_matrix_path.exists():
            cmd += ["--od-matrix", str(self.od_matrix_path)]
            
        print(f"  [Validate] Triggering fast_validator_v2_0.py...")
        try:
            # Run without text=True to get raw bytes, then decode safely
            result = subprocess.run(cmd, capture_output=True, timeout=1800)
            
            # Safely decode ignoring unprintable characters (like the multiplication sign that crashes Windows console)
            stdout_safe = result.stdout.decode('utf-8', 'ignore')
            print(stdout_safe)
            
            if result.stderr:
                stderr_safe = result.stderr.decode('utf-8', 'ignore')
                print("STDERR:", stderr_safe)
        except Exception as e:
            print(f"  [Validate] Execution Error: {e}")

def export_solution(inst: Instance, net: ServiceNetwork, block_routes: Dict[BlockKey, PathDict],
                    stranded_commodities: List[CommodityKey], out_dir: str = ".",
                    scoring_root: str = "scoring", validate: bool = True) -> str:
    exporter = SolutionExporter(inst, net, block_routes, stranded_commodities, out_dir, scoring_root, validate)
    return exporter.export(f"solution_result_{inst.layer}_{scale_tag(inst.multiplier)}.json")

    print(f"Exported to {out_file}")