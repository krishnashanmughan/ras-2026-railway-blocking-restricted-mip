"""
ServiceNetwork: the in-memory container for the current set of open blocks and
commodity routes, shared by the ZBB/Benders solve scripts, PhysicalRouter,
and the exporter. Blocks are routed on the open service graph via Dijkstra
(route_all) or rebuilt from an already-decided set of routes without
re-routing (recompute_from_routes).
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .config import is_classification
from .data_loader import Instance, SuperDemand

CIRCUITOUS_RATIO_MAX = 1.3
BlockKey = Tuple[str, str, str]
CommodityKey = Tuple[str, str, str]
Bkey = Tuple[str, str, str]


@dataclass
class BlockState:
    orig: str
    dest: str
    commodity: str
    dist: float
    crosses_ic: bool
    c4_floor: float
    volume: float = 0.0


class ServiceNetwork:
    def __init__(self, inst: Instance):
        self.inst = inst
        self.yard_info = inst.yard_info
        self.ic_cost = float(inst.settings.get("interchange_cost", 100.0))
        self.fixed_cost = float(inst.settings.get("block_fixed_cost", 2500.0))
        self.M = float(inst.settings.get("stress_penalty_M", 5.0))

        # Core state
        self.open_blocks_obj: Dict[Bkey, BlockState] = {}
        self.routes: Dict[CommodityKey, List[BlockKey]] = {}
        self.stranded: Set[Bkey] = set()
        self.c4_toll: Dict[Bkey, float] = defaultdict(float)

        # API state for exporter
        self.open_blocks: Dict[BlockKey, float] = defaultdict(float)
        self.yard_loads: Dict[str, float] = defaultdict(float)
        self.outbound_blocks: Dict[str, Set[BlockKey]] = defaultdict(set)
        self.blocks_by_commodity: Dict[str, Set[BlockKey]] = defaultdict(set)
        self.block_to_routes: Dict[BlockKey, Set[CommodityKey]] = defaultdict(set)
        self.classification_bundles = inst.classification_bundles
        self.direct_bundles = inst.direct_bundles
        self.total_system_volume = sum(b.volume for b in self.classification_bundles + self.direct_bundles)

        # Shadow metrics for Macro Loops
        self.shadow_yard_pressure: Dict[str, float] = defaultdict(float)
        self.c4_starvation: Dict[str, float] = defaultdict(float)

    # -- block creation ----------------------------------------------------
    def _ensure_block(self, u: str, v: str, comm: str) -> BlockState:
        key = (u, v, comm)
        blk = self.open_blocks_obj.get(key)
        if blk is None:
            dist = self.inst.od_dist_lookup.get(u, {}).get(v, 1e12) if hasattr(self.inst, 'od_dist_lookup') else self.inst.dist_lookup.get(u, {}).get(v, 1e12)
            blk = BlockState(
                orig=u, dest=v, commodity=comm,
                dist=dist,
                crosses_ic=self.inst.block_crosses_class_i(u, v) if hasattr(self.inst, 'block_crosses_class_i') else False,
                c4_floor=self.inst.block_min_volume(u, v),
            )
            self.open_blocks_obj[key] = blk
        return blk

    # -- routing -----------------------------------------------------------
    def _commodity_predecessors(self, origins_by_comm):
        """Build per-commodity (nodes, nidx, predecessors) on the OPEN service graph
        using true-cost weights: dist + handling(v) + ic_surcharge.
        Dijkstra is restricted to the origin yards that actually carry demand
        (scipy indices=), which is the single biggest speedup vs all-pairs."""
        by_comm_edges: Dict[str, list] = defaultdict(list)
        nodes_set = set()
        for (u, v, comm), blk in self.open_blocks_obj.items():
            hc = self.yard_info[v].handling_cost if v in self.yard_info else 0.0

            # Phase 1 Dual Integration: naturally price congestion
            v_idx = self.inst.yard_to_idx.get(v, -1)
            nu_toll = self.nu[v_idx] if v_idx >= 0 and hasattr(self, 'nu') else 0.0
            u_idx = self.inst.yard_to_idx.get(u, -1)
            mu_toll = self.mu[u_idx] if u_idx >= 0 and hasattr(self, 'mu') else 0.0

            w = blk.dist + hc + (self.ic_cost if blk.crosses_ic else 0.0)
            w += nu_toll + mu_toll  # Integrate Lagrangian duals
            w += self.c4_toll.get((u, v, comm), 0.0)   # penalize thin arcs
            by_comm_edges[comm].append((u, v, w))
            nodes_set.add(u); nodes_set.add(v)
        nodes = sorted(nodes_set)
        nidx = {nn: i for i, nn in enumerate(nodes)}
        n = len(nodes)
        out = {}
        for comm, elist in by_comm_edges.items():
            origins = [o for o in origins_by_comm.get(comm, ()) if o in nidx]
            if not origins:
                continue
            r = [nidx[u] for u, v, w in elist]
            c = [nidx[v] for u, v, w in elist]
            d = [w for u, v, w in elist]
            mat = csr_matrix((d, (r, c)), shape=(n, n))
            src_idx = [nidx[o] for o in origins]
            _dist, pred = dijkstra(mat, directed=True, indices=src_idx,
                                   return_predecessors=True)
            row_of = {o: i for i, o in enumerate(origins)}
            out[comm] = (nodes, nidx, pred, row_of)
        return out

    def route_all(self, bundles: List[SuperDemand]) -> None:
        """Re-route every classification bundle on the current open graph and
        rebuild all volumes / loads / stranded set / cost from scratch."""
        for blk in self.open_blocks_obj.values():
            blk.volume = 0.0
        self.routes.clear()
        self.stranded.clear()
        self.yard_loads = defaultdict(float)

        origins_by_comm: Dict[str, set] = defaultdict(set)
        for b in bundles:
            origins_by_comm[b.commodity].add(b.orig)
        pre = self._commodity_predecessors(origins_by_comm)

        for b in bundles:
            bkey = (b.orig, b.dest, b.commodity)
            info = pre.get(b.commodity)
            path = self._reconstruct(info, b.orig, b.dest) if info else None
            if not path or len(path) < 2:
                self.routes[bkey] = []
                self.stranded.add(bkey)
                continue

            bpath = [(path[i], path[i + 1], b.commodity) for i in range(len(path) - 1)]

            # --- NEW: STRICT C6 PRE-FILTER ---
            total_dist = sum(self.open_blocks_obj[blk].dist for blk in bpath)
            if total_dist > b.od_distance * 1.3 + 1e-4:
                self.routes[bkey] = []
                self.stranded.add(bkey)
                continue
            # ---------------------------------

            self.routes[bkey] = bpath
            for (u, v, comm) in bpath:
                self.open_blocks_obj[(u, v, comm)].volume += b.volume
            for iy in path[1:-1]:
                self.yard_loads[iy] += b.volume
        self._populate_api_state()

    def _populate_api_state(self):
        """Populates open_blocks, outbound_blocks, blocks_by_commodity, block_to_routes"""
        self.open_blocks.clear()
        self.outbound_blocks.clear()
        self.blocks_by_commodity.clear()
        self.block_to_routes.clear()
        for bkey, rt in self.routes.items():
            if not rt: continue
            for blk in rt:
                self._ensure_block(blk[0], blk[1], blk[2])
                self.outbound_blocks[blk[0]].add(blk)
                self.blocks_by_commodity[blk[2]].add(blk)
                self.block_to_routes[blk].add(bkey)
        for blk, state in self.open_blocks_obj.items():
            if state.volume > 0:
                self.open_blocks[blk] = state.volume

    def recompute_from_routes(self, bundles: List[SuperDemand]) -> None:
        """Rebuild block volumes / yard loads / cost from the CURRENT net.routes
        WITHOUT re-routing (used by the monotonic no-reroute finalize)."""
        bmap = {(b.orig, b.dest, b.commodity): b for b in bundles}
        for blk in self.open_blocks_obj.values():
            blk.volume = 0.0
        self.yard_loads = defaultdict(float)
        for bkey, rt in self.routes.items():
            if not rt:
                continue
            b = bmap.get(bkey)
            if b is None:
                continue
            nodes = [rt[0][0]] + [e[1] for e in rt]
            for (u, v, comm) in rt:
                if (u, v, comm) in self.open_blocks_obj:
                    self.open_blocks_obj[(u, v, comm)].volume += b.volume
            for iy in nodes[1:-1]:
                self.yard_loads[iy] += b.volume
        for k in [k for k, blk in self.open_blocks_obj.items() if blk.volume <= 0]:
            self.open_blocks_obj.pop(k, None)
        self._populate_api_state()

    def _recompute_loads(self) -> None:
        """Alias for recompute_from_routes for API compatibility with physical_router."""
        self.recompute_from_routes(self.inst.classification_bundles + self.inst.direct_bundles)

    @staticmethod
    def _reconstruct(info, u, v):
        nodes, nidx, pred, row_of = info
        if u not in row_of or v not in nidx:
            return None
        r, iu, iv = row_of[u], nidx[u], nidx[v]
        if pred[r, iv] < 0:
            return None
        p, cur = [], iv
        while cur != iu:
            p.append(nodes[cur]); cur = pred[r, cur]
            if cur < 0:
                return None
        p.append(nodes[iu])
        return p[::-1]
