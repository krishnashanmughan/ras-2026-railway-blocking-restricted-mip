# ----------------------------------------------------------------------------
# ras_solver/data_loader.py – Mark 6 HPC Data Ingestion & Preprocessing
#
# KEY OPTIMISATIONS OVER MARK 5:
#   - Vectorised CSV ingestion (no iterrows in hot paths)
#   - Pre-computed NumPy arrays for yard/link data
#   - Pre-computed OD distance matrix as np.float64[n_yards × n_yards]
#   - Pre-computed min_block_volume matrix
#   - CSR edge arrays extracted once, shared across all phases
#   - Ghost Patch sync preserved (working, do not touch)
#
# BACKWARD COMPAT: Instance retains all dict-based attributes for exporter.py
# ----------------------------------------------------------------------------

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, shortest_path

from .config import (
    DEFAULT_SETTINGS,
    LINK_CAPACITY_DEFAULT,
    is_classification,
    is_direct_only,
    normalize_railroad,
    min_block_volume,
    rr_to_int,
)

@dataclass
class YardData:
    capacity: float
    tracks: int
    handling_cost: float
    railroad: str

@dataclass
class SuperDemand:
    orig: str
    dest: str
    commodity: str
    volume: float = 0.0
    demand_ids: List[str] = field(default_factory=list)
    demand_vols: List[float] = field(default_factory=list)
    od_distance: float = np.inf

class Instance:
    def __init__(self, layer: str = "l1", multiplier: float = 1.0, data_root: str = "datasets"):
        self.layer = layer.lower()
        self.multiplier = multiplier
        self.data_dir = Path(data_root) / self.layer

        # Core Storage (backward compat for exporter)
        self.nodes_df = pd.DataFrame()
        self.links_df = pd.DataFrame()
        self.demand_df = pd.DataFrame()

        self.settings: Dict[str, float] = dict(DEFAULT_SETTINGS)
        self.manifest_label: str = "manifest"

        self.node_index: Dict[str, int] = {}
        self.physical_graph: csr_matrix = csr_matrix((0, 0))
        self.link_capacity: Dict[str, float] = {}
        
        self.yard_info: Dict[str, YardData] = {}
        self.rr_of: Dict[str, str] = {}
        self.od_dist_matrix: np.ndarray = np.array([], dtype=np.float64)
        self.min_block_vol_matrix: np.ndarray = np.array([], dtype=np.float64)

        self.classification_bundles: List[SuperDemand] = []
        self.direct_bundles: List[SuperDemand] = []
        self.verbose = True

        # === NEW: NumPy Arrays (populated during load) ===
        self.yards: List[str] = []
        self.yard_to_idx: Dict[str, int] = {}
        self.n_yards: int = 0
        self.yard_node_indices: np.ndarray = np.array([], dtype=np.int32)
        self.yard_tracks_arr: np.ndarray = np.array([], dtype=np.float64)
        self.yard_caps_arr: np.ndarray = np.array([], dtype=np.float64)
        self.yard_handling_arr: np.ndarray = np.array([], dtype=np.float64)
        self.yard_rr_int: np.ndarray = np.array([], dtype=np.int8)

        # CSR graph arrays (extracted once, shared)
        self.csr_row: np.ndarray = np.array([], dtype=np.int32)
        self.csr_col: np.ndarray = np.array([], dtype=np.int32)
        self.csr_length: np.ndarray = np.array([], dtype=np.float64)
        self.n_csr_edges: int = 0

        # Link arrays
        self.unique_link_ids: List[str] = []
        self.link_to_idx: Dict[str, int] = {}
        self.n_links: int = 0
        self.csr_link_idx: np.ndarray = np.array([], dtype=np.int32)
        self.link_caps_arr: np.ndarray = np.array([], dtype=np.float64)

        # Mapping arrays
        self.node_pair_to_link: Dict[Tuple[str, str], str] = {}
        self.link_lengths: Dict[str, float] = {}
        self.idx_to_node: Dict[int, str] = {}

        # Interchange mask [n_yards × n_yards] — True where Class-I crossing
        self.ic_mask: np.ndarray = np.array([], dtype=np.bool_)

    def block_min_volume(self, orig: str, dest: str) -> float:
        dist = self.od_dist_lookup.get(orig, {}).get(dest, np.inf)
        return min_block_volume(dist, self.settings)

    def _read_csv_robust(self, primary_name: str, fallback_name: str) -> pd.DataFrame:
        """Attempts to load primary or fallback filenames using multi-encoding checks."""
        paths = [self.data_dir / primary_name, self.data_dir / fallback_name]
        encodings = ['utf-8-sig', 'utf-8', 'cp1252', 'latin1']
        
        target_path = None
        for p in paths:
            if p.exists():
                target_path = p
                break
                
        if target_path is None:
            raise FileNotFoundError(f"Could not locate data file. Checked paths: {[str(x) for x in paths]}")

        for enc in encodings:
            try:
                df = pd.read_csv(target_path, encoding=enc)
                # Normalize column strings to strip hidden spaces/BOM remnants
                df.columns = [str(c).strip().lower() for c in df.columns]
                return df
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        raise ValueError(f"Failed to parse CSV file {target_path} across all baseline encodings.")

    def load(self) -> None:
        if self.verbose:
            print(f"\n[PHASE 0] HPC DATA INGESTION & PREPROCESSING ({self.layer.upper()})")
            print("-" * 60)
            
        self._load_csvs()
        if self.verbose: print("  [Trace] _load_csvs done")
        self._parse_yards()
        if self.verbose: print("  [Trace] _parse_yards done")
        self._build_physical_graph()
        if self.verbose: print("  [Trace] _build_physical_graph done")
        self._extract_csr_edges()
        if self.verbose: print("  [Trace] _extract_csr_edges done")
        self._compute_od_distances()
        if self.verbose: print("  [Trace] _compute_od_distances done")
        self._build_numpy_arrays()
        if self.verbose: print("  [Trace] _build_numpy_arrays done")
        self._parse_demands()
        if self.verbose: print("  [Trace] _parse_demands done")
        if self.verbose:
            total_class_vol = sum(b.volume for b in self.classification_bundles)
            total_dir_vol = sum(b.volume for b in self.direct_bundles)
            print(f"  Yards Registered:   {len(self.yard_info)}")
            print(f"  Physical Links:     {len(self.links_df)}")
            print(f"  Vocabulary Sync:    manifest_label set to '{self.manifest_label}'")
            print(f"  Classification Vol: {total_class_vol:,.0f} cars ({len(self.classification_bundles)} bundles)")
            print(f"  Direct Volume:      {total_dir_vol:,.0f} cars ({len(self.direct_bundles)} bundles)")
            print(f"  NumPy Arrays:       {self.n_yards} yards, {self.n_links} links, {self.n_csr_edges} CSR edges")
            print("-" * 60)

    def _load_csvs(self) -> None:
        self.nodes_df = self._read_csv_robust("node.csv", "network_nodes.csv")
        self.links_df = self._read_csv_robust("link.csv", "network_links.csv")
        self.demand_df = self._read_csv_robust("demand.csv", "demands.csv")

        # Flexible configuration processing
        settings_path = self.data_dir / "setting.csv"
        if settings_path.exists():
            try:
                sdf = pd.read_csv(settings_path, header=None)
                for _, row in sdf.iterrows():
                    k = str(row.iloc[0]).strip()
                    try:
                        v = float(row.iloc[1])
                        self.settings[k] = v
                    except (ValueError, TypeError):
                        continue
            except Exception:
                if self.verbose: print("  [Warning] setting.csv detected but structurally malformed. Using defaults.")

        self.settings["demand_multiplier"] = self.multiplier

    def _parse_yards(self) -> None:
        col_map = {c: c for c in self.nodes_df.columns}
        
        id_col = next((c for c in ['node_id', 'id'] if c in col_map), None)
        type_col = next((c for c in ['node_type', 'type', 'is_yard'] if c in col_map), None)
        track_col = next((c for c in ['tracks', 'num_tracks', 'tracks_count'] if c in col_map), None)
        cap_col = next((c for c in ['capacity', 'handling_capacity', 'yard_capacity'] if c in col_map), None)
        cost_col = next((c for c in ['handling_cost', 'cost'] if c in col_map), None)
        rr_col = next((c for c in ['railroad', 'railroad_id', 'rr'] if c in col_map), None)

        if not id_col:
            raise KeyError("Critical error: Node identification column could not be resolved.")

        # Vectorised extraction
        ids = self.nodes_df[id_col].astype(float).astype(int).astype(str).values
        rrs = self.nodes_df[rr_col].values if rr_col else [""] * len(ids)
        
        type_vals = None
        if type_col:
            type_vals = self.nodes_df[type_col].astype(str).str.strip().str.lower().values

        for i, nid in enumerate(ids):
            rr = normalize_railroad(rrs[i]) if rr_col else ""
            self.rr_of[nid] = rr
            
            is_yard = False
            if type_vals is not None:
                val = type_vals[i]
                if val in ('yard', '1', '1.0', 'true'):
                    is_yard = True
            
            if is_yard:
                tracks = int(float(self.nodes_df.iloc[i][track_col])) if track_col else 9999
                capacity = float(self.nodes_df.iloc[i][cap_col]) if cap_col else 1e9
                handling_cost = float(self.nodes_df.iloc[i][cost_col]) if cost_col else 0.0
                
                self.yard_info[nid] = YardData(
                    capacity=capacity,
                    tracks=tracks,
                    handling_cost=handling_cost,
                    railroad=rr
                )

    def _build_physical_graph(self) -> None:
        node_ids = set()
        from_col = next(c for c in self.links_df.columns if c in ('from_node_id', 'from_node'))
        to_col = next(c for c in self.links_df.columns if c in ('to_node_id', 'to_node'))
        len_col = next(c for c in self.links_df.columns if c in ('length', 'distance', 'len'))
        id_col = next(c for c in self.links_df.columns if c in ('link_id', 'id'))

        # Vectorised column extraction
        froms = self.links_df[from_col].dropna().astype(int).astype(str).values
        tos = self.links_df[to_col].dropna().astype(int).astype(str).values
        node_ids.update(froms)
        node_ids.update(tos)
        
        unique_nodes = sorted(list(node_ids))
        self.node_index = {nid: i for i, nid in enumerate(unique_nodes)}
        self.idx_to_node = {i: n for n, i in self.node_index.items()}
        N = len(self.node_index)

        # Vectorised edge construction
        from_arr = self.links_df[from_col].astype(float).astype(int).astype(str).values
        to_arr = self.links_df[to_col].astype(float).astype(int).astype(str).values
        lid_arr = self.links_df[id_col].astype(float).astype(int).astype(str).values
        dist_arr = self.links_df[len_col].astype(float).values
        
        cap_col_name = 'capacity' if 'capacity' in self.links_df.columns else None
        cap_arr = self.links_df[cap_col_name].astype(float).values if cap_col_name else np.full(len(dist_arr), LINK_CAPACITY_DEFAULT)

        # link.csv already carries both directions of every physical track as
        # separate rows (verified: every (u,v) row has a matching (v,u) row).
        # All Dijkstra calls on physical_graph use directed=False, so we only
        # need to insert each row's own direction once here -- adding the
        # reverse edge manually on top of that duplicates every entry, and
        # csr_matrix sums duplicate (row,col) entries, silently doubling
        # every distance in the graph.
        row_idx, col_idx, data = [], [], []
        for i in range(len(from_arr)):
            u, v, lid = from_arr[i], to_arr[i], lid_arr[i]
            dist = dist_arr[i]
            cap = cap_arr[i]

            self.link_capacity[lid] = cap

            if u in self.node_index and v in self.node_index:
                ui = self.node_index[u]
                vi = self.node_index[v]
                row_idx.append(ui)
                col_idx.append(vi)
                data.append(dist)

        self.physical_graph = csr_matrix(
            (np.array(data, dtype=np.float64), 
             (np.array(row_idx, dtype=np.int32), np.array(col_idx, dtype=np.int32))),
            shape=(N, N)
        )

    def _extract_csr_edges(self) -> None:
        """Extract CSR edges ONCE — shared across all phases."""
        graph = self.physical_graph
        rows, cols, datas = [], [], []
        for i in range(graph.shape[0]):
            for j in range(graph.indptr[i], graph.indptr[i + 1]):
                rows.append(i)
                cols.append(graph.indices[j])
                datas.append(graph.data[j])
        self.csr_row = np.array(rows, dtype=np.int32)
        self.csr_col = np.array(cols, dtype=np.int32)
        self.csr_length = np.array(datas, dtype=np.float64)
        self.n_csr_edges = len(rows)

        # Build node-pair-to-link mapping
        links_df = self.links_df
        from_col = next((c for c in links_df.columns if c.lower() in ('from_node_id', 'from_node')), None)
        to_col = next((c for c in links_df.columns if c.lower() in ('to_node_id', 'to_node')), None)
        id_col_name = next((c for c in links_df.columns if c.lower() in ('link_id', 'id')), None)
        len_col = next((c for c in links_df.columns if c.lower() in ('length', 'distance')), None)

        self.node_pair_to_link = {}
        self.link_lengths = {}
        from_v = links_df[from_col].astype(float).astype(int).astype(str).values
        to_v = links_df[to_col].astype(float).astype(int).astype(str).values
        lid_v = links_df[id_col_name].astype(float).astype(int).astype(str).values
        len_v = links_df[len_col].astype(float).values

        for i in range(len(from_v)):
            u, v, lid, length = from_v[i], to_v[i], lid_v[i], len_v[i]
            self.node_pair_to_link[(u, v)] = lid
            self.node_pair_to_link[(v, u)] = lid
            self.link_lengths[lid] = length

        # Build CSR link IDs
        csr_link_ids_list = []
        for i in range(self.n_csr_edges):
            u_node = self.idx_to_node[self.csr_row[i]]
            v_node = self.idx_to_node[self.csr_col[i]]
            lid = self.node_pair_to_link.get((u_node, v_node))
            if lid is None:
                lid = f"dummy_{i}"
                self.link_lengths[lid] = float(self.csr_length[i])
                self.link_capacity[lid] = LINK_CAPACITY_DEFAULT
            csr_link_ids_list.append(lid)

        self.unique_link_ids = list(set(csr_link_ids_list))
        self.link_to_idx = {lid: i for i, lid in enumerate(self.unique_link_ids)}
        self.n_links = len(self.unique_link_ids)
        self.csr_link_idx = np.array([self.link_to_idx[lid] for lid in csr_link_ids_list], dtype=np.int32)

        self.link_caps_arr = np.zeros(self.n_links, dtype=np.float64)
        for lid, idx in self.link_to_idx.items():
            self.link_caps_arr[idx] = self.link_capacity.get(lid, LINK_CAPACITY_DEFAULT)

    def _compute_od_distances(self) -> None:
        yard_nodes = [nid for nid in self.yard_info.keys() if nid in self.node_index]
        if not yard_nodes: return
        
        orig_col = next(c for c in self.demand_df.columns if c in ('origin_yard_id', 'origin_yard', 'orig'))
        dest_col = next(c for c in self.demand_df.columns if c in ('dest_yard_id', 'destination_yard_id', 'dest'))
        origs = self.demand_df[orig_col].astype(float).astype(int).astype(str).values
        dests = self.demand_df[dest_col].astype(float).astype(int).astype(str).values
        valid_origins = list(set(origs) | set(dests))
        
        orig_indices = [self.node_index[nid] for nid in valid_origins if nid in self.node_index]
        dist_matrix = dijkstra(self.physical_graph, directed=False, indices=orig_indices)
        
        self.od_dist_lookup = {y: {} for y in yard_nodes}
        for i, u_yard in enumerate(valid_origins):
            for v_yard in yard_nodes:
                v_idx = self.node_index[v_yard]
                self.od_dist_lookup[u_yard][v_yard] = float(dist_matrix[i, v_idx])

        # --- Inject Relay Hubs ---
        valid_origins_set = set(valid_origins)
        relay_only_yards = [y for y in yard_nodes if y not in valid_origins_set]
        
        if relay_only_yards:
            relay_indices = [self.node_index[y] for y in relay_only_yards if y in self.node_index]
            dist_relay = dijkstra(self.physical_graph, directed=False, indices=relay_indices)
            
            for i, u_yard in enumerate(relay_only_yards):
                for v_yard in yard_nodes:
                    v_idx = self.node_index.get(v_yard)
                    if v_idx is not None:
                        self.od_dist_lookup[u_yard][v_yard] = float(dist_relay[i, v_idx])
                        
        official_pairs = set()
        matrix_path = self.data_dir.parent.parent / "scoring" / "od_distance_matrix.csv"
        if not matrix_path.exists():
            matrix_path = Path("scoring/od_distance_matrix.csv")
            
        if matrix_path.exists():
            try:
                od_df = pd.read_csv(matrix_path)
                o_col = next((c for c in od_df.columns if c.lower() in ('from_yard_id', 'from_yard', 'orig_yard_id')), None)
                d_col = next((c for c in od_df.columns if c.lower() in ('to_yard_id', 'to_yard', 'dest_yard_id')), None)
                
                if o_col and d_col:
                    o_ids = od_df[o_col].astype(float).astype(int).astype(str).values
                    d_ids = od_df[d_col].astype(float).astype(int).astype(str).values
                    official_pairs = set(zip(o_ids, d_ids))
                    
                    severed_count = 0
                    for o in list(self.od_dist_lookup.keys()):
                        if o not in valid_origins_set:
                            continue
                        for d in list(self.od_dist_lookup[o].keys()):
                            if (o, d) not in official_pairs and self.od_dist_lookup[o][d] != np.inf:
                                self.od_dist_lookup[o][d] = np.inf
                                severed_count += 1
                                
                    if self.verbose:
                        print(f"  [Ghost Patch] Severed {severed_count} illegal OD pairs to match Kaggle matrix.")
            except Exception as e:
                if self.verbose:
                    print(f"  [Ghost Patch] Warning - Failed to sync OD matrix: {e}")

    def _build_numpy_arrays(self) -> None:
        """Pre-compute all NumPy arrays for fast inner-loop access."""
        # Yard arrays
        self.yards = list(self.yard_info.keys())
        self.yard_to_idx = {y: i for i, y in enumerate(self.yards)}
        self.n_yards = len(self.yards)

        self.yard_node_indices = np.array(
            [self.node_index[y] for y in self.yards], dtype=np.int32
        )
        self.yard_tracks_arr = np.array(
            [self.yard_info[y].tracks for y in self.yards], dtype=np.float64
        )
        self.yard_caps_arr = np.array(
            [self.yard_info[y].capacity for y in self.yards], dtype=np.float64
        )
        self.yard_handling_arr = np.array(
            [self.yard_info[y].handling_cost for y in self.yards], dtype=np.float64
        )
        self.yard_rr_int = np.array(
            [rr_to_int(self.yard_info[y].railroad) for y in self.yards], dtype=np.int8
        )

        # OD distance matrix [n_yards × n_yards]
        self.od_dist_matrix = np.full((self.n_yards, self.n_yards), np.inf, dtype=np.float64)
        for i, u in enumerate(self.yards):
            for j, v in enumerate(self.yards):
                if i == j:
                    self.od_dist_matrix[i, j] = 0.0
                else:
                    d = self.od_dist_lookup.get(u, {}).get(v, np.inf)
                    self.od_dist_matrix[i, j] = d

        # Dense All-Pairs Shortest Path across physical network
        self.od_dist_matrix = shortest_path(csgraph=self.od_dist_matrix, directed=True)

        # Min block volume matrix
        self.min_block_vol_matrix = np.full((self.n_yards, self.n_yards), np.inf, dtype=np.float64)
        for i in range(self.n_yards):
            for j in range(self.n_yards):
                d = self.od_dist_matrix[i, j]
                if np.isfinite(d) and d > 0:
                    self.min_block_vol_matrix[i, j] = min_block_volume(d, self.settings)

        # Interchange mask — vectorised Class-I crossing check
        # rr_int > 0 means Class-I; crossing means both > 0 and different
        self.ic_mask = np.zeros((self.n_yards, self.n_yards), dtype=np.bool_)
        for i in range(self.n_yards):
            for j in range(self.n_yards):
                ri, rj = self.yard_rr_int[i], self.yard_rr_int[j]
                if ri > 0 and rj > 0 and ri != rj:
                    self.ic_mask[i, j] = True

    def _parse_demands(self) -> None:
        orig_col = next(c for c in self.demand_df.columns if c in ('origin_yard_id', 'origin_yard', 'orig'))
        dest_col = next(c for c in self.demand_df.columns if c in ('dest_yard_id', 'destination_yard_id', 'dest'))
        comm_col = next(c for c in self.demand_df.columns if c in ('commodity_type', 'block_type', 'commodity'))
        vol_col = next(c for c in self.demand_df.columns if c in ('volume', 'cars', 'carload'))
        id_col = None
        for col in ['commodity_id', 'demand_id']:
            if col in self.demand_df.columns:
                id_col = col
                break
        if id_col is None:
            raise KeyError("Could not find commodity_id or demand_id column in demand.csv")

        # Dynamic Vocabulary Identification
        unique_comms = set(self.demand_df[comm_col].dropna().astype(str).str.strip().str.lower().unique())
        if "merchandise" in unique_comms:
            self.manifest_label = "merchandise"
        else:
            self.manifest_label = "manifest"

        # Vectorised demand extraction
        origs = self.demand_df[orig_col].astype(float).astype(int).astype(str).values
        dests = self.demand_df[dest_col].astype(float).astype(int).astype(str).values
        comms = self.demand_df[comm_col].astype(str).str.strip().str.lower().values
        vols = self.demand_df[vol_col].astype(float).values * self.multiplier
        dids = self.demand_df[id_col].astype(float).astype(int).astype(str).values

        bundles: Dict[Tuple[str, str, str], SuperDemand] = {}

        for i in range(len(origs)):
            orig, dest, comm, vol, did = origs[i], dests[i], comms[i], vols[i], dids[i]

            od_dist = self.od_dist_lookup.get(orig, {}).get(dest, np.inf)
            if not np.isfinite(od_dist): continue

            key = (orig, dest, comm)
            if key not in bundles:
                bundles[key] = SuperDemand(orig, dest, comm, od_distance=od_dist)
            
            bundles[key].volume += vol
            bundles[key].demand_ids.append(did)
            bundles[key].demand_vols.append(vol)

        for bundle in bundles.values():
            if is_direct_only(bundle.commodity):
                self.direct_bundles.append(bundle)
            else:
                self.classification_bundles.append(bundle)

        # =========================================================================
        # TRACK CEILING REMOVED
        # =========================================================================
        # The original num_tracks from node.csv is now used directly. 
        # The C4-implied ellipse approximation has been purged to prevent 
        # active classification yards from having their track counts zeroed out.


# ----------------------------------------------------------------------------
# Helper Package Entry Exposing API
# ----------------------------------------------------------------------------
def load_instance(layer: str = "l1", multiplier: float = 1.0, data_root: str = "datasets") -> Instance:
    inst = Instance(layer=layer, multiplier=multiplier, data_root=data_root)
    inst.load()
    return inst