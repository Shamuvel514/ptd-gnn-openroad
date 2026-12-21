"""PA/RC DRC Mitigating Region Extraction, Perturbation Graph, and Joint Bayesian Optimization.

Implements Paper 2 (Kim et al., ISPD '24) Sec. 5.1-5.3 and improves PA-2/RC-2 with:
1. Joint PA + RC + Timing-Criticality + HPWL objective in Bayesian Optimization.
2. Exact Matérn-5/2 Gaussian Process + Expected Improvement solver in NumPy/SciPy.
3. Proportional multi-layer OpenROAD global routing region adjustment generator (RC-2+).
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

try:
    from scipy.linalg import cho_factor, cho_solve
    from scipy.stats import norm
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

from .config import OptimizationConfig


@dataclass
class RowPlacementData:
    row_id: int
    y_um: float
    x_start_um: float
    site_width_um: float
    cell_names: List[str]
    cell_widths_sites: List[int]
    cell_x_sites: List[int]       # Current legalized site offset from x_start_um
    fixed_mask: List[bool]        # True for CTS / macro / don't-touch cells
    cell_crit_weights: List[float]  # [0, 1] timing criticality weight per cell
    cell_fanout_x_um: List[float]   # Mean connected-net centroid X for HPWL delta proxy
    w_init: List[int]             # Initial whitespace slots [w_1..w_K] in sites


@dataclass
class MitigatingRegion:
    region_id: int
    kind: str  # "PA" or "RC"
    gcells: List[Tuple[int, int]]  # (gy, gx)
    rows: List[int]                # gcell row indices
    max_prob: float
    mean_prob: float
    bbox_um: Tuple[float, float, float, float]  # (llx, lly, urx, ury)


@dataclass
class RCAdjustmentBox:
    llx: float
    lly: float
    urx: float
    ury: float
    layer: str
    adjustment: float  # OpenROAD [0.0, 1.0] fraction of capacity reduction


def extract_mitigating_regions(
    prob_map: np.ndarray,
    kind: str,
    gcell_size_um: float,
    threshold: float = 0.5,
    n_expand: int = 5,
    origin_xy_um: Tuple[float, float] = (0.0, 0.0),
) -> List[MitigatingRegion]:
    """Extract DRC violation mitigating regions (Paper 2 Sec. 5.1, Steps 1.1 & 1.2).

    Step 1.1: Seed mask with gcells >= threshold, then expand row-by-row by choosing
              the horizontally adjacent neighbor with higher predicted probability.
    Step 1.2: Repeat expansion n_expand times (5 for PA, 0 for RC), then cluster.
    """
    h, w = prob_map.shape
    mask = prob_map >= threshold

    # Step 1.1 + 1.2: Row-by-row horizontal directional expansion
    for _ in range(max(1, n_expand + 1) if mask.any() else 0):
        new_mask = mask.copy()
        for r in range(h):
            cols = np.where(mask[r])[0]
            if cols.size == 0:
                continue
            # Identify contiguous horizontal segments in row r
            splits = np.where(np.diff(cols) > 1)[0] + 1
            segments = np.split(cols, splits)
            for seg in segments:
                left_c = seg[0] - 1
                right_c = seg[-1] + 1
                left_p = prob_map[r, left_c] if left_c >= 0 else -1.0
                right_p = prob_map[r, right_c] if right_c < w else -1.0
                if left_p < 0 and right_p < 0:
                    continue
                if left_p >= right_p and left_c >= 0:
                    new_mask[r, left_c] = True
                elif right_c < w:
                    new_mask[r, right_c] = True
        mask = new_mask

    # Connected component labeling (4-connectivity)
    visited = np.zeros_like(mask, dtype=bool)
    regions: List[MitigatingRegion] = []
    ox, oy = origin_xy_um
    rid = 0

    for r in range(h):
        for c in range(w):
            if not mask[r, c] or visited[r, c]:
                continue
            q = deque([(r, c)])
            visited[r, c] = True
            comp: List[Tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))

            ys = [pt[0] for pt in comp]
            xs = [pt[1] for pt in comp]
            probs = [float(prob_map[py, px]) for py, px in comp]
            bbox = (
                ox + min(xs) * gcell_size_um,
                oy + min(ys) * gcell_size_um,
                ox + (max(xs) + 1) * gcell_size_um,
                oy + (max(ys) + 1) * gcell_size_um,
            )
            regions.append(
                MitigatingRegion(
                    region_id=rid,
                    kind=kind,
                    gcells=comp,
                    rows=sorted(set(ys)),
                    max_prob=max(probs),
                    mean_prob=float(np.mean(probs)),
                    bbox_um=bbox,
                )
            )
            rid += 1

    return regions


def build_perturbation_graph_encodings(
    w_init: Sequence[int],
    fixed_right_cell: Sequence[bool],
    delta_disp: int = 5,
    w_max: int = 4,
    max_paths: int = 256,
) -> List[List[int]]:
    """Construct Perturbation Graph G(V, E) and enumerate valid whitespace vectors.

    Implements Paper 2 Sec. 5.2.1 (Eqs. 5-6 and Steps A, B, C):
      alpha_w(v_k^j) = sum_{i=1..k} w_i - k * W_min + j
    """
    k_slots = len(w_init)
    if k_slots == 0:
        return []
    w_tot = int(sum(w_init))
    c_tot = k_slots - 1
    w_min = w_tot // (c_tot + 1)
    effective_w_max = max(w_max, max(w_init), w_min)

    # Compute node weights alpha_w(v_k^j) for layers k = 0..K
    # Layer 0 has single node j=0 with alpha = 0
    prefix_sum = np.cumsum([0] + list(w_init))
    nodes: List[Dict[int, int]] = [{0: 0}]  # layer -> {j: alpha}

    for k in range(1, k_slots + 1):
        # Step A: if cell on right of w_k is fixed, or k == K, only allow j = 0
        is_fixed = (k == k_slots) or (k - 1 < len(fixed_right_cell) and fixed_right_cell[k - 1])
        j_range = [0] if is_fixed else list(range(-delta_disp, delta_disp + 1))
        layer_nodes: Dict[int, int] = {}
        max_alpha = k * (effective_w_max - w_min)
        for j in j_range:
            alpha = int(prefix_sum[k] - k * w_min + j)
            # Step B (node feasibility): 0 <= alpha <= k * (W_max - W_min)
            if 0 <= alpha <= max_alpha:
                layer_nodes[j] = alpha
        if not layer_nodes:
            # Always keep original displacement j=0 as safety fallback
            layer_nodes[0] = int(prefix_sum[k] - k * w_min)
        nodes.append(layer_nodes)

    # Step B (edges): connect v_k^j -> v_{k+1}^{j'} iff 0 <= alpha' - alpha <= (W_max - W_min)
    diff_limit = effective_w_max - w_min
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    rev_adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for k in range(k_slots):
        for j, alpha in nodes[k].items():
            u = (k, j)
            for j2, alpha2 in nodes[k + 1].items():
                delta = alpha2 - alpha
                if 0 <= delta <= diff_limit:
                    v = (k + 1, j2)
                    adj.setdefault(u, []).append(v)
                    rev_adj.setdefault(v, []).append(u)

    # Step C: prune nodes unreachable from target (K, 0)
    target = (k_slots, 0)
    if 0 not in nodes[k_slots]:
        return [list(w_init)]
    reachable_to_end = {target}
    q = deque([target])
    while q:
        curr = q.popleft()
        for prev in rev_adj.get(curr, []):
            if prev not in reachable_to_end:
                reachable_to_end.add(prev)
                q.append(prev)

    if (0, 0) not in reachable_to_end:
        return [list(w_init)]

    # Enumerate paths (with deterministic stride pruning if paths exceed max_paths)
    encodings: List[List[int]] = []

    def dfs(u: Tuple[int, int], cur_w: List[int]) -> None:
        if len(encodings) >= max_paths:
            return
        k_idx, j_val = u
        if k_idx == k_slots:
            encodings.append(list(cur_w))
            return
        alpha_u = nodes[k_idx][j_val]
        next_nodes = [v for v in adj.get(u, []) if v in reachable_to_end]
        # Prefer j2 closest to 0 first so original & small perturbations are well-represented
        next_nodes.sort(key=lambda v: abs(v[1]))
        for v in next_nodes:
            w_next = nodes[v[0]][v[1]] - alpha_u + w_min
            cur_w.append(w_next)
            dfs(v, cur_w)
            cur_w.pop()

    dfs((0, 0), [])
    if list(w_init) not in encodings:
        encodings.insert(0, list(w_init))
    return encodings


def _matern52_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float = 1.0, sigma_f: float = 1.0) -> np.ndarray:
    sqdist = np.sum(x1 ** 2, 1).reshape(-1, 1) + np.sum(x2 ** 2, 1) - 2.0 * (x1 @ x2.T)
    dist = np.sqrt(np.maximum(sqdist, 0.0))
    scaled = np.sqrt(5.0) * dist / max(length_scale, 1e-6)
    return (sigma_f ** 2) * (1.0 + scaled + (scaled ** 2) / 3.0) * np.exp(-scaled)


class GaussianProcessBO:
    """Self-contained Matérn-5/2 Gaussian Process + Expected Improvement BO over discrete row encodings."""

    def __init__(self, xi: float = 0.01, noise: float = 1e-4):
        self.xi = xi
        self.noise = noise
        self.x_obs: List[np.ndarray] = []
        self.y_obs: List[float] = []

    def observe(self, x: np.ndarray, y: float) -> None:
        self.x_obs.append(x.astype(np.float64))
        self.y_obs.append(float(y))

    def suggest(self, candidates: np.ndarray) -> int:
        """Return index of candidate in `candidates` maximizing Expected Improvement (minimization)."""
        if len(self.x_obs) < 2:
            # Pick an unobserved candidate randomly/deterministically
            return len(self.x_obs) % len(candidates)

        x_train = np.vstack(self.x_obs)
        y_train = np.asarray(self.y_obs, dtype=np.float64)
        y_mean = float(np.mean(y_train))
        y_std = float(np.std(y_train)) + 1e-6
        y_norm = (y_train - y_mean) / y_std

        dim = x_train.shape[1]
        length_scale = max(0.5, np.sqrt(dim) * 0.5)
        k_mat = _matern52_kernel(x_train, x_train, length_scale=length_scale)
        k_mat[np.diag_indices_from(k_mat)] += self.noise

        if _HAS_SCIPY:
            l_factor, lower = cho_factor(k_mat, lower=True, check_finite=False)
            alpha = cho_solve((l_factor, lower), y_norm, check_finite=False)
            k_star = _matern52_kernel(x_train, candidates, length_scale=length_scale)
            mu = k_star.T @ alpha
            v = cho_solve((l_factor, lower), k_star, check_finite=False)
            k_ss_diag = np.ones(len(candidates), dtype=np.float64)
            var = np.maximum(k_ss_diag - np.sum(k_star * v, axis=0), 1e-9)
            sigma = np.sqrt(var)

            best_y = float(np.min(y_norm))
            imp = best_y - mu - self.xi
            z = imp / sigma
            ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
        else:
            l_mat = np.linalg.cholesky(k_mat)
            alpha = np.linalg.solve(l_mat.T, np.linalg.solve(l_mat, y_norm))
            k_star = _matern52_kernel(x_train, candidates, length_scale=length_scale)
            mu = k_star.T @ alpha
            v_half = np.linalg.solve(l_mat, k_star)
            k_ss_diag = np.ones(len(candidates), dtype=np.float64)
            var = np.maximum(k_ss_diag - np.sum(v_half * v_half, axis=0), 1e-9)
            sigma = np.sqrt(var)

            best_y = float(np.min(y_norm))
            imp = best_y - mu - self.xi
            z = imp / sigma
            cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
            pdf = np.exp(-0.5 * (z ** 2)) / math.sqrt(2.0 * math.pi)
            ei = imp * cdf + sigma * pdf
        ei[sigma <= 1e-8] = 0.0

        # Avoid re-evaluating exact duplicate points if unexplored points remain
        seen = {tuple(np.round(p, 6)) for p in x_train}
        order = np.argsort(-ei)
        for idx in order:
            if tuple(np.round(candidates[idx], 6)) not in seen:
                return int(idx)
        return int(order[0])


class JointBayesianWhitespaceOptimizer:
    """PA-2+ Solver: Perturbs cell placements using Joint PA + RC + Timing + WL BO."""

    def __init__(self, opt_cfg: OptimizationConfig):
        self.cfg = opt_cfg

    @staticmethod
    def whitespace_to_cell_x_sites(row: RowPlacementData, w_vec: Sequence[int]) -> List[int]:
        """Convert whitespace vector [w_1..w_K] into exact legalized site offsets."""
        xs: List[int] = []
        cursor = 0
        for idx, width in enumerate(row.cell_widths_sites):
            cursor += int(w_vec[idx])
            xs.append(cursor)
            cursor += int(width)
        return xs

    def evaluate_row_group_cost(
        self,
        rows: List[RowPlacementData],
        chosen_w: List[List[int]],
        pa_eval_fn: Callable[[List[RowPlacementData], List[List[int]]], Tuple[float, float]],
    ) -> float:
        """Evaluate joint PA + RC + Timing criticality + HPWL objective."""
        pa_cost, rc_cost = pa_eval_fn(rows, chosen_w)
        timing_pen = 0.0
        wl_delta = 0.0

        for row, w_vec in zip(rows, chosen_w):
            new_x_sites = self.whitespace_to_cell_x_sites(row, w_vec)
            for idx, (old_s, new_s) in enumerate(zip(row.cell_x_sites, new_x_sites)):
                disp_sites = abs(new_s - old_s)
                disp_um = disp_sites * row.site_width_um
                crit = row.cell_crit_weights[idx] if idx < len(row.cell_crit_weights) else 0.0
                timing_pen += crit * disp_um

                if idx < len(row.cell_fanout_x_um):
                    old_x_um = row.x_start_um + old_s * row.site_width_um
                    new_x_um = row.x_start_um + new_s * row.site_width_um
                    target_x = row.cell_fanout_x_um[idx]
                    wl_delta += abs(new_x_um - target_x) - abs(old_x_um - target_x)

        return (
            pa_cost
            + self.cfg.lambda_rc * rc_cost
            + self.cfg.lambda_timing * timing_pen
            + self.cfg.lambda_wl * max(0.0, wl_delta)
        )

    def optimize_region(
        self,
        region_rows: List[RowPlacementData],
        pa_eval_fn: Callable[[List[RowPlacementData], List[List[int]]], Tuple[float, float]],
    ) -> Dict[str, int]:
        """Partition region rows into N_D subgroups and run BO (Paper 2 Algorithm 1)."""
        updated_cell_sites: Dict[str, int] = {}
        if not region_rows:
            return updated_cell_sites

        # Precompute perturbation graph encodings for each row
        row_encodings: List[List[List[int]]] = []
        for row in region_rows:
            fixed_right = list(row.fixed_mask)
            encs = build_perturbation_graph_encodings(
                row.w_init,
                fixed_right,
                delta_disp=self.cfg.delta_disp,
                w_max=self.cfg.w_max,
            )
            row_encodings.append(encs)

        # Group into subgroups of at most N_D rows
        n_d = max(1, self.cfg.n_d_rows)
        for start in range(0, len(region_rows), n_d):
            sub_rows = region_rows[start : start + n_d]
            sub_encs = row_encodings[start : start + n_d]

            # Build Cartesian candidate pool (capped cleanly for fast GP acquisition)
            rng = np.random.default_rng(42 + start)
            max_indices = [len(e) for e in sub_encs]
            total_comb = int(np.prod(max_indices))

            cand_idx_tuples: List[Tuple[int, ...]] = [tuple(0 for _ in sub_rows)]  # Index 0 = original
            if total_comb <= 250:
                import itertools
                cand_idx_tuples = list(itertools.product(*(range(m) for m in max_indices)))
            else:
                seen = {cand_idx_tuples[0]}
                for _ in range(249):
                    t = tuple(int(rng.integers(0, m)) for m in max_indices)
                    if t not in seen:
                        seen.add(t)
                        cand_idx_tuples.append(t)

            # Normalized feature representation of each candidate for GP kernel
            cand_features = np.array(
                [
                    [idx / max(1, m - 1) for idx, m in zip(tup, max_indices)]
                    for tup in cand_idx_tuples
                ],
                dtype=np.float64,
            )

            bo = GaussianProcessBO(xi=self.cfg.xi_ei)
            best_cost = float("inf")
            best_tup = cand_idx_tuples[0]

            # Always evaluate original placement (index 0) first
            init_indices = [0]
            while len(init_indices) < min(self.cfg.n_init_samples, len(cand_idx_tuples)):
                r_idx = int(rng.integers(0, len(cand_idx_tuples)))
                if r_idx not in init_indices:
                    init_indices.append(r_idx)

            for idx in init_indices:
                tup = cand_idx_tuples[idx]
                w_choice = [sub_encs[r_i][e_i] for r_i, e_i in enumerate(tup)]
                cost = self.evaluate_row_group_cost(sub_rows, w_choice, pa_eval_fn)
                bo.observe(cand_features[idx], cost)
                if cost < best_cost:
                    best_cost = cost
                    best_tup = tup

            n_iters = min(self.cfg.n_bo_iters, len(cand_idx_tuples))
            for _ in range(len(init_indices), n_iters):
                next_idx = bo.suggest(cand_features)
                tup = cand_idx_tuples[next_idx]
                w_choice = [sub_encs[r_i][e_i] for r_i, e_i in enumerate(tup)]
                cost = self.evaluate_row_group_cost(sub_rows, w_choice, pa_eval_fn)
                bo.observe(cand_features[next_idx], cost)
                if cost < best_cost:
                    best_cost = cost
                    best_tup = tup

            # Record winning cell x-site coordinates
            for r_i, row in enumerate(sub_rows):
                winning_w = sub_encs[r_i][best_tup[r_i]]
                new_sites = self.whitespace_to_cell_x_sites(row, winning_w)
                for c_name, new_s in zip(row.cell_names, new_sites):
                    updated_cell_sites[c_name] = new_s

        return updated_cell_sites


def generate_rc_region_adjustments(
    rc_regions: List[MitigatingRegion],
    opt_cfg: OptimizationConfig,
) -> List[RCAdjustmentBox]:
    """Generate OpenROAD set_global_routing_region_adjustment directives (RC-2+).

    Replaces Paper 2's ICC2 binary routing blockages with proportional capacity
    adjustments on lower and upper routing layers scaled by hotspot probability.
    """
    boxes: List[RCAdjustmentBox] = []
    for reg in rc_regions:
        llx, lly, urx, ury = reg.bbox_um
        # Scale severity smoothly in [0.5, 1.0] based on mean hotspot probability above threshold
        severity = float(np.clip((reg.mean_prob - 0.5) / 0.5 * 0.5 + 0.5, 0.35, 1.0))
        lower_adj = round(min(0.85, opt_cfg.rc_lower_adj_base * severity), 3)
        upper_adj = round(min(0.75, opt_cfg.rc_upper_adj_base * severity), 3)

        for lyr in opt_cfg.rc_lower_layers:
            boxes.append(RCAdjustmentBox(llx, lly, urx, ury, lyr, lower_adj))
        for lyr in opt_cfg.rc_upper_layers:
            boxes.append(RCAdjustmentBox(llx, lly, urx, ury, lyr, upper_adj))
    return boxes
