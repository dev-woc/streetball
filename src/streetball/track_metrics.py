"""Tracking metrics: IDF1 and HOTA, plus a numpy assignment solver.

These are reimplementations of TrackEval's definitions so CI can score a
tracker without pulling scipy (which ships a Hungarian solver; we cannot add a
dependency) or TrackEval itself. Formulae follow:
  - identity: https://raw.githubusercontent.com/JonathonLuiten/TrackEval/master/trackeval/metrics/identity.py
  - hota:     https://raw.githubusercontent.com/JonathonLuiten/TrackEval/master/trackeval/metrics/hota.py
(both retrieved 2026-12-12).

Cluster metrics (CLEAR/HOTA's AssA) are only meaningful against real data; these
functions just implement the definitions and are unit-tested on hand-built rows.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from streetball.metrics import Box, iou
from streetball.mot import MotRow, by_frame, sanitize_mot

HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)  # 19 values, per TrackEval
EPS = float(np.finfo(float).eps)


def linear_sum_assignment(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-cost assignment of rows to distinct columns (Hungarian / Jonker-Volgenant).

    Rectangular matrices are fine: every row gets a column when there are at least
    as many columns as rows, and the transpose is solved otherwise (so the smaller
    side is fully assigned). This is the shortest-augmenting-path form of the
    algorithm; it returns indices only, not the cost, and needs one numpy pass per
    row/column rather than anything scipy-shaped.

    Costs must be finite. Callers pass either counts or IoU-derived scores, both
    bounded, so an infinite entry signals a bug rather than an infeasible problem.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError(f"cost matrix must be 2-D, got shape {cost.shape}")
    if cost.size and not np.isfinite(cost).all():
        raise ValueError("cost matrix contains non-finite values")

    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows

    # Potentials are 1-indexed: u[i] belongs to row i, v[j] to column j, and the
    # dummy column 0 seeds each iteration's augmenting path.
    u = np.zeros(n_rows + 1)
    v = np.zeros(n_cols + 1)
    col_row = np.zeros(n_cols + 1, dtype=int)  # column j -> row assigned to it
    way = np.zeros(n_cols + 1, dtype=int)  # path back-pointers

    for cur_row in range(1, n_rows + 1):
        col_row[0] = cur_row
        j0 = 0
        minv = np.full(n_cols + 1, np.inf)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = col_row[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[col_row[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if col_row[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            col_row[j0] = col_row[j1]
            j0 = j1

    pairs = sorted((col_row[j] - 1, j - 1) for j in range(1, n_cols + 1) if col_row[j] > 0)
    row_ind = np.array([r for r, _ in pairs], dtype=int)
    col_ind = np.array([c for _, c in pairs], dtype=int)
    if transposed:
        row_ind, col_ind = col_ind, row_ind
    return row_ind, col_ind


def _similarity_matrix(gt_rows: list[MotRow], pred_rows: list[MotRow]) -> np.ndarray:
    sim = np.zeros((len(gt_rows), len(pred_rows)))
    for i, g in enumerate(gt_rows):
        g_box: Box = g.xyxy()
        for j, p in enumerate(pred_rows):
            sim[i, j] = iou(g_box, p.xyxy())
    return sim


def _id_index(ids: Iterable[int]) -> dict[int, int]:
    return {tid: i for i, tid in enumerate(sorted(set(ids)))}


def idf1(gt: list[MotRow], pred: list[MotRow], iou_thr: float = 0.5) -> dict[str, float]:
    """TrackEval's Identity metric. IDTP comes from matching the global count matrix.

    Every GT/pred pair with IoU >= iou_thr counts as a potential match, so the
    matrix cell (g, p) holds how many frames that pair agreed in. Assigning ids
    then maximises the total agreement, which is what an ID switch interrupts.
    Empty gt or empty pred scores 0 rather than raising.

    Both inputs are passed through `sanitize_mot` first (see its docstring), so
    duplicate (frame, id) rows and degenerate boxes cannot inflate IDTP. IDTP is
    additionally clamped to the sanitized row counts, which keeps IDFP/IDFN
    non-negative and IDF1 within [0, 1] even if a future change reintroduces a
    way for a cell to accumulate more agreements than there are detections.
    """
    gt = sanitize_mot(gt)
    pred = sanitize_mot(pred)
    if not gt or not pred:
        n_gt, n_pred = float(len(gt)), float(len(pred))
        return {
            "IDF1": 0.0,
            "IDP": 0.0,
            "IDR": 0.0,
            "IDTP": 0.0,
            "IDFP": n_pred,
            "IDFN": n_gt,
        }

    gt_idx = _id_index(r.track_id for r in gt)
    pred_idx = _id_index(r.track_id for r in pred)
    potential = np.zeros((len(gt_idx), len(pred_idx)))

    gt_by_frame = by_frame(gt)
    pred_by_frame = by_frame(pred)
    for frame in sorted(set(gt_by_frame) | set(pred_by_frame)):
        g_rows = gt_by_frame.get(frame, [])
        p_rows = pred_by_frame.get(frame, [])
        if not g_rows or not p_rows:
            continue
        sim = _similarity_matrix(g_rows, p_rows)
        match = (sim >= iou_thr).astype(float)
        g_ids = np.array([gt_idx[r.track_id] for r in g_rows])
        p_ids = np.array([pred_idx[r.track_id] for r in p_rows])
        # Scatter each frame's pairwise agreements into the global id x id matrix.
        np.add.at(potential, (g_ids[:, None], p_ids[None, :]), match)

    row, col = linear_sum_assignment(-potential)
    idtp = float(potential[row, col].sum()) if row.size else 0.0
    idtp = min(idtp, float(len(gt)), float(len(pred)))  # belt-and-braces; see docstring
    idfn = len(gt) - idtp
    idfp = len(pred) - idtp
    return {
        "IDF1": idtp / max(1.0, idtp + 0.5 * idfp + 0.5 * idfn),
        "IDP": idtp / max(1.0, idtp + idfp),
        "IDR": idtp / max(1.0, idtp + idfn),
        "IDTP": idtp,
        "IDFP": idfp,
        "IDFN": idfn,
    }


def hota(gt: list[MotRow], pred: list[MotRow]) -> dict[str, float]:
    """TrackEval's HOTA, averaged over the 19 standard alpha thresholds.

    Detection accuracy (DetA) and association accuracy (AssA) are scored on the
    same matching but at two levels: DetA counts boxes, AssA weights each match by
    how consistently that (gt id, pred id) pair matched across the whole sequence.
    The first pass fills that gt x pred agreement matrix, the second matches frame
    by frame using the resulting global alignment as the cost.

    Both inputs are passed through `sanitize_mot` first (see its docstring), so
    duplicate rows cannot push DetA's FP/FN counts negative.
    """
    zero = {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0}
    gt = sanitize_mot(gt)
    pred = sanitize_mot(pred)
    if not gt or not pred:
        return zero

    n_gt_dets, n_pred_dets = len(gt), len(pred)
    gt_idx = _id_index(r.track_id for r in gt)
    pred_idx = _id_index(r.track_id for r in pred)
    n_gt_ids, n_pred_ids = len(gt_idx), len(pred_idx)

    gt_by_frame = by_frame(gt)
    pred_by_frame = by_frame(pred)
    frames = sorted(set(gt_by_frame) | set(pred_by_frame))

    # Pass 1: how strongly each (gt id, pred id) pair co-occurs, normalised so a
    # gt id spread over several overlapping predictions does not inflate itself.
    potential = np.zeros((n_gt_ids, n_pred_ids))
    gt_id_count = np.zeros(n_gt_ids)
    pred_id_count = np.zeros(n_pred_ids)
    for frame in frames:
        g_rows = gt_by_frame.get(frame, [])
        p_rows = pred_by_frame.get(frame, [])
        if not g_rows or not p_rows:
            continue
        sim = _similarity_matrix(g_rows, p_rows)
        denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
        sim_iou = np.divide(sim, denom, out=np.zeros_like(sim), where=denom > EPS)
        g_ids = np.array([gt_idx[r.track_id] for r in g_rows])
        p_ids = np.array([pred_idx[r.track_id] for r in p_rows])
        np.add.at(potential, (g_ids[:, None], p_ids[None, :]), sim_iou)
        np.add.at(gt_id_count, g_ids, 1.0)
        np.add.at(pred_id_count, p_ids, 1.0)

    # Both counts bound the numerator, so the denominator is never negative; the
    # max() only guards the empty-denominator case.
    alignment_denom = gt_id_count[:, None] + pred_id_count[None, :] - potential
    global_alignment = potential / np.maximum(EPS, alignment_denom)

    # Pass 2: match with that alignment as the cost, then bucket each match by how
    # well the boxes overlap. One alpha sweep yields every threshold's score at once.
    matches = np.zeros((len(HOTA_ALPHAS), n_gt_ids, n_pred_ids))
    loc_a = np.zeros(len(HOTA_ALPHAS))
    for frame in frames:
        g_rows = gt_by_frame.get(frame, [])
        p_rows = pred_by_frame.get(frame, [])
        if not g_rows or not p_rows:
            continue
        sim = _similarity_matrix(g_rows, p_rows)
        g_ids = np.array([gt_idx[r.track_id] for r in g_rows])
        p_ids = np.array([pred_idx[r.track_id] for r in p_rows])
        score_mat = global_alignment[g_ids[:, None], p_ids[None, :]] * sim
        rows, cols = linear_sum_assignment(-score_mat)
        if not rows.size:
            continue
        matched_sim = sim[rows, cols]
        for a, alpha in enumerate(HOTA_ALPHAS):
            hit = matched_sim >= alpha - EPS
            if not hit.any():
                continue
            np.add.at(matches[a], (g_ids[rows[hit]], p_ids[cols[hit]]), 1.0)
            loc_a[a] += float(matched_sim[hit].sum())

    results: dict[str, list[float]] = {"HOTA": [], "DetA": [], "AssA": [], "LocA": []}
    for a in range(len(HOTA_ALPHAS)):
        tp = float(matches[a].sum())
        fn = n_gt_dets - tp
        fp = n_pred_dets - tp
        ass_denom = gt_id_count[:, None] + pred_id_count[None, :] - matches[a]
        ass_a = matches[a] / np.maximum(EPS, ass_denom)
        assa = float((matches[a] * ass_a).sum()) / max(1.0, tp)
        deta = tp / max(1.0, tp + fn + fp)
        results["HOTA"].append(float(np.sqrt(deta * assa)))
        results["DetA"].append(deta)
        results["AssA"].append(assa)
        results["LocA"].append(loc_a[a] / max(1e-10, tp))

    return {k: float(np.mean(v)) for k, v in results.items()}


def id_switches(gt: list[MotRow], pred: list[MotRow], iou_thr: float = 0.5) -> int:
    """CLEAR-MOT ID switches: times a gt id is matched to a different pred id.

    Each frame is matched independently, so this counts association churn over
    time rather than the global optimum `idf1` reports.

    Both inputs are passed through `sanitize_mot` first (see its docstring); a
    duplicate row would otherwise let one frame vote twice on the same gt id.
    """
    gt = sanitize_mot(gt)
    pred = sanitize_mot(pred)
    gt_by_frame = by_frame(gt)
    pred_by_frame = by_frame(pred)
    last_match: dict[int, int] = {}
    switches = 0
    for frame in sorted(set(gt_by_frame) | set(pred_by_frame)):
        g_rows = gt_by_frame.get(frame, [])
        p_rows = pred_by_frame.get(frame, [])
        if not g_rows or not p_rows:
            continue
        sim = _similarity_matrix(g_rows, p_rows)
        rows, cols = linear_sum_assignment(-sim)
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            if sim[i, j] < iou_thr:
                continue
            gt_id, pred_id = g_rows[i].track_id, p_rows[j].track_id
            if gt_id in last_match and last_match[gt_id] != pred_id:
                switches += 1
            last_match[gt_id] = pred_id
    return switches
