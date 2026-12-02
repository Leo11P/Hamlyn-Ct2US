"""Lumen centerline: 3D skeleton -> graph of branches (endpoints / junctions), pruned,
smoothed, with the lumen radius (distance transform) along every branch."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import ndimage as ndi

OFFS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])


def skeleton(lumen: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize

    sl = ndi.find_objects(lumen.astype(np.uint8))[0]
    sl = tuple(slice(max(0, s.start - 2), s.stop + 2) for s in sl)
    sk = np.zeros_like(lumen)
    sk[sl] = skeletonize(lumen[sl]) > 0
    return sk


def _graph(sk: np.ndarray):
    pts = np.argwhere(sk)
    index = {tuple(p): i for i, p in enumerate(pts)}
    nbrs = [[index[t] for t in map(tuple, p + OFFS) if t in index] for p in pts]
    deg = np.array([len(n) for n in nbrs])
    return pts, nbrs, deg


def _trace(pts, nbrs, deg):
    """Split the skeleton into branches between nodes (deg != 2). Junction voxels that touch
    each other are merged into one node."""
    is_node = deg != 2
    # merge adjacent junction voxels
    node_id = -np.ones(len(pts), int)
    nid = 0
    for i in np.where(is_node)[0]:
        if node_id[i] >= 0:
            continue
        stack = [i]
        node_id[i] = nid
        while stack:
            a = stack.pop()
            for b in nbrs[a]:
                if is_node[b] and node_id[b] < 0 and deg[b] > 2 and deg[a] > 2:
                    node_id[b] = nid
                    stack.append(b)
        nid += 1
    branches = []
    visited_edges = set()
    for i in np.where(is_node)[0]:
        for j in nbrs[i]:
            if is_node[j] and node_id[j] == node_id[i]:
                continue
            if (i, j) in visited_edges:
                continue
            path = [i, j]
            visited_edges.add((i, j))
            prev, cur = i, j
            while not is_node[cur]:
                nxt = [k for k in nbrs[cur] if k != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                path.append(cur)
            visited_edges.add((cur, prev))
            branches.append({"voxels": path, "a": int(node_id[i]), "b": int(node_id[cur]) if is_node[cur] else -1})
    # pure loops without nodes are ignored (rare)
    return branches, node_id, nid


def _smooth(P: np.ndarray, w: int = 5) -> np.ndarray:
    if len(P) < 2 * w + 1:
        return P
    k = np.ones(2 * w + 1) / (2 * w + 1)
    out = P.copy()
    for d in range(3):
        x = np.pad(P[:, d], w, mode="edge")
        out[:, d] = np.convolve(x, k, mode="valid")
    out[0], out[-1] = P[0], P[-1]
    return out


def centerline(lumen: np.ndarray, A: np.ndarray, *, prune_mm: float = 8.0, smooth_mm: float = 3.0) -> dict:
    from .ct_io import spacing, vox2mm

    vox = float(spacing(A).mean())
    # work on the bounding box of the lumen (memory: the full CBCT is ~90 M voxels)
    sl = ndi.find_objects(lumen.astype(np.uint8))[0]
    sl = tuple(slice(max(0, s.start - 3), min(lumen.shape[k], s.stop + 3)) for k, s in enumerate(sl))
    lumen = np.ascontiguousarray(lumen[sl])
    S = np.eye(4)
    S[:3, 3] = [s.start for s in sl]
    A = A @ S
    edt = ndi.distance_transform_edt(lumen).astype(np.float32) * vox
    sk = skeleton(lumen)
    # iterative pruning of short terminal branches
    for _ in range(10):
        pts, nbrs, deg = _graph(sk)
        branches, node_id, n_nodes = _trace(pts, nbrs, deg)
        node_deg = defaultdict(int)
        for b in branches:
            node_deg[b["a"]] += 1
            if b["b"] >= 0:
                node_deg[b["b"]] += 1
        removed = False
        for b in branches:
            L = len(b["voxels"]) * vox
            terminal = (node_deg[b["a"]] == 1) or (b["b"] < 0 or node_deg[b["b"]] == 1)
            if terminal and L < prune_mm and not (node_deg[b["a"]] == 1 and (b["b"] < 0 or node_deg[b["b"]] == 1)):
                for v in b["voxels"]:
                    if deg[v] <= 2:
                        sk[tuple(pts[v])] = False
                removed = True
        if not removed:
            break
        from skimage.morphology import skeletonize

        sk = skeletonize(sk) > 0
    pts, nbrs, deg = _graph(sk)
    branches, node_id, n_nodes = _trace(pts, nbrs, deg)
    w = max(1, int(round(smooth_mm / vox)))
    out_b = []
    node_pos = defaultdict(list)
    for k, b in enumerate(branches):
        ijk = pts[b["voxels"]].astype(float)
        if len(ijk) < 3:
            continue
        r = edt[tuple(pts[b["voxels"]].T)]
        P = vox2mm(A, _smooth(ijk, w))
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        out_b.append({"id": len(out_b), "node_a": b["a"], "node_b": b["b"], "points_mm": P, "radius_mm": r,
                      "length_mm": float(seg.sum())})
        node_pos[b["a"]].append(P[0])
        if b["b"] >= 0:
            node_pos[b["b"]].append(P[-1])
    nodes = {}
    for n, plist in node_pos.items():
        deg_n = sum(1 for b in out_b if b["node_a"] == n) + sum(1 for b in out_b if b["node_b"] == n)
        nodes[int(n)] = {"position_mm": np.mean(plist, axis=0), "degree": int(deg_n)}
    return {"branches": out_b, "nodes": nodes, "voxel_mm": vox, "skeleton_voxels": int(sk.sum())}


def main_path(cl: dict) -> list[int]:
    """Branch ids of the longest endpoint-to-endpoint path (tree diameter, weighted by length)."""
    adj = defaultdict(list)
    for b in cl["branches"]:
        if b["node_b"] >= 0:
            adj[b["node_a"]].append((b["node_b"], b["id"], b["length_mm"]))
            adj[b["node_b"]].append((b["node_a"], b["id"], b["length_mm"]))
    ends = [n for n, v in cl["nodes"].items() if v["degree"] == 1]

    def farthest(src):
        import heapq

        dist = {src: 0.0}
        prev = {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, np.inf):
                continue
            for v, bid, L in adj[u]:
                nd = d + L
                if nd < dist.get(v, np.inf):
                    dist[v] = nd
                    prev[v] = (u, bid)
                    heapq.heappush(pq, (nd, v))
        far = max((n for n in dist if n in ends or True), key=lambda n: dist[n])
        return far, dist, prev

    if not ends:
        return [max(cl["branches"], key=lambda b: b["length_mm"])["id"]]
    a, _, _ = farthest(ends[0])
    b, dist, prev = farthest(a)
    path = []
    n = b
    while n != a and n in prev:
        n, bid = prev[n]
        path.append(bid)
    return path[::-1]


def path_points(cl: dict, branch_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate branches (orienting them head-to-tail) -> points (N,3), radius (N,)."""
    P, R = [], []
    last = None
    for bid in branch_ids:
        b = cl["branches"][bid]
        p, r = b["points_mm"], b["radius_mm"]
        if last is not None and np.linalg.norm(p[-1] - last) < np.linalg.norm(p[0] - last):
            p, r = p[::-1], r[::-1]
        P.append(p)
        R.append(r)
        last = p[-1]
    return np.concatenate(P), np.concatenate(R)
