"""Fast padded BFS distance grids and next-step routing with NetHack doorway physics."""

from __future__ import annotations

import numpy as np

from ox.env.luts import _DIRS4, _DIRS8


def bfs_distances(
    walkable: np.ndarray,
    start: tuple[int, int],
    *,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Fast padded 1D-list BFS returning int32 distance grid (**-1 = unreachable**).

    When `no_diag` (e.g. `obs.door_mask`) is provided, enforces NetHack doorway physics:
    diagonal steps are forbidden both INTO and OUT OF any `no_diag` tile.
    """
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    sy, sx = int(start[0]), int(start[1])
    if not (0 <= sy < h and 0 <= sx < w):
        return np.full((h, w), -1, dtype=np.int32)
    pw = w + 2
    padded = np.zeros((h + 2, pw), dtype=bool)
    padded[1 : h + 1, 1 : w + 1] = walkable
    wf = padded.ravel().tolist()
    df = [-1] * ((h + 2) * pw)
    si = (sy + 1) * pw + (sx + 1)
    df[si] = 0
    q = [si]
    qi = 0
    q_len = 1
    if not allow_diagonal:
        offs4 = (-pw, -1, 1, pw)
        while qi < q_len:
            ci = q[qi]
            qi += 1
            nd = df[ci] + 1
            for o in offs4:
                ni = ci + o
                if df[ni] == -1 and wf[ni]:
                    df[ni] = nd
                    q.append(ni)
                    q_len += 1
    elif no_diag is None:
        offs8 = (-pw - 1, -pw, -pw + 1, -1, 1, pw - 1, pw, pw + 1)
        while qi < q_len:
            ci = q[qi]
            qi += 1
            nd = df[ci] + 1
            for o in offs8:
                ni = ci + o
                if df[ni] == -1 and wf[ni]:
                    df[ni] = nd
                    q.append(ni)
                    q_len += 1
    else:
        nd_pad = np.zeros((h + 2, pw), dtype=bool)
        nd_pad[1 : h + 1, 1 : w + 1] = no_diag
        ndf = nd_pad.ravel().tolist()
        offs4 = (-pw, -1, 1, pw)
        diag4 = (-pw - 1, -pw + 1, pw - 1, pw + 1)
        while qi < q_len:
            ci = q[qi]
            qi += 1
            nd = df[ci] + 1
            for o in offs4:
                ni = ci + o
                if df[ni] == -1 and wf[ni]:
                    df[ni] = nd
                    q.append(ni)
                    q_len += 1
            if not ndf[ci]:
                for o in diag4:
                    ni = ci + o
                    if df[ni] == -1 and wf[ni] and not ndf[ni]:
                        df[ni] = nd
                        q.append(ni)
                        q_len += 1
    return np.asarray(df, dtype=np.int32).reshape((h + 2, pw))[1 : h + 1, 1 : w + 1]


def path_step(
    walkable: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    *,
    allow_diagonal: bool = True,
    no_diag: np.ndarray | None = None,
) -> tuple[int, int]:
    """Returns first relative `(dy, dx)` step from `start` toward `target`, or `(0, 0)` if unreachable."""
    sy, sx = int(start[0]), int(start[1])
    ty, tx = int(target[0]), int(target[1])
    dy0, dx0 = ty - sy, tx - sx
    if dy0 == 0 and dx0 == 0:
        return (0, 0)
    h, w = int(walkable.shape[0]), int(walkable.shape[1])
    if not (0 <= ty < h and 0 <= tx < w) or not bool(walkable[ty, tx]):
        return (0, 0)
    is_diag0 = dy0 != 0 and dx0 != 0
    door_block0 = bool(
        is_diag0 and no_diag is not None and (bool(no_diag[sy, sx]) or bool(no_diag[ty, tx]))
    )
    if abs(dy0) <= 1 and abs(dx0) <= 1 and (allow_diagonal or not is_diag0) and not door_block0:
        return (dy0, dx0)
    dists = bfs_distances(walkable, (ty, tx), allow_diagonal=allow_diagonal, no_diag=no_diag)
    dirs = _DIRS8 if allow_diagonal else _DIRS4
    src_nd = no_diag is not None and bool(no_diag[sy, sx])
    best_d = 10**9
    best_step = (0, 0)
    for dy, dx in dirs:
        ny, nx = sy + dy, sx + dx
        if 0 <= ny < h and 0 <= nx < w:
            if dy != 0 and dx != 0 and no_diag is not None and (src_nd or bool(no_diag[ny, nx])):
                continue
            dv = int(dists[ny, nx])
            if 0 <= dv < best_d:
                best_d = dv
                best_step = (dy, dx)
    return best_step
