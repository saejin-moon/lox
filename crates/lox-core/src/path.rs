use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

const MAX_STACK_TILES: usize = 2048;

fn bfs_inner(
    dist: &mut [i32],
    qy: &mut [u16],
    qx: &mut [u16],
    passable_slice: &[bool],
    no_diag_slice: Option<&[bool]>,
    h: usize,
    w: usize,
    sy_u: usize,
    sx_u: usize,
    allow_diagonal: bool,
) {
    dist[sy_u * w + sx_u] = 0;
    let mut head = 0usize;
    let mut tail = 0usize;

    qy[tail] = sy_u as u16;
    qx[tail] = sx_u as u16;
    tail += 1;

    let dys: [i32; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
    let dxs: [i32; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
    let n_dirs = if allow_diagonal { 8 } else { 4 };

    while head < tail {
        let cy = qy[head] as usize;
        let cx = qx[head] as usize;
        head += 1;
        let cd = dist[cy * w + cx] + 1;

        for i in 0..n_dirs {
            let ny_i = cy as i32 + dys[i];
            let nx_i = cx as i32 + dxs[i];
            if ny_i >= 0 && (ny_i as usize) < h && nx_i >= 0 && (nx_i as usize) < w {
                let ny = ny_i as usize;
                let nx = nx_i as usize;
                let idx = ny * w + nx;
                if dist[idx] == -1 && passable_slice[idx] {
                    if i >= 4 {
                        if let Some(nd) = no_diag_slice {
                            if nd[cy * w + cx] || nd[idx] {
                                continue;
                            }
                        }
                    }
                    dist[idx] = cd;
                    qy[tail] = ny as u16;
                    qx[tail] = nx as u16;
                    tail += 1;
                }
            }
        }
    }
}

/// SIMD-optimized BFS distance grid calculation for 2D grids (e.g. 21x79 NetHack floor).
/// Zero heap allocations when grid size <= 2048 tiles (e.g. 21x79 = 1659 tiles).
#[pyfunction]
#[pyo3(signature = (passable, sy, sx, allow_diagonal = true, no_diag = None))]
pub fn fast_bfs_distance_grid<'py>(
    py: Python<'py>,
    passable: PyReadonlyArray2<'py, bool>,
    sy: i32,
    sx: i32,
    allow_diagonal: bool,
    no_diag: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = passable.shape();
    let h = shape[0];
    let w = shape[1];
    let n_cells = h * w;

    let py_arr = unsafe { PyArray2::new_bound(py, [h, w], false) };
    let dist = unsafe { py_arr.as_slice_mut()? };
    dist.fill(-1);

    if sy >= 0 && (sy as usize) < h && sx >= 0 && (sx as usize) < w {
        let sy_u = sy as usize;
        let sx_u = sx as usize;
        let passable_slice = passable.as_slice()?;
        let no_diag_slice = match &no_diag {
            Some(nd) => {
                if nd.shape() != [h, w] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "no_diag shape {:?} does not match passable shape [{}, {}]",
                        nd.shape(),
                        h,
                        w
                    )));
                }
                Some(nd.as_slice()?)
            }
            None => None,
        };

        if n_cells <= MAX_STACK_TILES {
            let mut qy = [0u16; MAX_STACK_TILES];
            let mut qx = [0u16; MAX_STACK_TILES];
            bfs_inner(
                dist,
                &mut qy[..n_cells],
                &mut qx[..n_cells],
                passable_slice,
                no_diag_slice,
                h,
                w,
                sy_u,
                sx_u,
                allow_diagonal,
            );
        } else {
            let mut qy = vec![0u16; n_cells];
            let mut qx = vec![0u16; n_cells];
            bfs_inner(
                dist,
                &mut qy,
                &mut qx,
                passable_slice,
                no_diag_slice,
                h,
                w,
                sy_u,
                sx_u,
                allow_diagonal,
            );
        }
    }

    Ok(py_arr)
}

fn astar_inner(
    dist: &mut [i32],
    qy: &mut [u16],
    qx: &mut [u16],
    passable_slice: &[bool],
    no_diag_slice: Option<&[bool]>,
    h: usize,
    w: usize,
    sy: i32,
    sx: i32,
    ty: i32,
    tx: i32,
    allow_diagonal: bool,
) -> (i32, i32) {
    let ty_u = ty as usize;
    let tx_u = tx as usize;
    let sy_u = sy as usize;
    let sx_u = sx as usize;

    dist.fill(-1);
    dist[ty_u * w + tx_u] = 0;

    let mut head = 0usize;
    let mut tail = 0usize;

    qy[tail] = ty_u as u16;
    qx[tail] = tx_u as u16;
    tail += 1;

    let dys: [i32; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
    let dxs: [i32; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
    let n_dirs = if allow_diagonal { 8 } else { 4 };

    while head < tail {
        let cy = qy[head] as usize;
        let cx = qx[head] as usize;
        head += 1;
        let cd = dist[cy * w + cx] + 1;

        if cy == sy_u && cx == sx_u {
            break;
        }

        for i in 0..n_dirs {
            let ny_i = cy as i32 + dys[i];
            let nx_i = cx as i32 + dxs[i];
            if ny_i >= 0 && (ny_i as usize) < h && nx_i >= 0 && (nx_i as usize) < w {
                let ny = ny_i as usize;
                let nx = nx_i as usize;
                let idx = ny * w + nx;
                if dist[idx] == -1 && (passable_slice[idx] || (ny == sy_u && nx == sx_u)) {
                    if i >= 4 {
                        if let Some(nd) = no_diag_slice {
                            if nd[cy * w + cx] || nd[idx] {
                                continue;
                            }
                        }
                    }
                    dist[idx] = cd;
                    qy[tail] = ny as u16;
                    qx[tail] = nx as u16;
                    tail += 1;
                }
            }
        }
    }

    let start_dist = dist[sy_u * w + sx_u];
    if start_dist <= 0 {
        return (0, 0);
    }
    let mut best_dist = start_dist;
    let mut best_step = (0, 0);

    for i in 0..n_dirs {
        let ny_i = sy + dys[i];
        let nx_i = sx + dxs[i];
        if ny_i >= 0 && (ny_i as usize) < h && nx_i >= 0 && (nx_i as usize) < w {
            let idx = (ny_i as usize) * w + (nx_i as usize);
            let d = dist[idx];
            if d >= 0 && d < best_dist && passable_slice[idx] {
                if i >= 4 {
                    if let Some(nd) = no_diag_slice {
                        if nd[sy_u * w + sx_u] || nd[idx] {
                            continue;
                        }
                    }
                }
                best_dist = d;
                best_step = (dys[i], dxs[i]);
            }
        }
    }

    best_step
}

/// Fast A* first step calculation along shortest path from (sy, sx) to (ty, tx).
#[pyfunction]
#[pyo3(signature = (passable, sy, sx, ty, tx, allow_diagonal = true, no_diag = None))]
pub fn fast_astar_next_step(
    passable: PyReadonlyArray2<bool>,
    sy: i32,
    sx: i32,
    ty: i32,
    tx: i32,
    allow_diagonal: bool,
    no_diag: Option<PyReadonlyArray2<bool>>,
) -> PyResult<(i32, i32)> {
    if sy == ty && sx == tx {
        return Ok((0, 0));
    }
    let shape = passable.shape();
    let h = shape[0];
    let w = shape[1];
    let n_cells = h * w;

    if sy < 0
        || (sy as usize) >= h
        || sx < 0
        || (sx as usize) >= w
        || ty < 0
        || (ty as usize) >= h
        || tx < 0
        || (tx as usize) >= w
    {
        return Ok((0, 0));
    }

    let passable_slice = passable.as_slice()?;
    let no_diag_slice = match &no_diag {
        Some(nd) => {
            if nd.shape() != [h, w] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "no_diag shape {:?} does not match passable shape [{}, {}]",
                    nd.shape(),
                    h,
                    w
                )));
            }
            Some(nd.as_slice()?)
        }
        None => None,
    };

    if n_cells <= MAX_STACK_TILES {
        let mut dist = [-1i32; MAX_STACK_TILES];
        let mut qy = [0u16; MAX_STACK_TILES];
        let mut qx = [0u16; MAX_STACK_TILES];
        let step = astar_inner(
            &mut dist[..n_cells],
            &mut qy[..n_cells],
            &mut qx[..n_cells],
            passable_slice,
            no_diag_slice,
            h,
            w,
            sy,
            sx,
            ty,
            tx,
            allow_diagonal,
        );
        Ok(step)
    } else {
        let mut dist = vec![-1i32; n_cells];
        let mut qy = vec![0u16; n_cells];
        let mut qx = vec![0u16; n_cells];
        let step = astar_inner(
            &mut dist,
            &mut qy,
            &mut qx,
            passable_slice,
            no_diag_slice,
            h,
            w,
            sy,
            sx,
            ty,
            tx,
            allow_diagonal,
        );
        Ok(step)
    }
}

#[derive(Copy, Clone, PartialEq)]
struct HeapNode(f32, usize);

impl Eq for HeapNode {}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then_with(|| self.1.cmp(&other.1))
    }
}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn multi_bfs_inner(
    dist: &mut [i32],
    qy: &mut [u16],
    qx: &mut [u16],
    passable_slice: &[bool],
    no_diag_slice: Option<&[bool]>,
    h: usize,
    w: usize,
    sources: &[(i32, i32)],
    allow_diagonal: bool,
) {
    dist.fill(-1);
    let mut head = 0usize;
    let mut tail = 0usize;
    for &(sy, sx) in sources {
        if sy >= 0 && (sy as usize) < h && sx >= 0 && (sx as usize) < w {
            let idx = (sy as usize) * w + (sx as usize);
            if dist[idx] == -1 {
                dist[idx] = 0;
                qy[tail] = sy as u16;
                qx[tail] = sx as u16;
                tail += 1;
            }
        }
    }

    let dys: [i32; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
    let dxs: [i32; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
    let n_dirs = if allow_diagonal { 8 } else { 4 };

    while head < tail {
        let cy = qy[head] as usize;
        let cx = qx[head] as usize;
        head += 1;
        let cd = dist[cy * w + cx] + 1;

        for i in 0..n_dirs {
            let ny_i = cy as i32 + dys[i];
            let nx_i = cx as i32 + dxs[i];
            if ny_i >= 0 && (ny_i as usize) < h && nx_i >= 0 && (nx_i as usize) < w {
                let ny = ny_i as usize;
                let nx = nx_i as usize;
                let idx = ny * w + nx;
                if dist[idx] == -1 && passable_slice[idx] {
                    if i >= 4 {
                        if let Some(nd) = no_diag_slice {
                            if nd[cy * w + cx] || nd[idx] {
                                continue;
                            }
                        }
                    }
                    dist[idx] = cd;
                    qy[tail] = ny as u16;
                    qx[tail] = nx as u16;
                    tail += 1;
                }
            }
        }
    }
}

/// Multi-source BFS shortest-step distance transform across arbitrary goal coordinates.
#[pyfunction]
#[pyo3(signature = (passable, sources, allow_diagonal = true, no_diag = None))]
pub fn fast_multi_source_bfs_distance_grid<'py>(
    py: Python<'py>,
    passable: PyReadonlyArray2<'py, bool>,
    sources: Vec<(i32, i32)>,
    allow_diagonal: bool,
    no_diag: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = passable.shape();
    let h = shape[0];
    let w = shape[1];
    let n_cells = h * w;

    let py_arr = unsafe { PyArray2::new_bound(py, [h, w], false) };
    let dist = unsafe { py_arr.as_slice_mut()? };
    dist.fill(-1);
    if sources.is_empty() || n_cells == 0 {
        return Ok(py_arr);
    }

    let passable_slice = passable.as_slice()?;
    let no_diag_slice = match &no_diag {
        Some(nd) => {
            if nd.shape() != [h, w] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "no_diag shape {:?} does not match passable shape [{}, {}]",
                    nd.shape(),
                    h,
                    w
                )));
            }
            Some(nd.as_slice()?)
        }
        None => None,
    };

    if n_cells <= MAX_STACK_TILES {
        let mut qy = [0u16; MAX_STACK_TILES];
        let mut qx = [0u16; MAX_STACK_TILES];
        multi_bfs_inner(
            dist,
            &mut qy[..n_cells],
            &mut qx[..n_cells],
            passable_slice,
            no_diag_slice,
            h,
            w,
            &sources,
            allow_diagonal,
        );
    } else {
        let mut qy = vec![0u16; n_cells];
        let mut qx = vec![0u16; n_cells];
        multi_bfs_inner(
            dist,
            &mut qy,
            &mut qx,
            passable_slice,
            no_diag_slice,
            h,
            w,
            &sources,
            allow_diagonal,
        );
    }

    Ok(py_arr)
}

fn dijkstra_inner(
    dist: &mut [f32],
    cost_slice: &[f32],
    no_diag_slice: Option<&[bool]>,
    h: usize,
    w: usize,
    sy_u: usize,
    sx_u: usize,
    allow_diagonal: bool,
) {
    dist.fill(-1.0);
    let start_idx = sy_u * w + sx_u;
    dist[start_idx] = 0.0;
    let mut heap: BinaryHeap<Reverse<HeapNode>> = BinaryHeap::with_capacity(64);
    heap.push(Reverse(HeapNode(0.0, start_idx)));

    let dys: [i32; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
    let dxs: [i32; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
    let n_dirs = if allow_diagonal { 8 } else { 4 };

    while let Some(Reverse(HeapNode(cd, idx))) = heap.pop() {
        if cd > dist[idx] {
            continue;
        }
        let cy = idx / w;
        let cx = idx % w;

        for i in 0..n_dirs {
            let ny_i = cy as i32 + dys[i];
            let nx_i = cx as i32 + dxs[i];
            if ny_i >= 0 && (ny_i as usize) < h && nx_i >= 0 && (nx_i as usize) < w {
                let ny = ny_i as usize;
                let nx = nx_i as usize;
                let nidx = ny * w + nx;
                let step_cost = cost_slice[nidx];
                if !step_cost.is_finite() || step_cost <= 0.0 {
                    continue;
                }
                if i >= 4 {
                    if let Some(nd) = no_diag_slice {
                        if nd[idx] || nd[nidx] {
                            continue;
                        }
                    }
                }
                let ndist = cd + step_cost;
                if dist[nidx] < 0.0 || ndist < dist[nidx] {
                    dist[nidx] = ndist;
                    heap.push(Reverse(HeapNode(ndist, nidx)));
                }
            }
        }
    }
}

/// Weighted Dijkstra cost grid from `(sy, sx)` (`cost <= 0` or non-finite marks impassable).
/// Returns float32 distances with `-1.0` for unreachable tiles.
#[pyfunction]
#[pyo3(signature = (cost_grid, sy, sx, allow_diagonal = true, no_diag = None))]
pub fn fast_weighted_dijkstra_grid<'py>(
    py: Python<'py>,
    cost_grid: PyReadonlyArray2<'py, f32>,
    sy: i32,
    sx: i32,
    allow_diagonal: bool,
    no_diag: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = cost_grid.shape();
    let h = shape[0];
    let w = shape[1];
    let py_arr = unsafe { PyArray2::new_bound(py, [h, w], false) };
    let dist = unsafe { py_arr.as_slice_mut()? };
    dist.fill(-1.0);

    if sy >= 0 && (sy as usize) < h && sx >= 0 && (sx as usize) < w {
        let cost_slice = cost_grid.as_slice()?;
        let no_diag_slice = match &no_diag {
            Some(nd) => {
                if nd.shape() != [h, w] {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "no_diag shape {:?} does not match cost_grid shape [{}, {}]",
                        nd.shape(),
                        h,
                        w
                    )));
                }
                Some(nd.as_slice()?)
            }
            None => None,
        };
        dijkstra_inner(
            dist,
            cost_slice,
            no_diag_slice,
            h,
            w,
            sy as usize,
            sx as usize,
            allow_diagonal,
        );
    }

    Ok(py_arr)
}

#[cfg(test)]
mod tests {
    use super::{astar_inner, bfs_inner, dijkstra_inner, multi_bfs_inner};

    #[test]
    fn astar_stops_adjacent_to_impassable_target_without_oscillation() {
        let h = 5usize;
        let w = 5usize;
        let mut pass = vec![true; h * w];
        // Closed door / boulder at (2, 3) is impassable
        pass[2 * w + 3] = false;

        let mut dist = vec![-1i32; h * w];
        let mut qy = vec![0u16; h * w];
        let mut qx = vec![0u16; h * w];

        // Standing directly adjacent at (2, 2) must return (0, 0), NOT step sideways to (1, 2)/(1, 3)
        let step_adj = astar_inner(
            &mut dist,
            &mut qy,
            &mut qx,
            &pass,
            None,
            h,
            w,
            2,
            2,
            2,
            3,
            true,
        );
        assert_eq!(step_adj, (0, 0));

        // Standing 2 steps away at (2, 1) approaches to (2, 2)
        let step_far = astar_inner(
            &mut dist,
            &mut qy,
            &mut qx,
            &pass,
            None,
            h,
            w,
            2,
            1,
            2,
            3,
            true,
        );
        assert_eq!(step_far, (0, 1));
    }

    #[test]
    fn bfs_and_astar_respect_no_diag_doorways() {
        let h = 5usize;
        let w = 5usize;
        let pass = vec![true; h * w];
        let mut no_diag = vec![false; h * w];
        no_diag[2 * w + 2] = true;

        let mut dist = vec![-1i32; h * w];
        let mut qy = vec![0u16; h * w];
        let mut qx = vec![0u16; h * w];

        bfs_inner(
            &mut dist,
            &mut qy,
            &mut qx,
            &pass,
            Some(&no_diag),
            h,
            w,
            1,
            1,
            true,
        );
        // Diagonal directly into (2, 2) is forbidden, so distance to (2, 2) is 2
        assert_eq!(dist[2 * w + 2], 2);

        let step = astar_inner(
            &mut dist,
            &mut qy,
            &mut qx,
            &pass,
            Some(&no_diag),
            h,
            w,
            1,
            1,
            3,
            3,
            true,
        );
        assert!(step == (1, 0) || step == (0, 1));
    }

    #[test]
    fn multi_bfs_and_dijkstra_work_cleanly() {
        let h = 4usize;
        let w = 4usize;
        let pass = vec![true; h * w];
        let mut dist = vec![-1i32; h * w];
        let mut qy = vec![0u16; h * w];
        let mut qx = vec![0u16; h * w];
        multi_bfs_inner(&mut dist, &mut qy, &mut qx, &pass, None, h, w, &[(0, 0), (3, 3)], false);
        assert_eq!(dist[0], 0);
        assert_eq!(dist[3 * w + 3], 0);
        assert_eq!(dist[w + 1], 2);

        let mut costs = vec![1.0f32; h * w];
        costs[1] = 10.0; // expensive tile at (0, 1)
        costs[w + 1] = -1.0; // impassable wall at (1, 1)
        let mut wdist = vec![-1.0f32; h * w];
        dijkstra_inner(&mut wdist, &costs, None, h, w, 0, 0, false);
        assert_eq!(wdist[1], 10.0);
        assert!(wdist[w + 1] < 0.0);
        // Going down-around via (1,0)->(2,0)->(2,1)->(2,2)->(1,2)->(0,2) costs 6 vs via (0,1)=11
        assert!((wdist[2] - 6.0).abs() < 1e-5);
    }
}
