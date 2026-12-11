use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

const F_CMAP: u16 = 1 << 0;
const F_DOORWAY: u16 = 1 << 4;
const F_OBJECT: u16 = 1 << 5;
const F_MONSTER: u16 = 1 << 6;
const F_TRAP: u16 = 1 << 7;
const F_PASSABLE: u16 = 1 << 8;
const F_HAZARD: u16 = 1 << 9;

#[inline]
fn is_passable_byte(rc: u8) -> bool {
    matches!(rc, b'.' | b'#' | b'>' | b'<' | b'_' | b'{' | b'\\' | b'^')
}

/// Fast zero-allocation in-place floor memory update for (H, W) grids.
#[pyfunction]
#[pyo3(signature = (glyphs, chars, colors, flags_lut, remembered_chars, remembered_glyphs, remembered_colors, door_mask, remembered_obj_glyphs, remembered_trap_glyphs, passable_mask, safe_passable_mask, sy, sx, is_on_stairs_down, stairs_down_glyph = None))]
#[allow(clippy::too_many_arguments)]
pub fn fast_update_floor_memory(
    glyphs: PyReadonlyArray2<i16>,
    chars: PyReadonlyArray2<u8>,
    colors: PyReadonlyArray2<u8>,
    flags_lut: PyReadonlyArray1<u16>,
    mut remembered_chars: PyReadwriteArray2<u8>,
    mut remembered_glyphs: PyReadwriteArray2<i16>,
    mut remembered_colors: PyReadwriteArray2<u8>,
    mut door_mask: PyReadwriteArray2<bool>,
    mut remembered_obj_glyphs: PyReadwriteArray2<i32>,
    mut remembered_trap_glyphs: PyReadwriteArray2<i32>,
    mut passable_mask: PyReadwriteArray2<bool>,
    mut safe_passable_mask: PyReadwriteArray2<bool>,
    sy: i32,
    sx: i32,
    is_on_stairs_down: bool,
    stairs_down_glyph: Option<i16>,
) -> PyResult<()> {
    let shape = glyphs.shape();
    let h = shape[0];
    let w = shape[1];
    let n = h * w;
    if chars.shape() != [h, w]
        || colors.shape() != [h, w]
        || remembered_chars.shape() != [h, w]
        || remembered_glyphs.shape() != [h, w]
        || remembered_colors.shape() != [h, w]
        || door_mask.shape() != [h, w]
        || remembered_obj_glyphs.shape() != [h, w]
        || remembered_trap_glyphs.shape() != [h, w]
        || passable_mask.shape() != [h, w]
        || safe_passable_mask.shape() != [h, w]
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Array shapes do not match in fast_update_floor_memory",
        ));
    }

    let g_sl = glyphs.as_slice()?;
    let c_sl = chars.as_slice()?;
    let col_sl = colors.as_slice()?;
    let lut = flags_lut.as_slice()?;
    let lut_len = lut.len();

    let rc_sl = remembered_chars.as_slice_mut()?;
    let rg_sl = remembered_glyphs.as_slice_mut()?;
    let rcol_sl = remembered_colors.as_slice_mut()?;
    let dm_sl = door_mask.as_slice_mut()?;
    let ro_sl = remembered_obj_glyphs.as_slice_mut()?;
    let rt_sl = remembered_trap_glyphs.as_slice_mut()?;
    let pm_sl = passable_mask.as_slice_mut()?;
    let spm_sl = safe_passable_mask.as_slice_mut()?;

    let hero_idx = if sy >= 0 && (sy as usize) < h && sx >= 0 && (sx as usize) < w {
        Some((sy as usize) * w + (sx as usize))
    } else {
        None
    };

    for i in 0..n {
        let g = g_sl[i];
        let f = if g >= 0 && (g as usize) < lut_len {
            lut[g as usize]
        } else {
            0
        };
        let ch = c_sl[i];
        if (f & F_CMAP) != 0 {
            if ch != 0 && ch != b' ' {
                rc_sl[i] = ch;
            }
            rg_sl[i] = g;
            rcol_sl[i] = col_sl[i];
            dm_sl[i] = (f & F_DOORWAY) != 0;
            ro_sl[i] = 0;
            rt_sl[i] = if (f & F_TRAP) != 0 { g as i32 } else { 0 };
            pm_sl[i] = (f & F_PASSABLE) != 0;
            spm_sl[i] = pm_sl[i] && (f & F_HAZARD) == 0;
        } else if (f & (F_OBJECT | F_MONSTER)) != 0 || hero_idx == Some(i) {
            if rc_sl[i] == 0 || rc_sl[i] == b'+' {
                rc_sl[i] = b'.';
                pm_sl[i] = true;
                spm_sl[i] = rt_sl[i] == 0;
                // Clear unseen/closed-door glyph so Python _recompute_passability stays in sync
                if rg_sl[i] == 2359 || (rg_sl[i] > 0 && dm_sl[i]) {
                    rg_sl[i] = 0;
                }
            } else if rg_sl[i] == 2359 {
                rg_sl[i] = 0;
                pm_sl[i] = is_passable_byte(rc_sl[i]);
                spm_sl[i] = pm_sl[i] && rt_sl[i] == 0;
            }
            if (f & F_OBJECT) != 0 {
                ro_sl[i] = g as i32;
            }
        } else if rg_sl[i] == 0 {
            pm_sl[i] = is_passable_byte(rc_sl[i]);
            spm_sl[i] = pm_sl[i] && rt_sl[i] == 0;
        }
    }

    if is_on_stairs_down {
        if let Some(hi) = hero_idx {
            rc_sl[hi] = b'>';
            if let Some(sdg) = stairs_down_glyph {
                if sdg > 0 {
                    rg_sl[hi] = sdg;
                }
            }
            dm_sl[hi] = false;
            pm_sl[hi] = true;
            spm_sl[hi] = rt_sl[hi] == 0;
        }
    }

    Ok(())
}

/// Scans (H, W) `glyphs` using `exit_lut` and returns all `(y, x, glyph)` exit coordinates.
#[pyfunction]
pub fn fast_extract_exits(
    glyphs: PyReadonlyArray2<i16>,
    exit_lut: PyReadonlyArray1<bool>,
) -> PyResult<Vec<(usize, usize, i16)>> {
    let shape = glyphs.shape();
    let h = shape[0];
    let w = shape[1];
    let g_sl = glyphs.as_slice()?;
    let lut = exit_lut.as_slice()?;
    let lut_len = lut.len();
    let mut exits = Vec::new();
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let g = g_sl[row_off + x];
            if g >= 0 && (g as usize) < lut_len && lut[g as usize] {
                exits.push((y, x, g));
            }
        }
    }
    Ok(exits)
}

/// Computes boolean (H, W) mask of known or currently visible traps in a single Rust pass.
#[pyfunction]
pub fn fast_trap_mask<'py>(
    py: Python<'py>,
    remembered_trap_glyphs: PyReadonlyArray2<'py, i32>,
    glyphs: PyReadonlyArray2<'py, i16>,
    is_trap_lut: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let shape = glyphs.shape();
    let h = shape[0];
    let w = shape[1];
    if remembered_trap_glyphs.shape() != [h, w] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "fast_trap_mask shape mismatch: glyphs={:?}, remembered_trap_glyphs={:?}",
            shape,
            remembered_trap_glyphs.shape()
        )));
    }
    let n = h * w;
    let py_arr = unsafe { PyArray2::new_bound(py, [h, w], false) };
    let out = unsafe { py_arr.as_slice_mut()? };

    let rt_sl = remembered_trap_glyphs.as_slice()?;
    let g_sl = glyphs.as_slice()?;
    let lut = is_trap_lut.as_slice()?;
    let lut_len = lut.len();

    for i in 0..n {
        let g = g_sl[i];
        let vis_trap = g >= 0 && (g as usize) < lut_len && lut[g as usize];
        out[i] = rt_sl[i] > 0 || vis_trap;
    }
    Ok(py_arr)
}

fn unexplored_frontier_inner(
    out: &mut [bool],
    _vis: &[bool],
    pass: &[bool],
    rchars: &[u8],
    closed_door: Option<&[bool]>,
    h: usize,
    w: usize,
    include_doors: bool,
) {
    out.fill(false);
    let dys: [isize; 8] = [-1, 1, 0, 0, -1, -1, 1, 1];
    let dxs: [isize; 8] = [0, 0, -1, 1, -1, 1, -1, 1];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !pass[idx] {
                continue;
            }
            for d in 0..8 {
                let ny = y as isize + dys[d];
                let nx = x as isize + dxs[d];
                if ny >= 0 && (ny as usize) < h && nx >= 0 && (nx as usize) < w {
                    let nidx = (ny as usize) * w + (nx as usize);
                    let borders_unseen = rchars[nidx] == 0 || rchars[nidx] == b' ';
                    let borders_door = include_doors
                        && match closed_door {
                            Some(dm) => dm[nidx],
                            None => rchars[nidx] == b'+',
                        };
                    if borders_unseen || borders_door {
                        out[idx] = true;
                        break;
                    }
                }
            }
        }
    }
}

/// Computes boolean (H, W) mask of passable boundary tiles bordering unseen tiles
/// (or closed doors when `include_doors` is true, gated on `closed_door_mask` when provided).
#[pyfunction]
#[pyo3(signature = (visited, passable, remembered_chars, include_doors, closed_door_mask = None))]
pub fn fast_unexplored_frontier_mask<'py>(
    py: Python<'py>,
    visited: PyReadonlyArray2<'py, bool>,
    passable: PyReadonlyArray2<'py, bool>,
    remembered_chars: PyReadonlyArray2<'py, u8>,
    include_doors: bool,
    closed_door_mask: Option<PyReadonlyArray2<'py, bool>>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let shape = passable.shape();
    let h = shape[0];
    let w = shape[1];
    if visited.shape() != [h, w] || remembered_chars.shape() != [h, w] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "fast_unexplored_frontier_mask shape mismatch: passable={:?}, visited={:?}, remembered_chars={:?}",
            shape,
            visited.shape(),
            remembered_chars.shape()
        )));
    }
    if let Some(ref dm) = closed_door_mask {
        if dm.shape() != [h, w] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "fast_unexplored_frontier_mask shape mismatch: passable={:?}, closed_door_mask={:?}",
                shape,
                dm.shape()
            )));
        }
    }
    let py_arr = unsafe { PyArray2::new_bound(py, [h, w], false) };
    let out = unsafe { py_arr.as_slice_mut()? };

    let vis = visited.as_slice()?;
    let pass = passable.as_slice()?;
    let rchars = remembered_chars.as_slice()?;
    let dm_slice = match closed_door_mask.as_ref() {
        Some(dm) => Some(dm.as_slice()?),
        None => None,
    };

    unexplored_frontier_inner(out, vis, pass, rchars, dm_slice, h, w, include_doors);
    Ok(py_arr)
}

#[cfg(test)]
mod tests {
    use super::unexplored_frontier_inner;

    #[test]
    fn frontier_ignores_lit_interior_and_spellbooks() {
        // 5x5 lit room: walls around border (pass=false, rchar='#'), interior '.' (pass=true),
        // spellbook at (2, 3) has rchar='+' with closed_door[2, 3] == false.
        let h = 5;
        let w = 5;
        let vis = vec![false; h * w];
        let mut pass = vec![false; h * w];
        let mut rchars = vec![b'#'; h * w];
        let mut closed_door = vec![false; h * w];

        for y in 1..4 {
            for x in 1..4 {
                pass[y * w + x] = true;
                rchars[y * w + x] = b'.';
            }
        }
        // Spellbook '+' on a floor tile — NOT a closed door
        rchars[2 * w + 3] = b'+';

        let mut out = vec![false; h * w];
        unexplored_frontier_inner(
            &mut out,
            &vis,
            &pass,
            &rchars,
            Some(&closed_door),
            h,
            w,
            true,
        );
        // No unseen tiles and no true closed doors -> 0 frontier tiles
        assert!(out.iter().all(|&b| !b));

        // Now mark (0, 2) as unseen (open corridor mouth) and (2, 4) as a true closed door
        rchars[0 * w + 2] = 0;
        closed_door[2 * w + 4] = true;
        unexplored_frontier_inner(
            &mut out,
            &vis,
            &pass,
            &rchars,
            Some(&closed_door),
            h,
            w,
            true,
        );
        // (1, 1), (1, 2), (1, 3) border unseen (0, 2); (1, 3), (2, 3), (3, 3) border door (2, 4)
        assert!(out[1 * w + 2]);
        assert!(out[2 * w + 3]);
        assert!(!out[2 * w + 1]); // interior tile away from unseen & door stays false

        // With include_doors = false, door-only neighbors drop out
        unexplored_frontier_inner(
            &mut out,
            &vis,
            &pass,
            &rchars,
            Some(&closed_door),
            h,
            w,
            false,
        );
        assert!(out[1 * w + 2]);
        assert!(!out[2 * w + 3]);
    }
}
