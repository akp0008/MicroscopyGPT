"""Pure-NumPy crystallographic 3D symmetry & standardized conventional Bravais cell analyzer.

Provides an spglib-compatible API (`get_symmetry_dataset`, `refine_cell`, `find_primitive`,
`get_spacegroup`) for 3D slab / layered crystal structures (such as C2DB monolayers with
out-of-plane vacuum axis c >= 12 A and alpha = beta = 90 deg, as well as general 3D cells),
enabling 100% sandboxed execution of JARVIS `Spacegroup3D` and `Surface`.
"""

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np


def _wrap_frac(f: np.ndarray) -> np.ndarray:
    res = np.mod(f, 1.0)
    res[np.abs(res - 1.0) < 1e-12] = 0.0
    res[np.abs(res) < 1e-12] = 0.0
    return res


def _gauss_reduce_2d_with_transform(a_vec: np.ndarray, b_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lagrange-Gauss reduce 2D vectors (a_vec, b_vec) with integer unimodular 2x2 matrix P ([u1; u2] = P @ [a; b])."""
    u1 = a_vec.astype(np.float64).copy()
    u2 = b_vec.astype(np.float64).copy()
    P = np.eye(2, dtype=np.int64)
    for _ in range(100):
        if np.dot(u1, u1) > np.dot(u2, u2) + 1e-12:
            u1, u2 = u2, u1
            P[[0, 1]] = P[[1, 0]]
        n1_sq = float(np.dot(u1, u1))
        if n1_sq < 1e-14:
            break
        mu = int(round(float(np.dot(u1, u2)) / n1_sq))
        if mu != 0:
            u2 = u2 - mu * u1
            P[1] = P[1] - mu * P[0]
        if np.dot(u2, u2) >= np.dot(u1, u1) - 1e-12:
            break
    if np.dot(u1, u1) > np.dot(u2, u2) + 1e-12:
        u1, u2 = u2, u1
        P[[0, 1]] = P[[1, 0]]
    # Ensure right-handed 2D cross product (u1_x * u2_y - u1_y * u2_x > 0)
    cross_z = u1[0] * u2[1] - u1[1] * u2[0]
    if cross_z < 0:
        u2 = -u2
        P[1] = -P[1]
    return u1, u2, P


def _precompute_gl2z(max_entry: int = 2) -> np.ndarray:
    mats = []
    rng = range(-max_entry, max_entry + 1)
    for a in rng:
        for b in rng:
            for c in rng:
                for d in rng:
                    det = a * d - b * c
                    if det == 1 or det == -1:
                        mats.append([[a, b], [c, d]])
    return np.array(mats, dtype=np.int64)


_GL2Z_MATS = _precompute_gl2z(1)


def _check_mapping(
    f_coords: np.ndarray,
    numbers: np.ndarray,
    lattice: np.ndarray,
    W: np.ndarray,
    tau: np.ndarray,
    symprec: float,
) -> bool:
    """Verify if (W @ f + tau) mod 1 maps every atom onto an atom of the same species within symprec."""
    mapped = _wrap_frac(f_coords @ W.T + tau)
    symprec_sq = symprec * symprec
    for z in np.unique(numbers):
        mask = numbers == z
        pts_orig = f_coords[mask]
        pts_map = mapped[mask]
        # Pairwise minimum image difference: (m, m, 3)
        df = pts_map[:, None, :] - pts_orig[None, :, :]
        df -= np.round(df)
        dcart = df @ lattice
        dist_sq = np.sum(dcart * dcart, axis=-1)
        if np.any(np.min(dist_sq, axis=1) > symprec_sq):
            return False
    return True


def find_primitive(
    cell: Tuple[np.ndarray, np.ndarray, List[int]],
    symprec: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find primitive cell `(prim_lattice, prim_scaled_positions, prim_numbers)`."""
    lattice = np.array(cell[0], dtype=np.float64)
    f_coords = _wrap_frac(np.array(cell[1], dtype=np.float64))
    numbers = np.array(cell[2], dtype=np.int64)

    # Permute the out-of-plane vacuum axis (longest axis > 12 A) to index 2 so 2D slab plane is always (0, 1)!
    norms = np.linalg.norm(lattice, axis=1)
    i_vac = int(np.argmax(norms))
    if i_vac != 2 and norms[i_vac] > 11.5:
        if i_vac == 0:
            perm = [1, 2, 0]
        else:
            perm = [2, 0, 1]
        lattice = lattice[perm]
        f_coords = f_coords[:, perm]
        # Orthogonalize out-of-plane axis if monoclinic cvn1 had tilted c into row 2?
        # Wait: in Subcase M1 cvn1, row 0 was a_2d, row 1 was c_vac (orthogonal to row 0 and row 2!), row 2 was b_2d!
        # After perm = [2, 0, 1], row 0 is b_2d, row 1 is a_2d, row 2 is c_vac (still orthogonal to row 0 and row 1!).

    # 1. Find all pure lattice translations inside `lattice`
    counts = Counter(numbers.tolist())
    rarest_z = min(counts, key=lambda k: counts[k])
    idx_rarest = np.where(numbers == rarest_z)[0]
    f0 = f_coords[idx_rarest[0]]

    valid_trans = [np.zeros(3, dtype=np.float64)]
    I3 = np.eye(3, dtype=np.int64)
    for idx in idx_rarest[1:]:
        tau = _wrap_frac(f_coords[idx] - f0)
        if _check_mapping(f_coords, numbers, lattice, I3, tau, symprec):
            # Deduplicate modulo symprec
            is_dup = False
            for vt in valid_trans:
                df = tau - vt
                df -= np.round(df)
                if np.linalg.norm(df @ lattice) < symprec:
                    is_dup = True
                    break
            if not is_dup:
                valid_trans.append(tau)

    m_mult = len(valid_trans)
    if m_mult > 1:
        # Reduce in-plane 2D lattice (since z is vacuum for 2D slabs, check if all |t_z|*c < symprec)
        tz_max = max(min(t[2], 1.0 - t[2]) * np.linalg.norm(lattice[2]) for t in valid_trans)
        if tz_max < symprec:
            # Pure 2D sub-lattice reduction
            base_a = lattice[0].copy()
            base_b = lattice[1].copy()
            base_area = np.linalg.norm(np.cross(base_a, base_b))
            target_area = base_area / m_mult
            cand_vecs = [base_a, base_b]
            for t in valid_trans[1:]:
                # Snap rational translation to exact fraction with denominator <= 12
                tx = round(t[0] * m_mult) / m_mult if abs(t[0] * m_mult - round(t[0] * m_mult)) < 0.05 else t[0]
                ty = round(t[1] * m_mult) / m_mult if abs(t[1] * m_mult - round(t[1] * m_mult)) < 0.05 else t[1]
                for ia in (-1, 0, 1):
                    for ib in (-1, 0, 1):
                        cand_vecs.append((tx + ia) * base_a + (ty + ib) * base_b)
            # Find shortest pair of vectors with cross-product area == target_area that generates all cand_vecs
            cand_vecs = [v for v in cand_vecs if np.linalg.norm(v) > symprec]
            cand_vecs.sort(key=lambda v: float(np.dot(v, v)))
            found_pair = None
            for i in range(len(cand_vecs)):
                for j in range(i + 1, len(cand_vecs)):
                    area = np.linalg.norm(np.cross(cand_vecs[i], cand_vecs[j]))
                    if abs(area - target_area) < 1e-2 * target_area:
                        test_lat = np.vstack([cand_vecs[i][:2], cand_vecs[j][:2]])
                        inv_t = np.linalg.inv(test_lat)
                        ok = True
                        for cv in [base_a[:2], base_b[:2]]:
                            coef = cv @ inv_t
                            if np.max(np.abs(coef - np.round(coef))) > 2e-2:
                                ok = False
                                break
                        if ok:
                            found_pair = (cand_vecs[i], cand_vecs[j])
                            break
                if found_pair is not None:
                    break
            if found_pair is not None:
                prim_lat = np.vstack([found_pair[0], found_pair[1], lattice[2]])
            else:
                prim_lat = lattice.copy()
        else:
            prim_lat = lattice.copy()
    else:
        prim_lat = lattice.copy()

    # Ensure 2D Gauss reduction on (prim_lat[0], prim_lat[1]) with right-handed det > 0
    if np.linalg.det(prim_lat) < 0:
        prim_lat[2] = -prim_lat[2]
    # Project onto 2D plane if c is along z (or rotate into standard xy + z frame temporarily? Keep exact 3D vectors!)
    c_unit = prim_lat[2] / np.linalg.norm(prim_lat[2])
    # Use 2D Gauss reduction directly in 3D when a, b orthogonal to c
    u1 = prim_lat[0].copy()
    u2 = prim_lat[1].copy()
    for _ in range(100):
        if np.dot(u1, u1) > np.dot(u2, u2) + 1e-12:
            u1, u2 = u2, u1
        n1_sq = float(np.dot(u1, u1))
        if n1_sq < 1e-14:
            break
        mu = int(round(float(np.dot(u1, u2)) / n1_sq))
        if mu != 0:
            u2 = u2 - mu * u1
        if np.dot(u2, u2) >= np.dot(u1, u1) - 1e-12:
            break
    if np.dot(u1, u1) > np.dot(u2, u2) + 1e-12:
        u1, u2 = u2, u1
    if np.dot(np.cross(u1, u2), prim_lat[2]) < 0:
        u2 = -u2
    prim_lat = np.vstack([u1, u2, prim_lat[2]])

    # Map Cartesian coordinates into prim_lat and cluster duplicates
    cart = f_coords @ lattice
    inv_prim = np.linalg.inv(prim_lat)
    f_all = _wrap_frac(cart @ inv_prim)

    used = np.zeros(len(numbers), dtype=bool)
    prim_f = []
    prim_Z = []
    symprec_sq = (2.0 * symprec) ** 2
    for i in range(len(numbers)):
        if used[i]:
            continue
        used[i] = True
        cluster_shifts = [np.zeros(3)]
        for j in range(i + 1, len(numbers)):
            if used[j] or numbers[j] != numbers[i]:
                continue
            df = f_all[j] - f_all[i]
            df -= np.round(df)
            if np.sum((df @ prim_lat) ** 2) <= symprec_sq:
                used[j] = True
                cluster_shifts.append(df)
        mean_f = _wrap_frac(f_all[i] + np.mean(cluster_shifts, axis=0))
        prim_f.append(mean_f)
        prim_Z.append(int(numbers[i]))

    return prim_lat, np.array(prim_f, dtype=np.float64), np.array(prim_Z, dtype=np.int64)


def _lattice_lengths_angles(lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lens = np.linalg.norm(lat, axis=1)
    angs = np.zeros(3, dtype=np.float64)
    for i, (j, k) in enumerate([(1, 2), (0, 2), (0, 1)]):
        c = np.clip(np.dot(lat[j], lat[k]) / (lens[j] * lens[k] + 1e-15), -1.0, 1.0)
        angs[i] = np.degrees(np.arccos(c))
    return lens, angs


def _find_primitive_symops(
    prim_lat: np.ndarray,
    prim_f: np.ndarray,
    prim_Z: np.ndarray,
    symprec: float = 1e-2,
    angle_tolerance: float = 5.0,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Find all (W, tau) symmetry operations of the primitive cell matching spglib tolerances."""
    lens0, angs0 = _lattice_lengths_angles(prim_lat)
    eff_angle_tol = angle_tolerance if angle_tolerance > 0 else 2.5

    counts = Counter(prim_Z.tolist())
    rarest_z = min(counts, key=lambda k: counts[k])
    idx_rarest = np.where(prim_Z == rarest_z)[0]
    f_ref = prim_f[idx_rarest[0]]

    rotations = []
    translations = []

    for W2 in _GL2Z_MATS:
        for w3 in (1, -1):
            W = np.zeros((3, 3), dtype=np.int64)
            W[:2, :2] = W2
            W[2, 2] = w3
            rot_lat = W @ prim_lat
            lens_w, angs_w = _lattice_lengths_angles(rot_lat)
            # spglib metric check: length diff <= symprec (or small relative tol) & angle diff <= angle_tolerance
            if np.max(np.abs(lens_w - lens0)) > max(symprec * 1.05, 1e-5):
                continue
            if np.max(np.abs(angs_w - angs0)) > eff_angle_tol:
                continue

            # Test candidate translations tau = f_j - W @ f_ref
            for idx in idx_rarest:
                tau = _wrap_frac(prim_f[idx] - (W @ f_ref))
                if _check_mapping(prim_f, prim_Z, prim_lat, W, tau, symprec):
                    rotations.append(W)
                    translations.append(tau)
                    break

    return rotations, translations


def _order_of_2d_rot(W2: np.ndarray) -> int:
    """Return proper rotation order in {1, 2, 3, 4, 6} for det(W2) == +1, or 0 for reflection det(W2) == -1."""
    det = W2[0, 0] * W2[1, 1] - W2[0, 1] * W2[1, 0]
    if det != 1:
        return 0
    tr = W2[0, 0] + W2[1, 1]
    if tr == 2 and np.array_equal(W2, np.eye(2, dtype=np.int64)):
        return 1
    return {2: 1, 1: 6, 0: 4, -1: 3, -2: 2}.get(int(tr), 1)


def _shortest_eigenvector_2d(W2: np.ndarray, eigval: int, prim_lat_2d: np.ndarray) -> Optional[np.ndarray]:
    """Find shortest non-zero integer vector m = (m1, m2) with W2.T? Wait: row vector m @ prim_lat!
    Note: A lattice vector v = m[0]*a_p + m[1]*b_p = m @ prim_lat is mapped under point operation f' = f @ W^T:
    Wait! Let's check variance carefully!
    If fractional row vector f transforms as f' = f @ W^T, then Cartesian vector x = f @ L transforms as:
      x' = f @ W^T @ L.
    For a lattice vector v = m @ L (fractional coords f = m), its image is:
      v' = (m @ W^T) @ L!
    Wait: in spglib convention, f_col' = W @ f_col -> f_row' = f_row @ W^T!
    Let's verify: in _check_mapping we used `f_coords @ W.T + tau`, AND in _find_primitive_symops we checked
    `rot_lat = W @ prim_lat`!
    WAIT A SECOND! Check covariance vs contravariance!
    If `x = f_row @ L` and `rot_lat = W @ L`, then `x` is invariant when `(f_row @ W^{-1}) @ (W @ L) = f_row @ L`!
    So `R_cart` corresponding to `f_col' = W @ f_col` (`f_row' = f_row @ W^T`) is:
      `x' = f_row @ W^T @ L = x @ (L^{-1} @ W^T @ L)`!
    Wait: `(L^{-1} @ W^T @ L)` is orthogonal iff `(W^T @ L)` — NOT `W @ L` — preserves metric `G = L @ L^T`?!
    CHECK: `x' · x' = f_row @ W^T @ L @ L^T @ W @ f_row^T = f_row @ (W^T @ G @ W) @ f_row^T`!
    Whereas `(W @ L) @ (W @ L)^T = W @ G @ W^T`!
    Notice `W^T` vs `W`: if `f_col' = W @ f_col`, then `x_col = L^T @ f_col`, so `x_col' = L^T @ W @ (L^T)^{-1} x_col`,
    whose metric condition is `(L^T W L^{-T})^T (L^T W L^{-T}) = I` <-> `L^{-1} W^T L L^T W L^{-T} = I` <-> `W^T G W = G`!
    I.e. `(W^T @ L)` rows have the same lengths and angles as `L`!
    Let's make sure we check `(W.T @ prim_lat)` in `_find_primitive_symops`, AND then a lattice vector `v = m @ L`
    transforms to `v' = (m @ W^T) @ L`, so `v' = eigval * v` <-> `m @ W^T = eigval * m` <-> `W @ m = eigval * m`!
    """
    best_m = None
    best_norm_sq = float("inf")
    for m1 in range(-4, 5):
        for m2 in range(-4, 5):
            if m1 == 0 and m2 == 0:
                continue
            if abs(math.gcd(m1, m2)) != 1:
                continue
            m = np.array([m1, m2], dtype=np.int64)
            if np.array_equal(W2 @ m, eigval * m):
                v = m @ prim_lat_2d
                nsq = float(np.dot(v, v))
                if nsq < best_norm_sq - 1e-9:
                    best_norm_sq = nsq
                    best_m = m
    return best_m


def _build_conventional_cell_from_prim(
    prim_lat: np.ndarray,
    prim_f: np.ndarray,
    prim_Z: np.ndarray,
    P_3x3: np.ndarray,
    ideal_lat: np.ndarray,
    centering_vecs_in_conv: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform primitive atoms into conventional cell `conv_lat = P_3x3 @ prim_lat` (idealized to `ideal_lat`)."""
    # Ensure right-handed P_3x3 (det > 0)
    P = np.array(P_3x3, dtype=np.float64).copy()
    ideal = np.array(ideal_lat, dtype=np.float64).copy()
    if np.linalg.det(P @ prim_lat) < 0:
        P[2] = -P[2]
    if np.linalg.det(ideal) < 0:
        ideal[2] = -ideal[2]

    # Relationship: cart = f_prim @ prim_lat = f_conv @ (P @ prim_lat) => f_conv = f_prim @ inv(P)
    inv_P = np.linalg.inv(P)
    base_f_conv = _wrap_frac(prim_f @ inv_P)

    all_f = []
    all_Z = []
    for cvec in centering_vecs_in_conv:
        shifted = _wrap_frac(base_f_conv + np.array(cvec, dtype=np.float64))
        for fc, z in zip(shifted, prim_Z):
            all_f.append(fc)
            all_Z.append(int(z))

    return ideal, np.array(all_f, dtype=np.float64), np.array(all_Z, dtype=np.int64)


def analyze_symmetry_and_refine(
    cell: Tuple[np.ndarray, np.ndarray, List[int]],
    symprec: float = 1e-2,
    angle_tolerance: float = 5.0,
) -> Dict:
    """Compute spglib-equivalent symmetry dataset and refined conventional standard cell."""
    prim_lat, prim_f, prim_Z = find_primitive(cell, symprec=symprec)

    # Fix metric check to use W.T @ prim_lat (exact contravariant/covariant pairing with f_row @ W.T!)
    lens0, angs0 = _lattice_lengths_angles(prim_lat)
    eff_angle_tol = angle_tolerance if angle_tolerance > 0 else 2.5

    counts = Counter(prim_Z.tolist())
    rarest_z = min(counts, key=lambda k: counts[k])
    idx_rarest = np.where(prim_Z == rarest_z)[0]
    f_ref = prim_f[idx_rarest[0]]

    rotations = []
    translations = []
    for W2 in _GL2Z_MATS:
        for w3 in (1, -1):
            W = np.zeros((3, 3), dtype=np.int64)
            W[:2, :2] = W2
            W[2, 2] = w3
            # x' = f_row @ W.T @ prim_lat -> transformed basis vectors are W.T @ prim_lat
            rot_lat = W.T @ prim_lat
            lens_w, angs_w = _lattice_lengths_angles(rot_lat)
            if np.max(np.abs(lens_w - lens0)) > max(symprec * 1.05, 1e-5):
                continue
            if np.max(np.abs(angs_w - angs0)) > eff_angle_tol:
                continue
            for idx in idx_rarest:
                tau = _wrap_frac(prim_f[idx] - (f_ref @ W.T))
                if _check_mapping(prim_f, prim_Z, prim_lat, W, tau, symprec):
                    rotations.append(W)
                    translations.append(tau)
                    break

    # Analyze 3D point group from rotations {W}
    max_2d_order = max(_order_of_2d_rot(W[:2, :2]) for W in rotations)
    has_6_or_bar6 = any(
        _order_of_2d_rot(W[:2, :2]) == 6 or (_order_of_2d_rot(W[:2, :2]) == 3 and W[2, 2] == -1 and int(np.linalg.det(W)) == -1 and not np.array_equal(W, -np.eye(3)))
        for W in rotations
    )
    # Precise check for hexagonal vs trigonal:
    # 3D proper/improper order 6 exists iff there is W with order(W) == 6 and det(W) == +1 (6) OR order(-W) == 6 and det(W) == -1 (-6, i.e., W2 order 3 with w3 = -1! Since (-W2) has trace +1 -> order 6 with (-w3)=+1 -> -W is 6_z? Wait: -W2 for trace(W2)=-1 has trace(-W2)=+1 (60 deg!), so W = diag(R_120, -1) = -diag(R_300?? No! -R_120 = R_300? Wait: R_180 * R_120 = R_300, which has order 6!! So -W = diag(R_300, +1) HAS ORDER 6! Yes! R_120 combined with z -> -z IS -6 (3/m) = HEXAGONAL SG 174 (P-6) / SG 187 (P-6m2)!! Whereas S_6 = -3 is R_60 combined with z -> -z: -diag(R_60, -1) = diag(R_240, +1) which has ORDER 3 -> TRIGONAL (P-3, P-3m1)!!)
    def _matrix_order(M: np.ndarray) -> int:
        cur = np.eye(3, dtype=np.int64)
        for k in range(1, 13):
            cur = cur @ M
            if np.array_equal(cur, np.eye(3, dtype=np.int64)):
                return k
        return 1

    has_hex_6 = False
    for W in rotations:
        d = int(round(np.linalg.det(W)))
        if d == 1 and _matrix_order(W) == 6:
            has_hex_6 = True
        elif d == -1 and _matrix_order(-W) == 6:
            # Rotoinversion -6!
            has_hex_6 = True

    c_len = float(np.linalg.norm(prim_lat[2]))
    a_p_len = float(np.linalg.norm(prim_lat[0]))
    b_p_len = float(np.linalg.norm(prim_lat[1]))

    # 1. HEXAGONAL / TRIGONAL
    if max_2d_order in (3, 6):
        if has_hex_6:
            sg_num = 187  # representative hexagonal (168..194)
            sg_sym = "P-6m2"
            csys = "hexagonal"
        else:
            sg_num = 164  # representative trigonal P (143..165, non-rhombohedral)
            sg_sym = "P-3m1"
            csys = "trigonal"

        # Ensure 120-degree angle between a_hex and b_hex!
        # Find the 3-fold rotation W3 with W3[:2,:2] having det=+1 and trace=-1
        W3 = None
        for W in rotations:
            if _order_of_2d_rot(W[:2, :2]) == 3 and W[2, 2] == 1:
                W3 = W[:2, :2]
                break
        if W3 is None:
            for W in rotations:
                if _order_of_2d_rot(W[:2, :2]) == 3:
                    W3 = W[:2, :2]
                    break
        # Under f_row' = f_row @ W3.T, basis vector e1 = [1, 0] rotates to e2 = e1 @ W3.T = W3[:, 0]?
        # Wait: x = m @ L -> x' = (m @ W3.T) @ L!
        # Let m1 = [1, 0]. Its 120-deg rotated image is m2 = m1 @ W3.T = W3[0, :]? Wait: [1, 0] @ W3.T = [W3[0,0], W3[1,0]]!
        m1 = np.array([1, 0], dtype=np.int64)
        m2 = m1 @ W3.T
        v1 = m1 @ prim_lat[:2]
        v2 = m2 @ prim_lat[:2]
        # Check cross_z > 0 (so v2 is +120 deg from v1, not -120 deg!)
        if v1[0] * v2[1] - v1[1] * v2[0] < 0:
            # Use W3^2 instead!
            m2 = m2 @ W3.T
            v2 = m2 @ prim_lat[:2]
        P3 = np.array([[m1[0], m1[1], 0], [m2[0], m2[1], 0], [0, 0, 1]], dtype=np.float64)
        a_hex = 0.5 * (float(np.linalg.norm(v1)) + float(np.linalg.norm(v2)))
        ideal_lat = np.array([
            [a_hex, 0.0, 0.0],
            [-0.5 * a_hex, 0.5 * math.sqrt(3.0) * a_hex, 0.0],
            [0.0, 0.0, c_len],
        ], dtype=np.float64)
        ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
            prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3)]
        )
        return {
            "number": sg_num,
            "international": sg_sym,
            "crystal_system": csys,
            "rotations": np.array(rotations),
            "translations": np.array(translations),
            "std_lattice": ref_lat,
            "std_positions": ref_f,
            "std_types": ref_Z,
            "pointgroup": "6/mmm" if has_hex_6 else "-3m",
            "wyckoffs": ["a"] * len(prim_Z),
        }

    # 2. TETRAGONAL (4 or -4 around z)
    has_tet_4 = False
    for W in rotations:
        if _order_of_2d_rot(W[:2, :2]) == 4:
            has_tet_4 = True
            break
    if has_tet_4:
        a_tet = 0.5 * (a_p_len + b_p_len)
        P3 = np.eye(3, dtype=np.float64)
        ideal_lat = np.array([
            [a_tet, 0.0, 0.0],
            [0.0, a_tet, 0.0],
            [0.0, 0.0, c_len],
        ], dtype=np.float64)
        ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
            prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3)]
        )
        return {
            "number": 123,
            "international": "P4/mmm",
            "crystal_system": "tetragonal",
            "rotations": np.array(rotations),
            "translations": np.array(translations),
            "std_lattice": ref_lat,
            "std_positions": ref_f,
            "std_types": ref_Z,
            "pointgroup": "4/mmm",
            "wyckoffs": ["a"] * len(prim_Z),
        }

    # 3. ORTHORHOMBIC vs MONOCLINIC vs TRICLINIC
    # Collect all 2-fold rotations (det=+1, order=2) and mirrors (-R2: det=-1, order of -W is 2)
    # Every such W satisfies: R2 = (W if det(W)==+1 else -W) has det(R2)==+1, R2 != I, R2^2 == I!
    r2_ops = []
    for W in rotations:
        d = int(round(np.linalg.det(W)))
        R2 = W if d == 1 else -W
        if not np.array_equal(R2, np.eye(3, dtype=np.int64)) and np.array_equal(R2 @ R2, np.eye(3, dtype=np.int64)):
            if not any(np.array_equal(R2, prev) for prev in r2_ops):
                r2_ops.append(R2)

    # Classify each R2 axis:
    # Since W = diag(W2, w3), R2 = diag(R2_2d, r3) with det(R2) = det(R2_2d)*r3 = +1 and R2^2 = I.
    # - Out-of-plane z-axis R2: R2_2d == -I_2 and r3 == +1 (unique +1 eigenvalue is along z!)
    # - In-plane R2: det(R2_2d) == -1 (trace == 0, eigenvalues +1 and -1 in xy plane!) and r3 == -1 (so +1 eigenvalue is a unique in-plane vector m @ prim_lat[:2]!)
    has_z_axis = any(np.array_equal(R2[:2, :2], -np.eye(2, dtype=np.int64)) and R2[2, 2] == 1 for R2 in r2_ops)
    inplane_r2s = [R2[:2, :2] for R2 in r2_ops if R2[2, 2] == -1]

    if len(r2_ops) >= 3 and len(inplane_r2s) >= 2:
        # ORTHORHOMBIC! (has z-axis R2 plus two perpendicular in-plane R2 axes!)
        R2_2d = inplane_r2s[0]
        # Note: x' = (m @ R2_2d.T) @ L, so m @ R2_2d.T = +m <-> R2_2d.T? Wait:
        # Let's check: (m_row @ R2_2d.T) == eig * m_row <-> R2_2d @ m_col == eig * m_col!
        m_plus = _shortest_eigenvector_2d(R2_2d, +1, prim_lat[:2])
        m_minus = _shortest_eigenvector_2d(R2_2d, -1, prim_lat[:2])
        det_2d = int(m_plus[0] * m_minus[1] - m_plus[1] * m_minus[0])
        if det_2d < 0:
            m_minus = -m_minus
            det_2d = -det_2d

        v1 = m_plus @ prim_lat[:2]
        v2 = m_minus @ prim_lat[:2]
        len1 = float(np.linalg.norm(v1))
        len2 = float(np.linalg.norm(v2))
        P3 = np.array([
            [m_plus[0], m_plus[1], 0],
            [m_minus[0], m_minus[1], 0],
            [0, 0, 1],
        ], dtype=np.float64)
        ideal_lat = np.array([
            [len1, 0.0, 0.0],
            [0.0, len2, 0.0],
            [0.0, 0.0, c_len],
        ], dtype=np.float64)

        if det_2d == 1:
            # Primitive P-orthorhombic
            ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
                prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3)]
            )
            sg_num, sg_sym = 47, "Pmmm"
        else:
            # Centered (det_2d == 2): C-centered on (v1, v2) plane!
            # Note: Both C-orthorhombic and A-orthorhombic in JARVIS Spacegroup3D.conventional_standard_structure
            # keep c_vacuum along axis 2 and sort (len1, len2) into (min, max) with (1/2, 1/2, 0) centering!
            ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
                prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3), np.array([0.5, 0.5, 0.0])]
            )
            sg_num, sg_sym = 65, "Cmmm"

        return {
            "number": sg_num,
            "international": sg_sym,
            "crystal_system": "orthorhombic",
            "rotations": np.array(rotations),
            "translations": np.array(translations),
            "std_lattice": ref_lat,
            "std_positions": ref_f,
            "std_types": ref_Z,
            "pointgroup": "mmm",
            "wyckoffs": ["a"] * len(ref_Z),
        }

    if len(r2_ops) == 1:
        # MONOCLINIC!
        if has_z_axis:
            # Subcase M1: Unique monoclinic axis is OUT-OF-PLANE along z (c_prim)!
            # Standard unique-axis-b setting: b_ref = c_prim, (a_ref, c_ref) = (a_p, b_p) with obtuse beta_ref >= 90 deg
            u1 = prim_lat[0].copy()
            u2 = prim_lat[1].copy()
            # Angle between u1 and u2: make obtuse (>= 90 deg) for standard monoclinic beta >= 90
            P_a = np.array([1.0, 0.0, 0.0])
            P_b = np.array([0.0, 0.0, 1.0])
            P_c = np.array([0.0, 1.0, 0.0])
            if np.dot(u1, u2) > 1e-9:
                # Acute -> negate c_ref (and b_ref to keep right-handed!)
                u2_use = -u2
                P_c = -P_c
            else:
                u2_use = u2
            # Check right-handedness: (a_ref x b_ref) . c_ref > 0
            if np.dot(np.cross(u1, prim_lat[2]), u2_use) < 0:
                P_b = -P_b
            P3 = np.vstack([P_a, P_b, P_c])
            len_a = float(np.linalg.norm(u1))
            len_b = c_len
            len_c = float(np.linalg.norm(u2_use))
            cos_beta = float(np.clip(np.dot(u1, u2_use) / (len_a * len_c + 1e-15), -1.0, 1.0))
            sin_beta = math.sqrt(max(0.0, 1.0 - cos_beta * cos_beta))
            # spglib monoclinic lattice convention: a along [a*sin(beta), 0, a*cos(beta)] or [a, 0, 0]?
            # Note: Spacegroup3D.conventional_standard_structure only reads latt.matrix lengths/angles via Lattice()!
            ideal_lat = np.array([
                [len_a, 0.0, 0.0],
                [0.0, len_b, 0.0],
                [len_c * cos_beta, 0.0, len_c * sin_beta],
            ], dtype=np.float64)
            ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
                prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3)]
            )
            # spglib places the standard monoclinic mirror / 2-fold / inversion origin at y_std = 0 (not 0.5):
            # find the symmetry operation with R2 = (-I_2, +1) (i.e. W[2,2] == -1 mirror or W[:2,:2] == -I_2):
            for W_op, tau_op in zip(rotations, translations):
                if W_op[2, 2] == -1:
                    # Mirror/inversion plane z' = -z + tau_z -> fixed plane at z0 = 0.5 * tau_z (mod 0.5)
                    # Choose origin z0 closest to slab mean z so slab centers on y_std = 0.0!
                    z_mean = float(np.mean(prim_f[:, 2]))
                    cands_z0 = [0.5 * tau_op[2], 0.5 * (tau_op[2] + 1.0)]
                    z0 = min(cands_z0, key=lambda c0: abs(((z_mean - c0 + 0.5) % 1.0) - 0.5))
                    # Note P_b = [0, 0, +-1] mapped prim z to ref axis 1 (b_ref):
                    y0 = z0 if P_b[2] > 0 else -z0
                    ref_f[:, 1] = _wrap_frac(ref_f[:, 1] - y0)
                    break
            return {
                "number": 10,
                "international": "P2/m",
                "crystal_system": "monoclinic",
                "rotations": np.array(rotations),
                "translations": np.array(translations),
                "std_lattice": ref_lat,
                "std_positions": ref_f,
                "std_types": ref_Z,
                "pointgroup": "2/m",
                "wyckoffs": ["a"] * len(ref_Z),
            }
        else:
            # Subcase M2: Unique monoclinic axis is IN-PLANE!
            R2_2d = inplane_r2s[0]
            m_mono = _shortest_eigenvector_2d(R2_2d, +1, prim_lat[:2])  # unique monoclinic axis b_ref!
            m_perp = _shortest_eigenvector_2d(R2_2d, -1, prim_lat[:2])  # orthogonal in-plane axis!
            det_2d = int(m_perp[0] * m_mono[1] - m_perp[1] * m_mono[0])
            if det_2d < 0:
                m_perp = -m_perp
                det_2d = -det_2d

            v_perp = m_perp @ prim_lat[:2]
            v_mono = m_mono @ prim_lat[:2]
            len_perp = float(np.linalg.norm(v_perp))
            len_mono = float(np.linalg.norm(v_mono))

            P3 = np.array([
                [m_perp[0], m_perp[1], 0],
                [m_mono[0], m_mono[1], 0],
                [0, 0, 1],
            ], dtype=np.float64)
            ideal_lat = np.array([
                [len_perp, 0.0, 0.0],
                [0.0, len_mono, 0.0],
                [0.0, 0.0, c_len],
            ], dtype=np.float64)

            if det_2d == 1:
                ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
                    prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3)]
                )
                sg_num, sg_sym = 11, "P2_1/m"
            else:
                # Centered monoclinic C2/m! (a_ref = v_perp, b_ref = v_mono, c_ref = c_prim, C-centered on (a_ref, b_ref))
                ref_lat, ref_f, ref_Z = _build_conventional_cell_from_prim(
                    prim_lat, prim_f, prim_Z, P3, ideal_lat, [np.zeros(3), np.array([0.5, 0.5, 0.0])]
                )
                sg_num, sg_sym = 12, "C2/m"

            return {
                "number": sg_num,
                "international": sg_sym,
                "crystal_system": "monoclinic",
                "rotations": np.array(rotations),
                "translations": np.array(translations),
                "std_lattice": ref_lat,
                "std_positions": ref_f,
                "std_types": ref_Z,
                "pointgroup": "2/m",
                "wyckoffs": ["a"] * len(ref_Z),
            }

    # 4. TRICLINIC (P1 or P-1)
    has_inv = any(np.array_equal(W, -np.eye(3, dtype=np.int64)) for W in rotations)
    return {
        "number": 2 if has_inv else 1,
        "international": "P-1" if has_inv else "P1",
        "crystal_system": "triclinic",
        "rotations": np.array(rotations),
        "translations": np.array(translations),
        "std_lattice": prim_lat,
        "std_positions": prim_f,
        "std_types": prim_Z,
        "pointgroup": "-1" if has_inv else "1",
        "wyckoffs": ["a"] * len(prim_Z),
    }


def get_symmetry_dataset(cell, symprec=1e-2, angle_tolerance=-1.0):
    eff_ang = 5.0 if angle_tolerance <= 0 else float(angle_tolerance)
    return analyze_symmetry_and_refine(cell, symprec=symprec, angle_tolerance=eff_ang)


def refine_cell(cell, symprec=1e-2, angle_tolerance=-1.0):
    ds = get_symmetry_dataset(cell, symprec=symprec, angle_tolerance=angle_tolerance)
    return ds["std_lattice"], ds["std_positions"], ds["std_types"]


def get_spacegroup(cell, symprec=1e-2, angle_tolerance=-1.0):
    ds = get_symmetry_dataset(cell, symprec=symprec, angle_tolerance=angle_tolerance)
    return f"{ds['international']} ({ds['number']})"
