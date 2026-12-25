import numpy as np
import argparse
import os
import sys
import glob
import time
import json
from pathlib import Path
import multiprocessing as mp
from multiprocessing import Pool


CHUNK_SIZE = 500
ENERGY_THRESHOLD = 0.99
K_PLOT_MAX = 100
PER_CORE_MEM_MB = 3570
MEM_SAFETY_MARGIN = 1.25


def compute_safe_chunk_size(M_3, per_core_mb=PER_CORE_MEM_MB, safety=MEM_SAFETY_MARGIN):


    avail_bytes = int(per_core_mb * 1024 * 1024 / safety)
    safe_cs = avail_bytes // (M_3 * 4)
    return max(10, safe_cs)


def _get_n_workers(n_workers):
    if n_workers is not None:
        return max(1, n_workers)
    try:
        return min(mp.cpu_count(), 16)
    except NotImplementedError:
        return 4


def _detect_nworkers_auto():
    try:
        return mp.cpu_count()
    except NotImplementedError:
        return None


def detect_file_format(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            first_line = f.readline().strip()
            if first_line.startswith('Title') or first_line.startswith('title'):
                return 'tecplot'
    except UnicodeDecodeError:
        pass
    return 'binary'


def read_frame_binary(filepath):
    header = np.fromfile(filepath, dtype=np.int32, count=2)
    if len(header) < 2:
        raise ValueError(f"Invalid binary file: {filepath}")
    nx, ny = int(header[0]), int(header[1])
    n_points = nx * ny
    dt = np.dtype([('u', np.float32), ('v', np.float32), ('T', np.float32), ('geoD', np.int32)])
    records = np.fromfile(filepath, dtype=dt, offset=8, count=n_points)
    if len(records) != n_points:
        raise ValueError(f"Expected {n_points}, got {len(records)}: {filepath}")
    return (
        records['u'].reshape(ny, nx), records['v'].reshape(ny, nx),
        records['T'].reshape(ny, nx), records['geoD'].reshape(ny, nx), nx, ny
    )


def read_frame_tecplot(filepath):
    data = np.loadtxt(filepath, skiprows=3)
    x, y = data[:, 0].astype(int), data[:, 1].astype(int)
    u_f, v_f, T_f, g_f = data[:, 2], data[:, 3], data[:, 4], data[:, 5].astype(int)
    nx, ny = int(np.max(x)) + 1, int(np.max(y)) + 1
    return u_f.reshape(ny, nx), v_f.reshape(ny, nx), T_f.reshape(ny, nx), g_f.reshape(ny, nx), nx, ny


def read_frame(filepath, file_format=None):
    fmt = file_format or detect_file_format(filepath)
    if fmt == 'binary':
        return read_frame_binary(filepath)
    elif fmt == 'tecplot':
        return read_frame_tecplot(filepath)
    else:
        raise ValueError(f"Unknown format: {fmt}")


def process_frame_rg(u, v, T, geoD, c=1):


    fluid_mask = (geoD == 0)
    rows = np.any(fluid_mask, axis=1)
    cols = np.any(fluid_mask, axis=0)
    r_idx = np.where(rows)[0]
    c_idx = np.where(cols)[0]
    r_min, r_max = r_idx[0], r_idx[-1]
    c_min, c_max = c_idx[0], c_idx[-1]

    u_f = u[r_min:r_max + 1, c_min:c_max + 1]
    v_f = v[r_min:r_max + 1, c_min:c_max + 1]
    T_f = T[r_min:r_max + 1, c_min:c_max + 1]
    g_f = geoD[r_min:r_max + 1, c_min:c_max + 1]


    if c > 1:
        H, W = u_f.shape
        H_new, W_new = H // c, W // c

        u_f = u_f.reshape(H_new, c, W_new, c).mean(axis=(1, 3)).astype(np.float32)
        v_f = v_f.reshape(H_new, c, W_new, c).mean(axis=(1, 3)).astype(np.float32)
        T_f = T_f.reshape(H_new, c, W_new, c).mean(axis=(1, 3)).astype(np.float32)
        g_f = g_f.reshape(H_new, c, W_new, c).min(axis=(1, 3)).astype(np.int32)

    nx, ny = u_f.shape[1], u_f.shape[0]
    return u_f, v_f, T_f, g_f, nx, ny


apply_rg_pooling = process_frame_rg


def get_thermal_files_sorted(flow_dir):
    files = []
    for ext in ('*.bin', '*.dat'):
        files.extend(glob.glob(os.path.join(flow_dir, f"thermal_*{ext}")))
    if not files:
        raise FileNotFoundError(f"No thermal files in {flow_dir}")

    def extract_step(f):
        name = os.path.basename(f).replace("thermal_", "")
        for e in ['.bin', '.dat']:
            name = name.replace(e, '')
        name = name.replace('T', '')
        try: return int(name)
        except ValueError: return 0

    files.sort(key=extract_step)
    return files


def parse_parameter_ini(para_dir):
    para_path = os.path.join(para_dir, 'parameter.ini')
    if not os.path.exists(para_path):
        return None
    params = {}
    for enc in ('utf-8', 'gbk', 'gb2312', 'latin-1'):
        try:
            with open(para_path, 'r', encoding=enc) as f:
                lines = f.readlines()
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    else:
        return None

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line and not line.startswith('#') and i + 1 < len(lines):
            keys = line.split()
            vals = lines[i + 1].strip().split()
            for k, v in zip(keys, vals):
                try:
                    if 'e' in v.lower() or 'E' in v: params[k] = float(v)
                    elif '.' in v: params[k] = float(v)
                    else: params[k] = int(v)
                except ValueError:
                    params[k] = v
            i += 2
        else:
            i += 1
    return params


def _worker_phase1_pass1(args_tuple):
    if len(args_tuple) == 3:
        file_batch, fmt, rg_c = args_tuple
    else:
        file_batch, fmt = args_tuple
        rg_c = 1
    for fi_idx, filepath in enumerate(file_batch):
        u, v, T, geoD, nx, ny = read_frame(filepath, fmt)
        u, v, T, geoD, nx, ny = process_frame_rg(u, v, T, geoD, rg_c)
        if fi_idx == 0:
            n_grid = nx * ny
            local_sum_u = np.zeros(n_grid, dtype=np.float64)
            local_sum_v = np.zeros(n_grid, dtype=np.float64)
            local_sum_T = np.zeros(n_grid, dtype=np.float64)
            local_sq_u = np.zeros(n_grid, dtype=np.float64)
            local_sq_v = np.zeros(n_grid, dtype=np.float64)
            local_sq_T = np.zeros(n_grid, dtype=np.float64)
            local_fluid_mask = (geoD == 0)
        u_f64, v_f64, T_f64 = u.astype(np.float64).ravel(), v.astype(np.float64).ravel(), T.astype(np.float64).ravel()
        fmask = local_fluid_mask.ravel()
        u_flat = u_f64[fmask]; v_flat = v_f64[fmask]; T_flat = T_f64[fmask]
        local_sum_u[fmask] += u_flat
        local_sum_v[fmask] += v_flat
        local_sum_T[fmask] += T_flat
        local_sq_u[fmask] += u_flat * u_flat
        local_sq_v[fmask] += v_flat * v_flat
        local_sq_T[fmask] += T_flat * T_flat
    return {
        'sum_u': local_sum_u,
        'sum_v': local_sum_v,
        'sum_T': local_sum_T,
        'sq_u': local_sq_u,
        'sq_v': local_sq_v,
        'sq_T': local_sq_T,
        'count': len(file_batch), 'nx': nx, 'ny': ny,
        'fluid_mask': local_fluid_mask,
    }


def _worker_phase1_pass2(args_tuple):
    file_batch, fmt, mean_u, mean_v, mean_T, fluid_mask = args_tuple
    n_grid = fluid_mask.size
    local_ss_u = np.zeros(n_grid, dtype=np.float64)
    local_ss_v = np.zeros(n_grid, dtype=np.float64)
    local_ss_T = np.zeros(n_grid, dtype=np.float64)
    fm = fluid_mask.ravel()

    for filepath in file_batch:
        u, v, T, geoD, nx, ny = read_frame(filepath, fmt)
        u_f64, v_f64, T_f64 = u.astype(np.float64).ravel(), v.astype(np.float64).ravel(), T.astype(np.float64).ravel()
        u_flat = u_f64[fm]; v_flat = v_f64[fm]; T_flat = T_f64[fm]
        du = u_flat - mean_u[fm]
        dv = v_flat - mean_v[fm]
        dT = T_flat - mean_T[fm]
        local_ss_u[fm] += du * du
        local_ss_v[fm] += dv * dv
        local_ss_T[fm] += dT * dT

    return {
        'ss_u': local_ss_u,
        'ss_v': local_ss_v,
        'ss_T': local_ss_T,
        'count': len(file_batch),
    }


def _worker_phase1(args_tuple):
    return _worker_phase1_pass1(args_tuple)


def _safe_zscore(x, mean, std, tol=None):


    if tol is None:
        tol = float(np.finfo(x.dtype).eps * 2)
    result = np.zeros_like(x, dtype=np.float64)
    valid = std > tol
    result[valid] = (x[valid] - mean[valid]) / std[valid]
    return result


def _worker_phase2(args_tuple):
    file_batch, chunk_idx, chunk_dir, stats_dict, fmt, rg_c = args_tuple
    fluid_mask_flat = stats_dict['fluid_mask_flat']
    M_3 = stats_dict['M_3']
    global_rms_u = stats_dict['global_rms_u']
    global_rms_v = stats_dict['global_rms_v']
    global_rms_T = stats_dict['global_rms_T']

    chunk_data = np.empty((M_3, len(file_batch)), dtype=np.float32)
    for col_idx, filepath in enumerate(file_batch):
        u, v, T, geoD, nx, ny = read_frame(filepath, fmt)
        u, v, T, geoD, nx, ny = process_frame_rg(u, v, T, geoD, rg_c)
        u_f = u.astype(np.float64).ravel()
        v_f = v.astype(np.float64).ravel()
        T_f = T.astype(np.float64).ravel()
        u_fluid = u_f[fluid_mask_flat]
        v_fluid = v_f[fluid_mask_flat]
        T_fluid = T_f[fluid_mask_flat]

        u_final = u_fluid / global_rms_u
        v_final = v_fluid / global_rms_v
        T_final = T_fluid / global_rms_T
        chunk_data[:, col_idx] = np.concatenate([u_final, v_final, T_final]).astype(np.float32)

    chunk_name = f"chunk_{chunk_idx:04d}.npy"
    chunk_path = os.path.join(chunk_dir, chunk_name)
    np.save(chunk_path, chunk_data)
    return (chunk_path, len(file_batch))


def phase1_compute_stats(file_list, file_format=None, n_workers=None, rg_c=1):
    n_workers = _get_n_workers(n_workers)
    n_files = len(file_list)
    rg_tag = f" [RG={rg_c}]" if rg_c > 1 else ""
    print("=" * 65)
    print(f"  PHASE 1: Global RMS(u,v,T){rg_tag}  (Parallel, {n_workers} workers)")
    print("=" * 65)
    t0 = time.time()

    u0, v0, T0, geoD0, nx, ny = read_frame(file_list[0], file_format)
    u0, v0, T0, geoD0, nx, ny = process_frame_rg(u0, v0, T0, geoD0, rg_c)
    fluid_mask = (geoD0 == 0)
    N_fluid_per_frame = int(np.sum(fluid_mask))
    print(f"  Grid: {nx} x {ny} | Fluid: {N_fluid_per_frame:,} | Workers: {n_workers} | Files: {n_files}")

    min_batch = max(1, n_files // (n_workers * 4))
    batches = [file_list[i:i+min_batch] for i in range(0, n_files, min_batch)] or [file_list]
    actual_nw = min(n_workers, len(batches))


    results = []; completed = 0
    with Pool(processes=actual_nw) as pool:
        for partial in pool.imap_unordered(_worker_phase1_pass1, [(b, file_format, rg_c) for b in batches]):
            results.append(partial); completed += 1
            if completed % max(1, len(batches)//10) == 0 or completed == len(batches):
                print(f"  [{completed}/{len(batches)}] ({completed/len(batches)*100:.0f}%) {time.time()-t0:.1f}s")

    total_sum_u = sum(r['sum_u'] for r in results)
    total_sum_v = sum(r['sum_v'] for r in results)
    total_sum_T = sum(r['sum_T'] for r in results)
    total_sq_u  = sum(r['sq_u'] for r in results)
    total_sq_v  = sum(r['sq_v'] for r in results)
    total_sq_T  = sum(r['sq_T'] for r in results)

    N_total = float(N_fluid_per_frame * n_files)


    global_rms_u = float(np.sqrt(total_sq_u.sum() / N_total))
    global_rms_v = float(np.sqrt(total_sq_v.sum() / N_total))
    global_rms_T = float(np.sqrt(total_sq_T.sum() / N_total))

    print(f"  RMS(u)={global_rms_u:.6e}  RMS(v)={global_rms_v:.6e}  RMS(T)={global_rms_T:.6e}")

    print(f"\n  Phase 1 done ({time.time()-t0:.1f}s): Grid={nx}x{ny}, Fluid={N_fluid_per_frame:,}, Frames={n_files}")
    fm = fluid_mask.ravel()
    return {
        'global_rms_u': global_rms_u,
        'global_rms_v': global_rms_v,
        'global_rms_T': global_rms_T,
        'fluid_mask': fluid_mask,
        'fluid_mask_flat': fm,
        'N_fluid': N_fluid_per_frame,
        'nx': nx, 'ny': ny,
        'M_3': N_fluid_per_frame * 3,
        'N_total': n_files,
    }


def phase2_normalize_and_chunk(file_list, stats, output_dir, chunk_size=CHUNK_SIZE,
                                file_format=None, n_workers=None, rg_c=1):
    n_workers = _get_n_workers(n_workers)
    rg_tag = f" [RG={rg_c}]" if rg_c > 1 else ""
    print("\n" + "=" * 65)
    print(f"  PHASE 2: Normalization + Chunking{rg_tag}  (Parallel, {n_workers} workers)")
    print("=" * 65)
    t0 = time.time()

    chunk_dir = os.path.join(output_dir, 'chunks')
    os.makedirs(chunk_dir, exist_ok=True)
    M_3, N = stats['M_3'], len(file_list)
    safe_cs = compute_safe_chunk_size(M_3)
    if safe_cs < chunk_size:
        print(f"  [MEMORY ADAPTATION] chunk_size {chunk_size} -> {safe_cs}")
        chunk_size = safe_cs

    fluid_mask_flat = stats['fluid_mask'].ravel()
    stats_w = {
        'global_rms_u': stats['global_rms_u'],
        'global_rms_v': stats['global_rms_v'],
        'global_rms_T': stats['global_rms_T'],
        'fluid_mask_flat': fluid_mask_flat,
        'M_3': M_3,
    }

    n_chunks_total = (N + chunk_size - 1) // chunk_size
    tasks = [(file_list[ci*chunk_size:(ci+1)*chunk_size], ci, chunk_dir, stats_w, file_format, rg_c)
             for ci in range(n_chunks_total)]

    actual_nw = min(n_workers, len(tasks))
    chunk_files = []; completed = 0
    with Pool(processes=actual_nw) as pool:
        for result in pool.imap_unordered(_worker_phase2, tasks):
            chunk_files.append(result); completed += 1
            if completed % max(1, len(tasks)//10) == 0 or completed == len(tasks):
                print(f"  [{completed}/{len(tasks)}] {completed/len(tasks)*100:.0f}% {time.time()-t0:.1f}s")

    chunk_files.sort(key=lambda x: x[0])
    chunk_paths = [cf[0] for cf in chunk_files]
    meta = {'n_chunks': len(chunk_paths), 'N': N, 'M_3': M_3, 'chunk_size': chunk_size,
            'last_chunk_cols': chunk_files[-1][1], 'nx': stats['nx'], 'ny': stats['ny'],
            'N_fluid': stats['N_fluid']}
    with open(os.path.join(chunk_dir, 'chunk_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\n  Phase 2 done: {len(chunk_paths)} chunks, {time.time()-t0:.1f}s")
    return chunk_paths, N


def _stream_X_dot_V(chunk_files, col_ranges, M_3, V_matrix):
    N_cols_expected = V_matrix.shape[0]
    assert V_matrix.ndim == 2, f"V_matrix must be 2D, got {V_matrix.ndim}D shape {V_matrix.shape}"
    result = np.zeros((M_3, V_matrix.shape[1]), dtype=np.float64)
    for ci, cf in enumerate(chunk_files):
        cs, nc = col_ranges[ci]
        ch = np.load(cf, mmap_mode='r')
        assert ch.shape[0] == M_3, f"chunk[{ci}] rows={ch.shape[0]} != M_3={M_3}"
        V_slice = V_matrix[cs:cs+nc, :]
        assert V_slice.shape[0] == nc, f"V_slice[{cs}:{cs+nc}] rows={V_slice.shape[0]} != nc={nc}"
        assert ch.shape[1] == V_slice.shape[0], f"ch.cols={ch.shape[1]} != V_slice.rows={V_slice.shape[0]} matmul mismatch"
        result += ch.astype(np.float64) @ V_slice.astype(np.float64)
        del ch
    return result.astype(np.float32)


def _stream_Qt_dot_X(chunk_files, col_ranges, Q_matrix):
    assert Q_matrix.ndim == 2, f"Q_matrix must be 2D, got {Q_matrix.ndim}D shape {Q_matrix.shape}"
    parts = []
    for ci, cf in enumerate(chunk_files):
        cs, nc = col_ranges[ci]
        ch = np.load(cf, mmap_mode='r')
        Qt = Q_matrix.T.astype(np.float64)
        assert Qt.shape[1] == ch.shape[0], f"Q^T.cols={Qt.shape[1]} != chunk.rows={ch.shape[0]}"
        parts.append((Qt @ ch.astype(np.float64)).astype(np.float32))
        del ch
    return np.hstack(parts)


def phase3_randomized_svd(chunk_files, output_dir, stats,
                          n_components=None,
                          oversampling=10,
                          power_iter=0,
                          energy_threshold=ENERGY_THRESHOLD,
                          random_state=42):


    from numpy.linalg import qr as np_qr, svd as np_svd

    print("\n" + "=" * 65)
    print("  PHASE 3: Randomized SVD (Streaming, No C-Matrix)")
    print("=" * 65)
    t0 = time.time()

    M_3 = stats['M_3']
    N = stats.get('N', None)
    if N is None:
        N = sum(np.load(cf, mmap_mode='r').shape[1] for cf in chunk_files)

    if n_components is None:
        n_components = min(N, M_3, 2000)
        print(f"  [Auto] n_components = {n_components}")
    else:
        n_components = min(n_components, N, M_3)

    K = int(n_components)
    p = int(oversampling)
    l = K + p

    if M_3 < l:
        l = M_3
        p = max(0, l - K)
        K = min(K, l)
        print(f"  [Clamped] M_3={M_3} < K+p_orig, subspace reduced to l={l}, K={K}")

    print(f"  Matrix X shape : ({M_3:,}, {N})")
    print(f"  Target modes K : {K}  |  Oversampling p : {p}  (subspace dim l = {l})")
    print(f"  Power iterations q : {power_iter}  |  seed : {random_state}")


    omega_mb = N * l * 4 / 1024**2;  yq_mb = M_3 * l * 4 / 1024**2
    b_mb = l * N * 4 / 1024**2;    u_mb = M_3 * K * 4 / 1024**2
    vt_mb = K * N * 4 / 1024**2;   peak_gb = max(omega_mb, yq_mb, b_mb)/1024 + 0.5
    c_est = N * N * 8 / 1024**3
    print(f"\n  [Memory Budget]")
    print(f"    Omega/Y/Q/B/U/Vt peak ≈ {peak_gb:.1f} GB  (vs C-matrix {c_est:.0f} GB)")

    rng = np.random.RandomState(random_state)


    col_ranges = []; col_cursor = 0
    for cf in chunk_files:
        ch_tmp = np.load(cf, mmap_mode='r'); nc = ch_tmp.shape[1]; del ch_tmp
        col_ranges.append((col_cursor, nc)); col_cursor += nc
    assert col_cursor == N
    n_chunks = len(chunk_files)
    print(f"  Chunks: {n_chunks}")


    t1 = time.time()
    Omega = rng.randn(N, l).astype(np.float32)
    print(f"\n  [Step 1] Omega: {Omega.shape} ({Omega.nbytes/1024**2:.0f} MB) [{time.time()-t1:.1f}s]")


    t2 = time.time()
    print(f"  [Step 2] Y = X @ Omega  (streaming {n_chunks} chunks)...")
    Y = _stream_X_dot_V(chunk_files, col_ranges, M_3, Omega)
    del Omega
    print(f"  Y: {Y.shape} ||Y||_F={np.linalg.norm(Y):.3e} [{time.time()-t2:.1f}s]")


    if power_iter > 0:
        tp = time.time()
        print(f"  [Step 3] Power iteration (q={power_iter})...")
        for q in range(power_iter):
            W = _stream_Qt_dot_X(chunk_files, col_ranges, Y)
            Y_new = _stream_X_dot_V(chunk_files, col_ranges, M_3, W.T)
            del W; Y = Y_new; del Y_new
            if (q+1) % max(1, power_iter//3) == 0 or q == power_iter-1:
                print(f"    iter {q+1}/{power_iter} [{time.time()-tp:.1f}s]")
        print(f"  Power iter done [{time.time()-tp:.1f}s]")
    else:
        print(f"  [Step 3] Skipped power iteration (q=0)")


    t4 = time.time()
    print(f"\n  [Step 4] QR decomposition ({M_3} x {l})...")
    Q, _ = np_qr(Y.astype(np.float64)); del Y
    print(f"  Q: {Q.shape}  ||Q^TQ-I||={np.linalg.norm(Q.T@Q-np.eye(l)):.2e} [{time.time()-t4:.1f}s]")


    t5 = time.time()
    print(f"  [Step 5] B = Q^T @ X  (streaming {n_chunks} chunks)...")
    B = _stream_Qt_dot_X(chunk_files, col_ranges, Q)
    print(f"  B: {B.shape} ||B||_F={np.linalg.norm(B):.3e} [{time.time()-t5:.1f}s]")


    t6 = time.time()
    print(f"\n  [Step 6] Exact SVD of B ({l} x {N})...")
    U_hat, s, Vt = np_svd(B, full_matrices=False); del B
    print(f"  SVD done [{time.time()-t6:.1f}s]  sigma_1..5={s[:5]}  sigma_l={s[-1]:.3e}")


    t7 = time.time()
    print(f"  [Step 7] U = Q @ U_hat, truncate to K={K}...")
    U_full = Q @ U_hat; del Q, U_hat
    U = U_full[:, :K].astype(np.float32)
    s_out = s[:K].astype(np.float64)
    Vt_out = Vt[:K, :].astype(np.float32)
    del U_full, Vt
    print(f"  U:{U.shape}({U.nbytes/1024**2:.0f}MB) s:{s_out.shape} Vt:{Vt_out.shape}({Vt_out.nbytes/1024**2:.0f}MB) [{time.time()-t7:.1f}s]")


    eigenvalues = s_out ** 2
    total_energy = np.sum(eigenvalues)
    energy_fraction = eigenvalues / total_energy
    cumulative_energy = np.cumsum(energy_fraction)
    K_trunc = min(int(np.searchsorted(cumulative_energy, energy_threshold)) + 1, K)
    print(f"\n  Energy: total={total_energy:.3e}  K_trunc(>{energy_threshold*100:.0f}%)={K_trunc}")


    K_out = min(max(K_trunc * 2, 10), K)
    V = Vt_out[:K_out, :].T.astype(np.float32)
    time_coeffs = V * s_out[:K_out].reshape(1, -1)


    results_dir = os.path.join(output_dir, 'svd_results')
    os.makedirs(results_dir, exist_ok=True)
    np.save(os.path.join(results_dir, 'U.npy'), U)
    np.save(os.path.join(results_dir, 'singular_values.npy'), s_out)
    s_norm = s_out / np.sqrt(total_energy)
    np.save(os.path.join(results_dir, 'singular_values_normalized.npy'), s_norm)
    np.save(os.path.join(results_dir, 'Vt.npy'), Vt_out)
    np.save(os.path.join(results_dir, 'eigenvalues.npy'), eigenvalues)
    np.save(os.path.join(results_dir, 'V.npy'), V)
    np.save(os.path.join(results_dir, 'time_coefficients.npy'), time_coeffs)
    np.save(os.path.join(results_dir, 'cumulative_energy.npy'), cumulative_energy[:K])
    np.save(os.path.join(results_dir, 'energy_fraction.npy'), energy_fraction[:K])

    total_elapsed = time.time() - t0
    print(f"\n  {'-'*55}")
    print(f"  Phase 3 (Randomized SVD) done in {total_elapsed:.1f}s -> {results_dir}/")
    print(f"  {'-'*55}")

    svd_result = {
        'U': U, 'singular_values': s_out, 'singular_values_norm': s_norm, 'Vt': Vt_out,
        'eigenvalues': eigenvalues, 'V': V, 'time_coefficients': time_coeffs,
        'cumulative_energy': cumulative_energy[:K], 'energy_fraction': energy_fraction[:K],
        'K_trunc': K_trunc, 'spatial_mean': None, 'N': N, 'M_3': M_3,
        'nx': stats['nx'], 'ny': stats['ny'],
        'n_components': K, 'oversampling': p, 'power_iter': power_iter, 'method': 'randomized_svd',
    }

    summary = {
        'Ra': stats.get('ra','unknown'), 'nx': stats['nx'], 'ny': stats['ny'],
        'N': N, 'M_3': M_3, 'N_fluid': stats['N_fluid'],
        'K_target': K, 'K_trunc': K_trunc, 'oversampling': p, 'power_iter': power_iter,
        'sigma_1': float(s_out[0]), 'sigma_1_norm': float(s_norm[0]), 'sigma_last_K': float(s_out[-1]),
        'total_energy': float(total_energy), 'method': 'randomized_svd',
        'rg_coefficient': int(stats.get('rg_coefficient', 1)),
        'mode': stats.get('mode','rms_u_v_T'),
    }
    with open(os.path.join(output_dir, 'svd_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    return svd_result


phase3_snapshot_svd = phase3_randomized_svd


def compute_eigen_microstate_entropy(svd_result, energy_threshold=ENERGY_THRESHOLD):
    ef = svd_result['energy_fraction']; K_trunc = svd_result['K_trunc']
    P = ef[:K_trunc]; P = P / np.sum(P)
    P_safe = P[P > 0]; S = -np.sum(P_safe * np.log(P_safe))
    print(f"\n  Eigen Microstate Entropy: S={S:.6f} nat ({S/np.log(2):.6f} bit), K_trunc={K_trunc}")
    if K_trunc > 1:
        print(f"    S_max = {np.log(K_trunc):.6f} nat, S/S_max = {S/np.log(K_trunc):.4f}")
    return S


def plot_svd_results(svd_result, output_dir, ra_label='Ra'):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt; import matplotlib.gridspec as gridspec

    sv = svd_result['singular_values']; ce = svd_result['cumulative_energy']
    ef = svd_result['energy_fraction']; tc = svd_result['time_coefficients']
    N = svd_result['N']; K_trunc = svd_result['K_trunc']; K_show = min(K_PLOT_MAX, len(sv))

    fig = plt.figure(figsize=(16,12)); gs = gridspec.GridSpec(2,2, hspace=0.28, wspace=0.28)
    k_r = np.arange(1, K_show+1)

    ax1 = fig.add_subplot(gs[0,0]); ax1.semilogy(k_r, sv[:K_show], 'b-', lw=1.2, marker='o', ms=3)
    ax1.axvline(x=K_trunc, color='r', ls='--', alpha=0.7, label=f'K_trunc={K_trunc}')
    ax1.set_xlabel('Mode $k$'); ax1.set_ylabel(r'Singular value $\sigma_k$'); ax1.set_title(f'Singular Value Spectrum ({ra_label})', fontweight='bold'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2 = fig.add_subplot(gs[0,1]); ax2.plot(k_r, ce[:K_show], 'g-', lw=1.5)
    ax2.axhline(0.99, color='r', ls=':', alpha=0.7); ax2.axhline(0.999, color='orange', ls=':', alpha=0.7); ax2.axvline(K_trunc, color='r', ls='--', alpha=0.7)
    ax2.set_xlabel('Mode $k$'); ax2.set_ylabel('Cumulative energy'); ax2.set_title('Cumulative Energy', fontweight='bold'); ax2.legend(['99%','99.9%']); ax2.grid(alpha=0.3); ax2.set_ylim([0,1.02])

    n_bars = min(K_show, 60); ax3 = fig.add_subplot(gs[1,0])
    ax3.bar(range(1,n_bars+1), ef[:n_bars], color='steelblue', edgecolor='navy', lw=0.5)
    ax3.set_xlabel('Mode $k$'); ax3.set_ylabel('Energy fraction $E_k$'); ax3.set_title(f'Modal Energy (top {n_bars})', fontweight='bold'); ax3.grid(alpha=0.3, axis='y')

    ax4 = fig.add_subplot(gs[1,1]); n_tc = min(6, tc.shape[1]); t_ax = np.arange(N)
    colors = plt.cm.tab10(np.linspace(0,1,n_tc))
    for k in range(n_tc): ax4.plot(t_ax, tc[:,k], c=colors[k], lw=0.8, label=f'$a_{k+1}(t)$, E={ef[k]*100:.1f}%')
    ax4.set_xlabel('Time step $t$'); ax4.set_ylabel('$a_k(t)$'); ax4.set_title('Time Coefficients', fontweight='bold'); ax4.legend(fontsize=9); ax4.grid(alpha=0.3)

    fig.suptitle(f'Snapshot SVD — {ra_label} | {svd_result.get("nx","?")}x{svd_result.get("ny","?")}', fontweight='bold', y=1.01)
    out_path = os.path.join(output_dir, 'svd_diagnostics.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close(fig)
    print(f"  Plot saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description='RBC Snapshot SVD Pipeline — Randomized SVD (Phase 3)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 小数据测试:
  python snapshot_svd_pipeline.py --flow_dir ../Flow --output_dir ./results

  # 大数据 (Randomized SVD 推荐):
  python snapshot_svd_pipeline.py --flow_dir /data/Ra1e6/Flow --output_dir ./pod_results \\
       --n_components 500 --power_iter 2

  # 跳过已有步骤:
  python snapshot_svd_pipeline.py --skip_phase1 --skip_phase2 --n_components 500
        """)
    parser.add_argument('--flow_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--para_dir', type=str, default=None)
    parser.add_argument('--ra', type=float, default=None)
    parser.add_argument('--t_start', type=int, default=None)
    parser.add_argument('--t_end', type=int, default=None)
    parser.add_argument('--chunk_size', type=int, default=CHUNK_SIZE)
    parser.add_argument('--energy_threshold', type=float, default=ENERGY_THRESHOLD)
    parser.add_argument('--file_format', type=str, default=None, choices=['binary','tecplot'])
    parser.add_argument('--skip_phase1', action='store_true')
    parser.add_argument('--skip_phase2', action='store_true')
    parser.add_argument('--plot', action='store_true', default=True)
    parser.add_argument('--no_plot', dest='plot', action='store_false')
    parser.add_argument('--n_workers', type=int, default=None)
    parser.add_argument('--nworkers', type=int, default=None)
    parser.add_argument('--mem_limit', type=float, default=None)

    parser.add_argument('--n_components', type=int, default=None,
                        help='Randomized SVD 目标模态数 K (默认自动估算 min(N,M_3,2000))')
    parser.add_argument('--power_iter', type=int, default=0,
                        help='Randomized SVD 幂迭代次数 q (默认0, 推荐2~4提高精度)')
    parser.add_argument('--oversampling', type=int, default=10,
                        help='Randomized SVD 过采样维度 p (默认10)')
    parser.add_argument('--random_state', type=int, default=42,
                        help='随机种子 (默认42, 用于可复现)')

    parser.add_argument('--rg_coefficient', type=int, default=1,
                        help='RG 粗粒化系数 c (1=原始, 2/4/8/16/32/64, 默认1)')

    args = parser.parse_args()

    if args.n_workers is None and args.nworkers is not None:
        args.n_workers = args.nworkers

    global PER_CORE_MEM_MB
    if args.mem_limit is not None:
        PER_CORE_MEM_MB = args.mem_limit

    rg_c = args.rg_coefficient
    actual_workers = _get_n_workers(args.n_workers)
    auto_cores = _detect_nworkers_auto()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.flow_dir is None: args.flow_dir = os.path.join(script_dir, '..', 'Flow')
    if args.output_dir is None:
        if rg_c == 1:
            args.output_dir = os.path.join(script_dir, 'svd_output')
        else:
            args.output_dir = os.path.join(script_dir, f'svd_output_rg{rg_c}')
    os.makedirs(args.output_dir, exist_ok=True)

    ra_label = f'Ra={args.ra:g}' if args.ra else 'Unknown'
    rg_tag = f"  RG coefficient: {rg_c}" if rg_c > 1 else ""
    print(f"\n{'='*70}\n  RBC SNAPSHOT SVD PIPELINE (Randomized SVD)\n{'='*70}")
    print(f"  Flow dir: {args.flow_dir}  Output: {args.output_dir}  Ra: {ra_label}{rg_tag}")
    print(f"  n_components={args.n_components or 'auto'}  power_iter={args.power_iter}  "
          f"oversampling={args.oversampling}  workers={actual_workers}")

    if args.para_dir is None: args.para_dir = os.path.join(script_dir, '..', 'Para')
    params = parse_parameter_ini(args.para_dir)
    if params:
        print(f"  [parameter.ini] {args.para_dir}")
        if args.ra is None and '瑞利数' in params:
            args.ra = params['瑞利数']; ra_label = f'Ra={args.ra:g}'
        if args.t_start is None and '开始时间' in params: args.t_start = int(params['开始时间'])
        if args.t_end is None and '结束时间/tf' in params: args.t_end = int(params['结束时间/tf'])

    file_list_all = get_thermal_files_sorted(args.flow_dir)
    def _ext_step(f):
        n = os.path.basename(f).replace('thermal_','')
        for e in ['.bin','.dat']: n = n.replace(e,'')
        return int(n.replace('T',''))

    if args.t_start is not None or args.t_end is not None:
        lo = args.t_start or -float('inf'); hi = args.t_end or float('inf')
        file_list = [f for f in file_list_all if lo <= _ext_step(f) <= hi]
    else:
        file_list = file_list_all

    N_files = len(file_list)
    print(f"\n  Files: {N_files}")
    if args.file_format is None and N_files > 0:
        args.file_format = detect_file_format(file_list[0])


    stats_path = os.path.join(args.output_dir, 'phase1_stats.npz')
    if args.skip_phase1 and os.path.exists(stats_path):
        d = np.load(stats_path, allow_pickle=True)
        stats = {k: d[k] for k in d.files}
        if isinstance(stats.get('fluid_mask'), np.ndarray) and stats['fluid_mask'].dtype == object:
            stats['fluid_mask'] = stats['fluid_mask'].item()

        if 'global_rms_u' not in stats and 'global_mean_u' in stats:
            print("  [compat] Old stats format detected: global_mean -> global_rms mapping")
            stats['global_rms_u'] = float(stats['global_mean_u'])
            stats['global_rms_v'] = float(stats['global_mean_v'])
        if 'global_rms_T' not in stats and 'global_mean_T' in stats:
            stats['global_rms_T'] = float(stats['global_mean_T'])
    else:
        stats = phase1_compute_stats(file_list, args.file_format, n_workers=actual_workers, rg_c=rg_c)
        np.savez(stats_path,
                  nx=stats['nx'], ny=stats['ny'],
                  N_fluid=int(stats['N_fluid']),
                  M_3=int(stats['M_3']),
                  mode='rms_u_v_T',
                  rg_coefficient=rg_c,
                  global_rms_u=stats['global_rms_u'],
                  global_rms_v=stats['global_rms_v'],
                  global_rms_T=stats['global_rms_T'],
                  fluid_mask=stats['fluid_mask'],
                  fluid_mask_flat=stats['fluid_mask_flat'])

    if args.ra is not None: stats['ra'] = args.ra
    stats['rg_coefficient'] = rg_c


    chunk_dir = os.path.join(args.output_dir, 'chunks')
    meta_path = os.path.join(chunk_dir, 'chunk_meta.json')
    if args.skip_phase2 and os.path.exists(meta_path):
        with open(meta_path) as f: meta = json.load(f)
        chunk_files = sorted([os.path.join(chunk_dir, f) for f in os.listdir(chunk_dir)
                               if f.startswith('chunk_') and f.endswith('.npy')])
        N = meta['N']; stats['N'] = N
    else:
        chunk_files, N = phase2_normalize_and_chunk(file_list, stats, args.output_dir,
                                                       chunk_size=args.chunk_size,
                                                       file_format=args.file_format,
                                                       n_workers=actual_workers,
                                                       rg_c=rg_c)
        stats['N'] = N


    svd_result = phase3_randomized_svd(
        chunk_files, args.output_dir, stats,
        n_components=args.n_components,
        oversampling=args.oversampling,
        power_iter=args.power_iter,
        energy_threshold=args.energy_threshold,
        random_state=args.random_state,
    )
    svd_result['ra'] = args.ra; svd_result['ra_label'] = ra_label


    entropy = compute_eigen_microstate_entropy(svd_result)
    svd_result['entropy'] = entropy
    entropy_path = os.path.join(args.output_dir, 'entropy_result.json')
    with open(entropy_path, 'w') as f:
        json.dump({'ra': float(args.ra) if args.ra else None, 'entropy_nat': float(entropy),
                   'entropy_bit': float(entropy/np.log(2)), 'K_trunc': int(svd_result['K_trunc']),
                   'N': int(N), 'rg_coefficient': int(rg_c)}, f, indent=2)

    if args.plot: plot_svd_results(svd_result, args.output_dir, ra_label)

    print(f"\n{'='*70}\n  PIPELINE COMPLETE\n{'='*70}")
    rg_info = f"  RG={rg_c}  " if rg_c > 1 else "  "
    print(f"{rg_info}Ra: {ra_label}  Grid: {stats['nx']}x{stats['ny']}  Steps: {N}  "
          f"M_3: {stats['M_3']:,}  K_trunc: {svd_result['K_trunc']}  Entropy: {entropy:.4f}nat")
    print(f"  sigma_1: {svd_result['singular_values'][0]:.4e}  Method: randomized_svd\n")


if __name__ == '__main__':
    main()
