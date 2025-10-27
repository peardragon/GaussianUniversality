import numpy as np, math, pandas as pd, matplotlib.pyplot as plt
from scipy.special import erf

## Block, weight, KS utils
def _astype(x, use32):
    return x.astype(np.float32, copy=False) if use32 else x

def sample_block_sizes(D, m, model, p, a, rng):
    sizes, remain = [], D
    if model=='fixed':
        s = max(1, int(m))
        while remain>0:
            k = min(s, remain); sizes.append(k); remain -= k
    elif model=='uniform_leq_m':
        while remain>0:
            s = rng.integers(1, m+1)
            k = min(int(s), remain); sizes.append(k); remain -= k
    elif model=='geometric':
        pmf = np.array([(1-p)**(s-1) for s in range(1, m+1)], float); pmf/=pmf.sum()
        while remain>0:
            s = rng.choice(np.arange(1,m+1), p=pmf)
            k = min(int(s), remain); sizes.append(k); remain -= k
    else: # zipf
        pmf = np.array([s**(-a) for s in range(1, m+1)], float); pmf/=pmf.sum()
        while remain>0:
            s = rng.choice(np.arange(1,m+1), p=pmf)
            k = min(int(s), remain); sizes.append(k); remain -= k
    return sizes

def make_blocks(D, m, model, p, a, seed):
    rng = np.random.default_rng(seed+9001)
    sizes = sample_block_sizes(D, m, model, p, a, rng)
    blocks, pos = [], 0
    for s in sizes:
        blocks.append(slice(pos, pos+s)); pos += s
    return blocks

def get_F(D, N, zero_sum=True, use32=True, seed=0):
    rng = np.random.default_rng(seed+31)
    W = rng.standard_normal((D,N))
    if zero_sum: W = W - W.mean(axis=0, keepdims=True)
    col = np.sqrt((W**2).mean(axis=0, keepdims=True)); col[col==0]=1.0
    return _astype(W/col, use32)

def get_tildeW(D, N, zero_sum=True, use32=True, seed=0):
    return get_F(D, N, zero_sum=zero_sum, use32=use32, seed=seed+2)

def f(x):  return np.tanh(x)
def fp(x): return 1.0/np.cosh(x)**2

def ks_standardized(x):
    x = (x - x.mean())/x.std(ddof=0)
    x = np.sort(x); n=len(x)
    Phi = lambda t: 0.5*(1.0+math.erf(t/np.sqrt(2.0)))
    Fcdf = np.array([Phi(t) for t in x])
    emp = np.arange(1,n+1)/n; emp_prev = np.arange(0,n)/n
    return float(max(np.max(emp - Fcdf), np.max(Fcdf - emp_prev)))


def ks_standardized_matrix(X):

    # 표준화 (열 기준)
    m = X.mean(axis=0, keepdims=True)
    s = X.std(axis=0, keepdims=True)  # ddof=0
    Z = (X - m) / np.maximum(s, np.finfo(X.dtype).tiny)

    # 정렬 (열별)
    Z.sort(axis=0)  # in-place sort

    P, K = Z.shape
    # 표준정규 CDF
    Phi = 0.5 * (1.0 + erf(Z / np.sqrt(2.0)))  # (P,K)

    # EDF: i/n 과 (i-1)/n 을 한 번 만들어 브로드캐스트
    i = np.arange(1, P + 1, dtype=Z.dtype)[:, None]  # (P,1)
    emp     = i / P
    emp_prev= (i - 1) / P

    # KS = max( max(emp - F), max(F - emp_prev) ) 열별로 계산
    d_plus  = (emp - Phi).max(axis=0)
    d_minus = (Phi - emp_prev).max(axis=0)
    ks_cols = np.maximum(d_plus, d_minus)

    return float(ks_cols.mean())

# block covariate utils


def _dirichlet_probs(q, alpha, rng):
    w = rng.dirichlet(np.full(q, alpha))
    return w

def _epsilon_probs(q, eps, rng):
    w = np.full(q, 1.0/q)
    w += eps*(rng.random(q)-0.5)
    w = np.clip(w, 1e-3, None)
    return w/w.sum()


def make_block_cov_mix_specs(blocks, CFG, seed=0):
    """
    벡터화 생성을 위한 '패킹된 스펙'을 반환.
    blocks: list of slices or 1D int arrays (disjoint, concat -> 0..D-1)
    Returns dict:
      - idx_perm: (D,)   블록 순서로 재배열하는 퍼뮤테이션
      - sizes: (nB,)
      - qmax: int
      - Q: (nB,)  각 블록의 컴포넌트 수
      - prob: (nB, qmax)
      - rho, tau: (nB, qmax)
      - v, vs: (nB, qmax, s_max)  (패딩)
      - mu: None or (nB, qmax, s_max)
      - cfg_misc: dict (필요 옵션 캐시)
    """
    rng   = np.random.default_rng(seed+12345)
    qmax  = int(CFG['q_cov_max'])
    nB    = len(blocks)

    # indices & sizes
    idx_list = []
    sizes = np.empty(nB, dtype=np.int32)
    for b, S in enumerate(blocks):
        idx = np.arange(S.start, S.stop) if isinstance(S, slice) else np.asarray(S, int)
        idx_list.append(idx)
        sizes[b] = len(idx)
    s_max = int(sizes.max())
    idx_perm = np.concatenate(idx_list)  # (D,)

    # allocate padded tensors
    prob = np.zeros((nB, qmax), dtype=np.float32)
    rho  = np.zeros((nB, qmax), dtype=np.float32)
    tau  = np.zeros((nB, qmax), dtype=np.float32)
    v    = np.zeros((nB, qmax, s_max), dtype=np.float32)
    vs   = np.ones ((nB, qmax, s_max), dtype=np.float32)
    mu   = None
    use_mu = (CFG.get('MU_MODE','none')=='per_comp' and CFG.get('mu_amp_comp',0)>0)
    if use_mu:
        mu = np.zeros((nB, qmax, s_max), dtype=np.float32)

    Q = np.empty(nB, dtype=np.int32)

    for b in range(nB):
        s = sizes[b]
        Qb = rng.integers(1, qmax+1)
        Q[b] = Qb

        # mixing probs
        if CFG['prob_model_cov']=='dirichlet':
            w = _dirichlet_probs(Qb, CFG['alpha_dir_cov'], rng).astype(np.float32)
        else:
            w = _epsilon_probs(Qb, CFG['eps_p_cov'], rng).astype(np.float32)
        prob[b,:Qb] = w

        # per-component params
        for k in range(Qb):
            rho0 = CFG['rho_base']
            rr = np.clip(rho0 + CFG['rho_jit_cov']*(2*rng.random()-1.0), 0.0, 0.95)
            tt = min(CFG['tau_max'], 0.95 - rr)
            rho[b,k] = rr
            tau[b,k] = tt

            vv = rng.standard_normal(s).astype(np.float32)
            vv /= (np.linalg.norm(vv)+1e-12)
            v[b,k,:s]  = vv

            vsb = np.exp(CFG['var_jit_logstd_comp'] * rng.standard_normal(s)).astype(np.float32)
            vs[b,k,:s] = vsb

            if use_mu:
                signs = np.where(rng.random(s)<0.5, -1.0, 1.0).astype(np.float32)
                mu[b,k,:s] = CFG['mu_amp_comp'] * signs

    return dict(
        idx_perm=idx_perm, sizes=sizes, qmax=qmax, Q=Q,
        prob=prob, rho=rho, tau=tau, v=v, vs=vs, mu=mu,
        cfg_misc=dict(core_scale=CFG.get('core_scale',1.0))
    )

# generate sample

def gen_batch_covGMM_blocks(P_batch, D, specs, CFG, seed=0, bid=0, use32=True):
    """
    Vectorized batch sampler.
    Inputs:
      - specs: make_block_cov_mix_specs 에서 반환한 packed dict
    Returns:
      X: (P_batch, D), L_cov: (P_batch, nB)  (선택된 component index)
    """
    rng = np.random.default_rng(seed+300_000+bid)

    idx_perm = specs['idx_perm']          # (D,)
    sizes    = specs['sizes']             # (nB,)
    nB       = len(sizes)
    s_max    = int(sizes.max())
    qmax     = int(specs['qmax'])

    prob = specs['prob']                  # (nB,qmax)
    rho  = specs['rho']                   # (nB,qmax)
    tau  = specs['tau']                   # (nB,qmax)
    v    = specs['v']                     # (nB,qmax,s_max)
    vs   = specs['vs']                    # (nB,qmax,s_max)
    mu   = specs['mu']                    # None or (nB,qmax,s_max)
    core_scale = specs['cfg_misc']['core_scale']

    # 1) component selection (categorical) via searchsorted
    cdf = np.cumsum(prob, axis=1)         # (nB,qmax)
    cdf[:, -1] = 1.0
    U = rng.random((P_batch, nB), dtype=np.float32)        # (P,nB)
    cdf_exp = np.broadcast_to(cdf[None, :, :], (P_batch, nB, qmax))
    L_cov = np.sum(U[..., None] > cdf_exp, axis=2).astype(np.int32)  # (P,nB)

    # 2) gather helpers
    def gather_param(param):
        """
        param: (nB, qmax) or (nB, qmax, s_max)
        returns:
          - if 2D -> (P, nB)
          - if 3D -> (P, nB, s_max)
        """
        if param is None:
            return None
        if param.ndim == 2:
            # (nB,qmax) -> (1,nB,qmax)
            X = param[None, ...]
            idx = L_cov[:, :, None]                         # (P,nB,1)
            out = np.take_along_axis(X, idx, axis=2)        # (P,nB,1)
            return np.squeeze(out, axis=2)                  # (P,nB)
        elif param.ndim == 3:
            # (nB,qmax,s_max) -> (1,nB,qmax,s_max)
            X = param[None, ...]
            # 인덱스를 (P,nB,1,s_max)로 확장해 axis=2에 맞춤
            idx = L_cov[:, :, None, None]                   # (P,nB,1,1)
            idx = np.broadcast_to(idx, (P_batch, nB, 1, param.shape[2]))
            out = np.take_along_axis(X, idx, axis=2)        # (P,nB,1,s_max)
            return np.squeeze(out, axis=2)                  # (P,nB,s_max)
        else:
            raise ValueError("param must be 2D or 3D")

    rho_sel = gather_param(rho)                 # (P,nB)
    tau_sel = gather_param(tau)                 # (P,nB)
    v_sel   = gather_param(v)                   # (P,nB,s_max)
    vs_sel  = gather_param(vs)                  # (P,nB,s_max)
    mu_sel  = gather_param(mu) if mu is not None else None  # (P,nB,s_max) or None

    # 3) noises
    Z  = rng.standard_normal((P_batch, nB, s_max)).astype(np.float32)  # iid
    g  = rng.standard_normal((P_batch, nB)).astype(np.float32)
    h  = rng.standard_normal((P_batch, nB)).astype(np.float32)

    # 4) compose samples (with padding)
    a_sel = np.clip(1.0 - rho_sel - tau_sel, 0.0, None)    # (P,nB)

    # indep term
    Xb = np.sqrt(a_sel)[..., None] * (vs_sel * Z)           # (P,nB,s_max)

    # one-vector term: broadcast g to s_max with an explicit ones
    one = np.ones((1, 1, s_max), dtype=np.float32)          # (1,1,s_max)
    Xb += np.sqrt(rho_sel)[..., None] * (g[..., None] * one)

    # rank-1 v v^T term
    Xb += np.sqrt(tau_sel)[..., None] * (h[..., None] * v_sel)

    # optional mean
    if mu_sel is not None:
        Xb += mu_sel

    if core_scale != 1.0:
        Xb *= core_scale

    # 5) unpad block-wise and restore original column order
    Xp_list = [Xb[:, b, :sizes[b]] for b in range(nB)]      # list of (P, s_b)
    Xp = np.concatenate(Xp_list, axis=1)                    # (P, D) in perm order

    inv_perm = np.empty_like(idx_perm)
    inv_perm[idx_perm] = np.arange(idx_perm.size)
    X = Xp[:, inv_perm]

    return _astype(X, use32), L_cov

# full generator, C, F, teacher W (tW)


def make_C_F_tW_from_CFG_covmix(CFG, D, m=None, alpha=None, P=None, seed=None):
    assert m is not None or alpha is not None
    if seed is None: seed = CFG.get('seed', 2025)
    if m is None: m = max(CFG['MIN_M'], int(D**alpha))
    if P is None: P = CFG['P_show']

    blocks = make_blocks(D, m, CFG['BLOCK_SIZE_MODEL'], CFG['GEO_P'], CFG['ZIPF_A'], seed)
    specs  = make_block_cov_mix_specs(blocks, CFG, seed=seed)

    X, L_cov = gen_batch_covGMM_blocks(P, D, specs, CFG, seed=seed, bid=0, use32=CFG['DTYPE32'])

    # per-column standardization
    X -= X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, ddof=0); std[std==0]=1.0
    C = X / std

    perm = None
    if CFG['PERMUTE_COLUMNS'] if 'PERMUTE_COLUMNS' in CFG else True:
        perm = np.random.default_rng(seed+41).permutation(D)
        C = C[:, perm]

    if perm is None:
        blocks_perm = [np.arange(S.start, S.stop) for S in blocks]
    else:
        blocks_perm = [np.array(perm[S]) for S in blocks]

    F  = get_F(D, CFG['N'], True, use32=CFG['DTYPE32'], seed=seed+101)
    tW = get_tildeW(D, CFG['M'], True, use32=CFG['DTYPE32'], seed=seed+103)
    if perm is not None:
        Pinv = np.empty_like(perm); Pinv[perm]=np.arange(D)
        F  = F[Pinv,:]; tW = tW[Pinv,:]

    info = dict(P=P, D=D, m=m, perm=perm, blocks=blocks, blocks_perm=blocks_perm,
                covmix_specs=specs, COV_MIXTURE_MODE=True)
    return C, F, tW, info

# C visualization

def show_C_block_structure(C, info, CFG):
    """
    우선순위:
      1) covmix_specs가 있으면, Q_b가 최대인 블록들만 후보
      2) 그 후보 중 평균 |off-diag corr| 가 가장 큰 블록 선택
      3) 선택 블록 안에서는 |corr| 최대인 좌표쌍 (r1,r2) 산점도/히스토그램
    fallback: covmix_specs 없거나 후보 비면 기존 max_corr 로직
    """
    import numpy as np
    import matplotlib.pyplot as plt

    P, D = C.shape
    blocks = info['blocks']                             # list of slices
    blocks_perm = info.get('blocks_perm', None)         # list of 1D index arrays (optional)
    specs = info.get('covmix_specs', None)              # packed dict (from make_block_cov_mix_specs)

    # 표준화된 C라면 (C^T C)/P = corr
    def _block_indices_list():
        if blocks_perm is not None:
            return [np.asarray(b, dtype=int) for b in blocks_perm]
        idxs = []
        for S in blocks:
            idxs.append(np.arange(S.start, S.stop, dtype=int))
        return idxs

    idx_list = _block_indices_list()
    sizes = [len(x) for x in idx_list]
    if max(sizes) < 2:
        # 블록 크기 1뿐이면 랜덤 페어 폴백
        rng = np.random.default_rng(CFG.get('seed', 2025) + 7777)
        r1, r2 = rng.integers(0, D, size=2)
        while r2 == r1:
            r2 = rng.integers(0, D)
        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1); plt.scatter(C[:, r1], C[:, r2], s=6, alpha=0.35)
        plt.title('No block structure (all size 1): random pair')
        plt.subplot(1,3,2); plt.hist(C[:, r1], bins=60, density=True); plt.title(f'Hist C[:,{r1}]')
        plt.subplot(1,3,3); plt.hist(C[:, r2], bins=60, density=True); plt.title(f'Hist C[:,{r2}]')
        plt.tight_layout(); plt.show()
        return

    # === 1) 후보 블록 ===
    cand = []
    if specs is not None and 'Q' in specs:
        Q_vec = np.asarray(specs['Q']).astype(int)          # (nB,)
        Qmax = int(Q_vec.max()) if Q_vec.size>0 else 0
        for b, idxb in enumerate(idx_list):
            if len(idxb) >= 2 and Q_vec[b] == Qmax:
                cand.append((b, idxb))
        if not cand:
            for b, idxb in enumerate(idx_list):
                if len(idxb) >= 2:
                    cand.append((b, idxb))
    else:
        for b, idxb in enumerate(idx_list):
            if len(idxb) >= 2:
                cand.append((b, idxb))

    # === 2) 후보 중 평균 |off-diag corr| 최대 블록 선택 ===
    if not cand:
        rng = np.random.default_rng(CFG.get('seed', 2025) + 909)
        r1, r2 = rng.integers(0, D, size=2)
        while r2 == r1:
            r2 = rng.integers(0, D)
        plt.figure(figsize=(12,4))
        plt.subplot(1,3,1); plt.scatter(C[:, r1], C[:, r2], s=6, alpha=0.35)
        plt.title('Fallback (no size≥2 block): random pair')
        plt.subplot(1,3,2); plt.hist(C[:, r1], bins=60, density=True); plt.title(f'Hist C[:,{r1}]')
        plt.subplot(1,3,3); plt.hist(C[:, r2], bins=60, density=True); plt.title(f'Hist C[:,{r2}]')
        plt.tight_layout(); plt.show()
        return

    scores = []
    for b, idxb in cand:
        Rb = (C[:, idxb].T @ C[:, idxb]) / P               # (s_b, s_b)
        s = len(idxb)
        up = np.triu_indices(s, 1)
        off = np.abs(Rb[up])
        mean_off = float(off.mean()) if off.size else 0.0
        scores.append((mean_off, b, idxb))
    scores.sort(reverse=True)
    mean_off, bidx, idx = scores[0]

    # === 3) 선택 블록 내 |corr| 최대 페어 ===
    s = len(idx)
    Rb = (C[:, idx].T @ C[:, idx]) / P
    up = np.triu_indices(s, 1)
    if up[0].size == 0:
        r1 = r2 = int(idx[0])
    else:
        a = int(np.argmax(np.abs(Rb[up])))
        i1, i2 = int(up[0][a]), int(up[1][a])
        r1, r2 = int(idx[i1]), int(idx[i2])

    # === 플롯 ===
    if 'global_heatmap' in globals():
        global_heatmap(C, info, CFG)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1); plt.scatter(C[:, r1], C[:, r2], s=6, alpha=0.35)
    plt.xlabel(f'C[:,{r1}]'); plt.ylabel(f'C[:,{r2}]')
    qinfo = ""
    if specs is not None and 'Q' in specs:
        qinfo = f", Q_b={int(specs['Q'][bidx])}"
    plt.title(f'Within-block scatter (block {bidx}{qinfo})')
    plt.subplot(1,3,2); plt.hist(C[:, r1], bins=60, density=True); plt.title(f'Hist C[:,{r1}]')
    plt.subplot(1,3,3); plt.hist(C[:, r2], bins=60, density=True); plt.title(f'Hist C[:,{r2}]')
    plt.tight_layout(); plt.show()

    # 콘솔 요약
    chosen_corr = float((C[:, r1] * C[:, r2]).mean())
    qb_disp = int(specs['Q'][bidx]) if specs is not None and 'Q' in specs else -1
    print(f"[block {bidx}] Q_b={qb_disp if qb_disp>=0 else 'NA'}, "
          f"mean |off-corr|={mean_off:.3f}, chosen |corr|={chosen_corr:.3f}, block size={s}")

# 3rd moment collapse utils

# ============================================================
#       T_b^{(U)}(p; i) = (1/√D) * sum_{r∈B_b} F_{r,i} * C_{p,r}
#       abs3_b = E_p[ |T_b^{(U)}|^3 ]
# ============================================================
import os, time, math, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import opt_einsum as oe


def abs3_blocks_fixed_U(C, F, blocks_perm, use32=True, ncol_chunk=128):
    if use32:
        C = np.asarray(C, dtype=np.float32)
        F = np.asarray(F, dtype=np.float32)
    else:
        C = np.asarray(C)
        F = np.asarray(F)

    P, D = C.shape
    D_F, N = F.shape
    assert D == D_F
    nB = len(blocks_perm)
    s  = int(len(blocks_perm[0]))
    assert all(len(b) == s for b in blocks_perm)

    H = F / np.sqrt(D)  # (D,N)
    abs3_per_block = np.empty(nB, dtype=np.float64)

    for b, idx in enumerate(blocks_perm):
        Cb = C[:, idx]      # (P,s)
        Hb = H[idx, :]      # (s,N)
        total = 0.0
        for j0 in range(0, N, ncol_chunk):
            j1 = min(N, j0 + ncol_chunk)
            G = Cb @ Hb[:, j0:j1]                          # (P,Nc)
            total += float(np.sum(np.abs(G).astype(np.float64) ** 3))  # ← 스칼라 누적
        abs3_per_block[b] = total / (P * N)

    return abs3_per_block


def be_third_sum_blocks_U(C, F, blocks_perm, use32=True, ncol_chunk=128):
    if use32:
        C = np.asarray(C, dtype=np.float32)
        F = np.asarray(F, dtype=np.float32)
    else:
        C = np.asarray(C)
        F = np.asarray(F)

    P, D = C.shape
    D_F, N = F.shape
    assert D == D_F
    nB = len(blocks_perm)
    s  = int(len(blocks_perm[0]))
    assert all(len(b) == s for b in blocks_perm)
    if __debug__:
        mask = np.zeros(D, dtype=bool)
        for idx in blocks_perm:
            mask[idx] = True
        assert mask.all()

    H = F / np.sqrt(D)

    # σ_{U,i} 
    mean_U  = np.zeros(N, dtype=np.float64)
    mean_U2 = np.zeros(N, dtype=np.float64)
    for j0 in range(0, N, ncol_chunk):
        j1 = min(N, j0 + ncol_chunk)
        Uc = C @ H[:, j0:j1]
        mu = Uc.mean(axis=0, dtype=np.float64)
        m2 = (Uc**2).mean(axis=0, dtype=np.float64)
        mean_U[j0:j1]  = mu
        mean_U2[j0:j1] = m2
    var_U   = np.clip(mean_U2 - mean_U**2, 0.0, None)
    sigma_U = np.sqrt(var_U + np.finfo(C.dtype).eps)

    # Σ_b E|T_b/σ|^3 
    S_BE = 0.0
    for b, idx in enumerate(blocks_perm):
        Cb = C[:, idx]
        Hb = H[idx, :]
        block_accum = 0.0
        for j0 in range(0, N, ncol_chunk):
            j1 = min(N, j0 + ncol_chunk)
            G   = Cb @ Hb[:, j0:j1]                   # (P,Nc)
            sig = sigma_U[j0:j1][None, :]             # (1,Nc)
            Z   = G / np.maximum(sig, np.finfo(G.dtype).tiny)
            block_accum += float(np.sum(np.abs(Z).astype(np.float64) ** 3))  # ← 스칼라 누적
        S_BE += block_accum / (P * N)

    return float(S_BE)

import numpy as np

# ---------- ν : T_b^(nu) ----------

def abs3_blocks_fixed_nu(C, tW, blocks_perm, use32=True, ncol_chunk=128):
    """
    Return: abs3_per_block[b] = mean_{p,j} | (sum_{r in B_b} (tW_{r,j}/√D) * C_{p,r}) |^3
    """
    if use32:
        C  = np.asarray(C,  dtype=np.float32)
        tW = np.asarray(tW, dtype=np.float32)
    else:
        C  = np.asarray(C)
        tW = np.asarray(tW)

    P, D = C.shape
    D_w, M = tW.shape
    assert D == D_w
    nB = len(blocks_perm)
    s  = int(len(blocks_perm[0]))
    assert all(len(b) == s for b in blocks_perm)

    H = tW / np.sqrt(D)  # (D, M)
    abs3_per_block = np.empty(nB, dtype=np.float64)

    for b, idx in enumerate(blocks_perm):
        Cb = C[:, idx]     # (P, s)
        Hb = H[idx, :]     # (s, M)
        total = 0.0
        for j0 in range(0, M, ncol_chunk):
            j1 = min(M, j0 + ncol_chunk)
            G = Cb @ Hb[:, j0:j1]  # (P, Nc)
            total += float(np.sum(np.abs(G).astype(np.float64) ** 3))
        abs3_per_block[b] = total / (P * M)

    return abs3_per_block


def be_third_sum_blocks_nu(C, tW, blocks_perm, use32=True, ncol_chunk=128):
    """
    Return: S_BE = sum_b E[ |T_b^(nu) / sigma_{nu,j}|^3 ] averaged over rows/cols.
    """
    if use32:
        C  = np.asarray(C,  dtype=np.float32)
        tW = np.asarray(tW, dtype=np.float32)
    else:
        C  = np.asarray(C)
        tW = np.asarray(tW)

    P, D = C.shape
    D_w, M = tW.shape
    assert D == D_w
    nB = len(blocks_perm)
    s  = int(len(blocks_perm[0]))
    assert all(len(b) == s for b in blocks_perm)

    H = tW / np.sqrt(D)  # (D, M)

    # σ_{nu,j} 
    mean_nu  = np.zeros(M, dtype=np.float64)
    mean_nu2 = np.zeros(M, dtype=np.float64)
    for j0 in range(0, M, ncol_chunk):
        j1 = min(M, j0 + ncol_chunk)
        Nu = C @ H[:, j0:j1]  # (P, Nc)
        mu = Nu.mean(axis=0, dtype=np.float64)
        m2 = (Nu**2).mean(axis=0, dtype=np.float64)
        mean_nu[j0:j1]  = mu
        mean_nu2[j0:j1] = m2
    var_nu   = np.clip(mean_nu2 - mean_nu**2, 0.0, None)
    sigma_nu = np.sqrt(var_nu + np.finfo(C.dtype).eps)

    # Σ_b E|T_b/σ|^3
    S_BE = 0.0
    for idx in blocks_perm:
        Cb = C[:, idx]
        Hb = H[idx, :]
        block_accum = 0.0
        for j0 in range(0, M, ncol_chunk):
            j1 = min(M, j0 + ncol_chunk)
            G   = Cb @ Hb[:, j0:j1]                   # (P, Nc)
            sig = sigma_nu[j0:j1][None, :]            # (1, Nc)
            Z   = G / np.maximum(sig, np.finfo(G.dtype).tiny)
            block_accum += float(np.sum(np.abs(Z).astype(np.float64) ** 3))
        S_BE += block_accum / (P * M)

    return float(S_BE)

# ---------- λ : Y_b (for L_k part) ----------

def _alpha_matrix(F, W, norm_mode='by_N_eval'):
    """
    Compute Alpha = [α_{r,k}] with
      α_{r,k} = (1/√(D N)) * sum_i F_{r,i} W_{i,k}     if norm_mode='by_N_eval'
                (1/√D) * sum_i F_{r,i} (W_{i,k}/√N)   if W already scaled by 1/√N
    We implement as: Alpha = (F @ W) / scale, where scale depends on mode.
    """
    D, N = F.shape
    N_w, K = W.shape
    assert N == N_w
    if norm_mode == 'by_N_eval':
        scale = np.sqrt(D * N)
    elif norm_mode == 'already_scaled_by_1_over_sqrtN':
        scale = np.sqrt(D)
    else:
        raise ValueError("norm_mode must be 'by_N_eval' or 'already_scaled_by_1_over_sqrtN'")
    return (F @ W) / scale  # (D, K)


def abs3_blocks_fixed_lambda_Y(C, F, W, blocks_perm, use32=True, ncol_chunk=128,
                               norm_mode='by_N_eval'):
    if use32:
        C = np.asarray(C, dtype=np.float32)
        F = np.asarray(F, dtype=np.float32)
        W = np.asarray(W, dtype=np.float32)
    else:
        C = np.asarray(C); F = np.asarray(F); W = np.asarray(W)

    P, D = C.shape
    D_F, N = F.shape
    N_w, K = W.shape
    assert D == D_F and N == N_w

    Alpha = _alpha_matrix(F, W, norm_mode=norm_mode)  # (D, K)
    nB = len(blocks_perm)
    s  = int(len(blocks_perm[0]))
    assert all(len(b) == s for b in blocks_perm)

    abs3_per_block = np.empty(nB, dtype=np.float64)
    for b, idx in enumerate(blocks_perm):
        Cb = C[:, idx]           # (P, s)
        Ab = Alpha[idx, :]       # (s, K)
        total = 0.0
        for j0 in range(0, K, ncol_chunk):
            j1 = min(K, j0 + ncol_chunk)
            G = Cb @ Ab[:, j0:j1]                      # (P, Nc)
            total += float(np.sum(np.abs(G).astype(np.float64) ** 3))
        abs3_per_block[b] = total / (P * K)

    return abs3_per_block


def be_third_sum_blocks_lambda_Y(C, F, W, blocks_perm, use32=True, ncol_chunk=128,
                                 norm_mode='by_N_eval'):
    if use32:
        C = np.asarray(C, dtype=np.float32)
        F = np.asarray(F, dtype=np.float32)
        W = np.asarray(W, dtype=np.float32)
    else:
        C = np.asarray(C); F = np.asarray(F); W = np.asarray(W)

    P, D = C.shape
    D_F, N = F.shape
    N_w, K = W.shape
    assert D == D_F and N == N_w

    Alpha = _alpha_matrix(F, W, norm_mode=norm_mode)  # (D, K)

    # σ_{L,k} 추정: L = C @ Alpha
    mean_L  = np.zeros(K, dtype=np.float64)
    mean_L2 = np.zeros(K, dtype=np.float64)
    for j0 in range(0, K, ncol_chunk):
        j1 = min(K, j0 + ncol_chunk)
        Lc = C @ Alpha[:, j0:j1]   # (P, Nc)
        mu = Lc.mean(axis=0, dtype=np.float64)
        m2 = (Lc**2).mean(axis=0, dtype=np.float64)
        mean_L[j0:j1]  = mu
        mean_L2[j0:j1] = m2
    var_L   = np.clip(mean_L2 - mean_L**2, 0.0, None)
    sigma_L = np.sqrt(var_L + np.finfo(C.dtype).eps)

    # Σ_b E|Y_b/σ|^3
    S_BE = 0.0
    for idx in blocks_perm:
        Cb = C[:, idx]           # (P, s)
        Ab = Alpha[idx, :]       # (s, K)
        block_accum = 0.0
        for j0 in range(0, K, ncol_chunk):
            j1 = min(K, j0 + ncol_chunk)
            G   = Cb @ Ab[:, j0:j1]                  # (P, Nc)
            sig = sigma_L[j0:j1][None, :]            # (1, Nc)
            Z   = G / np.maximum(sig, np.finfo(G.dtype).tiny)
            block_accum += float(np.sum(np.abs(Z).astype(np.float64) ** 3))
        S_BE += block_accum / (P * K)

    return float(S_BE)


# -----------------------------------------------
def compute_abs3_stats_for(C, F, tW, info, CFG):
    """
    Returns dict with:
      - mean_abs3
      - target_scale = (m/D)^(3/2)
      - elapsed_s
    """
    t0 = time.time()
    P, D = C.shape
    m = info.get('m', None) or CFG.get('m', None)  # try to carry m for target scale
    W = get_F(CFG["N"], CFG['K'], True, use32=CFG['DTYPE32'], seed=CFG['seed']+107)

    t = time.time()
    T_b_U = abs3_blocks_fixed_U(C, F, info['blocks_perm'], use32=CFG['DTYPE32'])
    T_b_nu = abs3_blocks_fixed_nu(C, tW, info['blocks_perm'], use32=CFG['DTYPE32'])
    T_b_Y = abs3_blocks_fixed_lambda_Y(C, F, W, info['blocks_perm'], use32=CFG['DTYPE32'])

    mean_T_b_U = float(np.mean(T_b_U))
    mean_T_b_nu = float(np.mean(T_b_nu))
    mean_T_b_Y = float(np.mean(T_b_Y))

    print(f"    [abs3] Computed per-block abs3 in {time.time()-t:.2f}s")

    t = time.time()
    sum_T_b_U = be_third_sum_blocks_U(C, F, info['blocks_perm'], use32=CFG['DTYPE32'])
    sum_T_b_nu = be_third_sum_blocks_nu(C, tW, info['blocks_perm'], use32=CFG['DTYPE32'])
    sum_T_b_Y = be_third_sum_blocks_lambda_Y(C, F, W, info['blocks_perm'], use32=CFG['DTYPE32'])
    print(f"    [abs3] Computed scaled abs3 sum in {time.time()-t:.2f}s")
    target_scale = None
    if (m is not None) and (D is not None):
        target_scale = (m / D) ** 1.5

    return dict(
        T_b_U_mean=mean_T_b_U,
        T_b_nu_mean=mean_T_b_nu,
        T_b_Y_mean=mean_T_b_Y,
        T_b_U_sum=sum_T_b_U,
        T_b_nu_sum=sum_T_b_nu,
        T_b_Y_sum=sum_T_b_Y,
        target_scale=target_scale,
        elapsed_s=float(time.time() - t0)
    )

# -----------------------------------------------
def one_pass_abs3(D, m, CFG):
    """
    - make_C_F_tW_from_CFG_covmix 를 그대로 사용
    - (C,F, tW, info)에서 F와 blocks_perm만 활용
    """
    P = int(CFG["P_cap"]) if P is None else int(P)

    t = time.time()
    C, F, tW, info = make_C_F_tW_from_CFG_covmix(CFG, D, m=m, P=P)
    print(f"[abs3] Generated C,F for D={D}, m={m}, P={P} in {time.time()-t:.2f}s")
    info = dict(info)
    info['m'] = m

    t = time.time()
    stats = compute_abs3_stats_for(C, F, tW, info, CFG)
    print(f"[abs3] Computed abs3 stats in {time.time()-t:.2f}s")
    out = dict(D=D, m=m, P=P, **stats)
    return out

# -----------------------------------------------
# Caching helpers
# -----------------------------------------------
def get_abs3_filename(D_fixed, m_range, CFG):
    return (
        f"./power_law_analysis/abs3_data_D{D_fixed}_N{CFG['N']}_m{m_range[0]}_{m_range[-1]}_"
        f"P{CFG['P_cap']}.csv"
    )

# -----------------------------------------------
def generate_or_load_abs3_data(D_fixed, m_range, CFG):
    filename = get_abs3_filename(D_fixed, m_range, CFG)

    if os.path.exists(filename):
        df = pd.read_csv(filename)
        # 간단한 일치성 체크
        if (df['D'].iloc[0] == D_fixed) and set(df['m'].values) == set(m_range):
            print(f"Data loaded successfully from {filename}, {len(df)} rows")
            return df
        else:
            print("Cached data doesn't match parameters, regenerating...")

    rows = []
    for i, m in enumerate(m_range):
        stats = one_pass_abs3(D_fixed, m, CFG)
        rows.append(stats)

    df = pd.DataFrame(rows).sort_values('m').reset_index(drop=True)
    df.to_csv(filename, index=False)
    print(f"Data saved to {filename}")

    return df

### KS residual

def compute_stats_for(C, F, tW, CFG):
    P, D = C.shape
    N = CFG['N']


    # KS
    # colsU = min(CFG['KS_COLS_U'], U.shape[1])
    # colsN = min(CFG['KS_COLS_NU'], nu.shape[1])

    # ks_U  = float(np.mean([ks_standardized(U[:,j])  for j in range(colsU)]))
    # ks_nu = float(np.mean([ks_standardized(nu[:,j]) for j in range(colsN)]))
    
    t =  time.time()
    U  = C @ (F/np.sqrt(D))
    colsU = U.shape[1]
    ks_U = ks_standardized_matrix(U[:, :colsU])
    print(f"ks_U time: {time.time()-t:.2f}s")

    t =  time.time()
    nu = C @ (tW/np.sqrt(D))
    colsN = nu.shape[1]
    ks_nu = ks_standardized_matrix(nu[:, :colsN])
    print(f"ks_nu time: {time.time()-t:.2f}s")

    # lambda
    t =  time.time()
    Wl = get_F(N, CFG['K'], True, use32=CFG['DTYPE32'], seed=CFG['seed']+107)
    norm = 1.0/np.sqrt(N)
    fU = np.tanh(U)
    lam = (fU - fU.mean(axis=0, keepdims=True)) @ (Wl * norm)

    colsLamda = lam.shape[1]
    ks_la = ks_standardized_matrix(lam[:, :colsLamda])
    print(f"ks_la time: {time.time()-t:.2f}s")
    # residuals 

    # R1:  | E[f(U_i)f(U_j)] - ( a_i a_j + (1/D)(F^T F)_{ij} * b_i b_j ) |
    # a_i = E[f(U_i)],  b_i = E[U_i f(U_i)]
    t =  time.time()
    P, D = C.shape
    N = F.shape[1]

    a = fU.mean(axis=0)                       # (N,)
    b = (U * fU).mean(axis=0)                 # (N,)
    EfUfU = (fU.T @ fU) / P                   # (N,N)
    FtF_over_D = (F.T @ F) / D                # (N,N)

    pred_R1 = np.outer(a, a) + FtF_over_D * np.outer(b, b)  # (N,N)
    iu, ju = np.triu_indices(N, k=1)
    R_1 = float(np.mean(np.abs(EfUfU[iu, ju] - pred_R1[iu, ju])))
    print(f"R1 time: {time.time()-t:.2f}s")

    # R2:  | E[C^T f(U)] - (1/√D) * F * E[U f(U)] |
    t =  time.time()
    ECf   = (C.T @ fU) / P                    # (D,N)
    EUf   = b                                 # (N,)  (재사용)
    predM = F * (EUf[np.newaxis, :] / np.sqrt(D))
    R_2 = float(np.mean(np.abs(ECf - predM)))
    print(f"R2 time: {time.time()-t:.2f}s")
    return dict(ks_U=ks_U, ks_nu=ks_nu, ks_la=ks_la, R_1=R_1, R_2=R_2)

def one_pass_covmix(D, m, CFG):
    P = int(CFG['P_cap'])
    t =  time.time()
    C, F, tW, info = make_C_F_tW_from_CFG_covmix(CFG, D, m=m, P=P)
    print(f"make_C_F_tW_from_CFG_covmix time: {time.time()-t:.2f}s")

    t =  time.time()
    stats = compute_stats_for(C, F, tW, CFG)
    stats.update(dict(P=P, m=m))
    print(f"compute_stats_for time: {time.time()-t:.2f}s")
    return stats

def sweep_mlist(CFG):
    rows=[]
    for m in CFG['m_list']:
        for D in CFG['D_list']:
            print(f"Processing D={D}, m={m}")
            rows.append(dict(D=D, **one_pass_covmix(D, m, CFG)))
    df = pd.DataFrame(rows).sort_values(['m','D']).reset_index(drop=True)
    df['scale'] = np.sqrt(df['m']/df['D'])
    for key in ['ks_U','ks_nu','ks_la','R_1','R_2']:
        df[key+'_scaled'] = df[key]/df['scale']
    return df

def plot_multi_m(df, metric, title, CFG):
    plt.figure(figsize=(6.8,4.4))
    for m in sorted(df['m'].unique()):
        dfm = df[df.m==m]
        plt.plot(dfm['D'], dfm[metric], 'o-', label=f'm={m}')
    # add guide line using first series scale
    m0 = sorted(df['m'].unique())[0]
    d0 = df[df.m==m0]
    ref = (d0[metric].iloc[0] / np.sqrt(m0/d0['D'].iloc[0])) * np.sqrt(m0/d0['D'])
    plt.plot(d0['D'], ref, '--', label=f'guide ∝ √(m/D) (m={m0})')
    if metric=='ks_la' and CFG['LAMBDA_NORM'].startswith('by_N'):
        floor = 1.0/np.sqrt(CFG['N'])
        plt.axhline(floor, color='k', ls=':', lw=1.1, label='~1/√N_eval floor')
    plt.xscale('log'); plt.yscale('log'); plt.xlabel('D (log)'); plt.ylabel(metric+' (log)')
    plt.title(title); plt.legend(); plt.tight_layout(); plt.show()

def plot_multi_m_scaled(df, metric, title):
    plt.figure(figsize=(6.8,4.4))
    for m in sorted(df['m'].unique()):
        dfm = df[df.m==m]
        plt.plot(dfm['D'], dfm[metric]/np.sqrt(dfm['m']/dfm['D']), 's-', label=f'm={m}')
    plt.xscale('log'); plt.yscale('log'); plt.xlabel('D (log)'); plt.ylabel(metric+'/√(m/D) (log)')
    plt.title(title+' (scaled)'); plt.legend(); plt.tight_layout(); plt.show()


import os

def get_data_filename(D_fixed, m_range, CFG):
    """Generate a unique filename based on parameters"""
    return f"./power_law_analysis/power_analysis_data_D{D_fixed}_N{CFG['N']}_m{m_range[0]}_{m_range[-1]}_P{CFG['P_cap']}.csv"

def generate_or_load_power_data(D_fixed, m_range, CFG):
    """Generate power analysis data or load from cache if it exists"""
    filename = get_data_filename(D_fixed, m_range, CFG)
    
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        if set(df['m'].values) == set(m_range) and df['D'].iloc[0] == D_fixed:
            print(f"Data loaded successfully from {filename}, {len(df)} rows")
            return df
        else:
            print("Cached data doesn't match parameters, regenerating...")
    
    print(f"Generating new data for D={D_fixed}, m_range={m_range}")
    print(f"Will save to {filename}")
    
    # Generate data for various m values
    rows = []
    for i, m in enumerate(m_range):
        print(f"  Processing m={m} ({i+1}/{len(m_range)})")
        stats = one_pass_covmix(D_fixed, m, CFG)
        rows.append(dict(D=D_fixed, **stats))
    
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    print(f"Data saved to {filename}")
    return df

def plot_power_analysis(D_fixed, m_range, CFG, metrics=['ks_U', 'ks_nu', 'ks_la'], custom_powers=None):
    """
    Simple visualization for power analysis with custom slope lines
    
    Args:
        custom_powers: dict like {'ks_U': 0.5, 'ks_nu': 0.6, 'ks_la': 0.4} 
                      to show slope visualization with specified powers
    """
    print(f"Loading/generating data for D={D_fixed}, m_range={m_range}")
    
    # Load or generate raw data
    df = generate_or_load_power_data(D_fixed, m_range, CFG)
    
    if custom_powers is None:
        custom_powers = {metric: 0.5 for metric in metrics}  # Default to 0.5
    
    print(f"Using powers: {custom_powers}")
    
    # Simple visualization - only original plots with custom slope lines
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4))
    if len(metrics) == 1:
        axes = [axes]
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        power = custom_powers.get(metric, 0.5)
        
        # Plot original data
        ax.loglog(df['m'], df[metric], 'o-', color=f'C{idx}', markersize=4, 
                 label='Data', linewidth=2)
        
        # Add custom power slope line for visualization
        m_min, m_max = df['m'].min(), df['m'].max()
        m_range_line = np.array([m_min, m_max])
        
        # Choose a reference point (middle of data) and draw line with custom slope
        m_ref = np.sqrt(m_min * m_max)  # geometric mean
        ref_idx = np.argmin(np.abs(df['m'] - m_ref))
        y_ref = df[metric].iloc[ref_idx]
        
        # Line: y = y_ref * (m/m_ref)^power
        y_line = y_ref * (m_range_line / m_ref) ** power
        
        ax.loglog(m_range_line, y_line, '--', color='red', linewidth=2, alpha=0.8,
                 label=f'∝ m^{power:.1f} slope')
        
        ax.set_xlabel('m (log)', fontsize=12)
        ax.set_ylabel(f'{metric} (log)', fontsize=12)
        ax.set_title(f'{metric} vs m (D={D_fixed})\nCustom power: {power:.1f}', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print(f"POWER VISUALIZATION (D={D_fixed})")
    print("="*60)
    for metric, power in custom_powers.items():
        print(f"{metric:10s}: using power = {power:6.1f} (∝ m^{power:.1f})")
    print("="*60)
    
    return custom_powers, df

### collapse check and visualization utils

def find_beta_collapse_form(all_data, CFG, metrics=['ks_U', 'ks_nu', 'ks_la'], 
                           m_over_D_min=1/256, m_over_D_max=1/8):

    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    D_list = sorted(combined_df['D'].unique())
    combined_df['m_over_D'] = combined_df['m'] / combined_df['D']
    # Filter for large m only
    
    
    large_m_df = combined_df[combined_df['m_over_D'] >= m_over_D_min].copy()
    large_m_df = large_m_df[large_m_df['m_over_D'] <= m_over_D_max].copy()

    print(f"m range in fit: {large_m_df['m'].min()} to {large_m_df['m'].max()}")
    print(f"D range in fit: {large_m_df['D'].min()} to {large_m_df['D'].max()}")
    
    # Fit β for each metric
    results = {}
    
    fig, axes = plt.subplots(2, len(metrics), figsize=(5*len(metrics), 10))
    if len(metrics) == 1:
        axes = axes.reshape(-1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(D_list)))
    
    for idx, metric in enumerate(metrics):
        print(f"\n--- Fitting {metric} for (m/D)^β form ---")
        
        # Prepare data for fitting: log(y) vs log(m/D)
        # Model: y = A * (m/D)^β  =>  log(y) = log(A) + β*log(m/D)
        
        y_vals = large_m_df[metric].values
        m_over_D_vals = large_m_df['m_over_D'].values
        
        # Take logs
        log_y = np.log(y_vals)
        log_m_over_D = np.log(m_over_D_vals)
        
        # Linear regression: log(y) = log(A) + β*log(m/D)
        # X = [1, log(m/D)]  (intercept, slope)
        X = np.column_stack([np.ones(len(log_y)), log_m_over_D])
        
        # Solve: X @ [log(A), β] = log(y)
        coeffs, residuals, rank, s = np.linalg.lstsq(X, log_y, rcond=None)
        log_A, beta = coeffs
        
        # Calculate R²
        y_pred = X @ coeffs
        ss_tot = np.sum((log_y - np.mean(log_y))**2)
        ss_res = np.sum((log_y - y_pred)**2)
        r_squared = 1 - (ss_res / ss_tot)
        
        results[metric] = {
            'beta': beta,
            'log_A': log_A,
            'A': np.exp(log_A),
            'r_squared': r_squared,
            'n_points': len(log_y)
        }
        
        print(f"  β = {beta:.4f}")
        print(f"  A = {np.exp(log_A):.6f}")
        print(f"  R² = {r_squared:.6f}")
        
        # Plot 1: Original data and fitted curves in (m/D)^β vs y space
        ax1 = axes[0, idx]
        
        # Calculate (m/D)^β for plotting
        large_m_df[f'{metric}_scale'] = large_m_df['m_over_D'] ** beta
        
        # Plot data for each D
        for i, D in enumerate(D_list):
            df_D = large_m_df[large_m_df['D'] == D]
            if len(df_D) > 0:
                ax1.loglog(df_D[f'{metric}_scale'], df_D[metric], 'o', 
                          color=colors[i], label=f'D={D}', markersize=4)
        
        # Add fitted line: y = A * (m/D)^β, so in (m/D)^β space, y = A * x
        x_min = large_m_df[f'{metric}_scale'].min()
        x_max = large_m_df[f'{metric}_scale'].max()
        x_range = np.array([x_min, x_max])
        y_fit = np.exp(log_A) * x_range
        
        ax1.loglog(x_range, y_fit, '--', color='red', linewidth=2.5, alpha=0.8,
                  label=f'Fitted')
        
        ax1.set_xlabel(f'(m/D)^{beta:.3f} (log)', fontsize=11)
        ax1.set_ylabel(f'{metric} (log)', fontsize=11)
        ax1.set_title(f'{metric}: Collapse', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)
        
        # Plot 2: Residual analysis
        ax2 = axes[1, idx]
        
        # Plot residuals vs m/D
        residuals_vals = log_y - y_pred
        ax2.semilogx(m_over_D_vals, residuals_vals, 'o', alpha=0.6, markersize=3)
        ax2.axhline(0, color='red', linestyle='--', alpha=0.8)
        ax2.set_xlabel('m/D (log)', fontsize=11)
        ax2.set_ylabel('log(y) - log(y_fitted)', fontsize=11)
        ax2.set_title(f'{metric}: Fit residuals\nStd = {np.std(residuals_vals):.4f}', fontsize=11)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Summary table
    print("\n" + "="*60)
    print("FITTED COLLAPSE EXPONENTS: (m/D)^β FORM")
    print("="*60)
    print(f"{'Metric':<10} {'β':<8} {'A':<12} {'R²':<8} {'N points':<8}")
    print("-"*60)
    
    for metric in metrics:
        r = results[metric]
        print(f"{metric:<10} {r['beta']:<8.4f} {r['A']:<12.6f} "
              f"{r['r_squared']:<8.4f} {r['n_points']:<8d}")
    
    print("-"*60)
    print("β: exponent in (m/D)^β scaling for perfect collapse")
    print("A: amplitude coefficient")
    print("R²: coefficient of determination (higher = better fit)")
    print("="*60)
    
    # Test if β ≈ 0.5 (theory prediction: √(m/D) = (m/D)^0.5)
    print("\nTHEORY COMPARISON:")
    for metric in metrics:
        beta = results[metric]['beta']
        deviation = abs(beta - 0.5)
        status = "✓ EXCELLENT" if deviation < 0.05 else (
                 "✓ GOOD" if deviation < 0.1 else (
                 "~ OK" if deviation < 0.2 else "✗ POOR"))
        print(f"{metric:<10}: β = {beta:.4f}, |β - 0.5| = {deviation:.4f} {status}")
    
    return results

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- helper: P -> alpha 매핑 & RGBA 생성 (최소 추가) ---
def _alpha_from_P(P_series, alpha_min=0.25, alpha_max=0.95, scale='log'):
    P = np.asarray(P_series, float)
    if scale == 'log':
        P = np.log(np.maximum(P, 1.0))
    pmin, pmax = P.min(), P.max()
    if pmax - pmin < 1e-12:
        w = np.ones_like(P)
    else:
        w = (P - pmin) / (pmax - pmin)
    return alpha_min + w * (alpha_max - alpha_min)


def plot_unified_abs3_collapse_scatter(all_data, CFG, fit_results, 
                                   metrics=['T_b_U_sum', 'T_b_nu_sum', 'T_b_Y_sum'],
                                   m_over_D_max=5e-1,
                                   alpha_min=0.25, alpha_max=0.95, alpha_scale='log'):
    """
    Unified KS collapse scatter plot: y vs m/D with fitted slope lines
    Each metric shows its own ξ slope: y ∝ (m/D)^ξ
    """
    print("=== UNIFIED KS COLLAPSE SCATTER PLOT ===")
    
    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df['m_over_D'] = combined_df['m'] / combined_df['D']
    D_list = sorted(combined_df['D'].unique())

    # P -> per-point alpha (없으면 균일 alpha)
    if 'P' in combined_df.columns:
        combined_df['_alpha'] = _alpha_from_P(combined_df['P'],
                                              alpha_min=alpha_min,
                                              alpha_max=alpha_max,
                                              scale=alpha_scale)
    else:
        combined_df['_alpha'] = alpha_max

    combined_df = combined_df[combined_df['m_over_D'] <= m_over_D_max]
    # Create single plot
    fig, ax = plt.subplots(1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(D_list)))
    markers = ['o', 's', '^']  # Different markers
    linestyles = ['-', '--', '-.']  # Different line styles for metrics
    metric_labels = {
        'T_b_U_sum': r'$\sum_{b=1}^{n_b}|T_b^{(U)}|^3$',
        'T_b_nu_sum':r'$\sum_{b=1}^{n_b}|T_b^{(\nu)}|^3$',
        'T_b_Y_sum': r'$\sum_{b=1}^{n_b}|Y_b|^3$',
    }
    
    for metric_idx, metric in enumerate(metrics):
        marker = markers[metric_idx % len(markers)]
        linestyle = linestyles[metric_idx % len(linestyles)]  
        
        for i, D in enumerate(D_list):
            df_D = combined_df[combined_df['D'] == D]
            
            # alpha loop
            for P in sorted(df_D['P'].unique()):
                df_D_P = df_D[df_D['P'] == P]
                df_D_P = df_D_P.sort_values(by='m_over_D')

                ax.loglog(df_D_P['m_over_D'], df_D_P[metric], marker=marker,
                         color=colors[i], linestyle=linestyle,
                         markersize=4, alpha=df_D_P['_alpha'].iloc[0], linewidth=1.5)
    
    
    # Labels and title
    ax.set_xlabel(r'$m/D$')
    ax.set_ylabel(r'$\sum_{b=1}^{n_b}|Z_b|^3$', fontsize=8)
    ax.set_title(r'$\sum_{b=1}^{n_b} |Z_b|^3 \propto (m/D)^{3\beta/2-1}$', fontsize=8)

    # Create 2-section legend
    from matplotlib.lines import Line2D
    
    # Section 1: D values (colors) - arranged horizontally
    legend1_elements = []
    for i, D in enumerate(D_list):
        legend1_elements.append(Line2D([0], [0], marker=None, color=colors[i], 
                                     linestyle='-', markersize=4, label=f'D={D}'))
    
    # Section 2: ξ values
    legend2_elements= []
    for metricdx, metric in enumerate(metrics):
        if metric in fit_results:
            xi = fit_results[metric]['beta']
            if 'T_b_U_sum' in metric:
                subscript = 'U'
                marker_shape = 'o'
            elif 'T_b_nu_sum' in metric:
                subscript = r'\nu'
                marker_shape = 's'
            elif 'T_b_Y_sum' in metric:
                subscript = r'\lambda'
                marker_shape = '^'
            else:
                subscript = metric
            legend2_elements.append(Line2D([0], [0], marker=marker_shape, color='black',
                                         linestyle='None', markersize=4, alpha=0.5,
                                         label=rf'$\beta_{{{subscript}}} = {xi*2:.3f}$'))
    

    # Create two legends with better positioning
    dimensions_legend = fig.legend(handles=legend1_elements,
                                title='Dimensions',
                                bbox_to_anchor=(0.15, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)
    
    exponents_legend = fig.legend(handles=legend2_elements,
                                title='Exponents',
                                bbox_to_anchor=(0.35, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)
    
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    gx = np.log10([x_min, x_max]); gy = np.log10([y_min, y_max])
    x2 = 10**(gx[1] - 0.25*(gx[1]-gx[0]))         
    x1 = 10**(np.log10(x2) - 0.3*(gx[1]-gx[0]))   
    y2 = 10**(gy[0] + 0.60*(gy[1]-gy[0]))          
    slope = 0.5
    y1 = y2 * (x1/x2)**slope
    ax.plot([x1, x2], [y1, y2], 'k-', lw=1.2, alpha=0.9, zorder=4)
    ax.text(1.7*np.sqrt(x1*x2), np.sqrt(y1*y2), r'$\sim 1/2$',
            ha='left', va='bottom', fontsize=6, color='k')

    ax.grid(True, alpha=0.3)
    # plt.tight_layout()
    plt.savefig("./figures/unified_abs3_collapse_scatter.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    
    return combined_df


def plot_unified_ks_collapse_scatter(all_data, CFG, fit_results, 
                                   metrics=['ks_U', 'ks_nu', 'ks_la'],
                                   m_over_D_max=5e-1,
                                   alpha_min=0.25, alpha_max=0.95, alpha_scale='log'):
    """
    Unified KS collapse scatter plot: y vs m/D with fitted slope lines
    Each metric shows its own ξ slope: y ∝ (m/D)^ξ
    - alpha_scale: 'log' (default) or 'linear'  # P 스케일에 따른 투명도 매핑
    """
    print("=== UNIFIED KS COLLAPSE SCATTER PLOT ===")
    
    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df['m_over_D'] = combined_df['m'] / combined_df['D']
    D_list = sorted(combined_df['D'].unique())

    # P -> per-point alpha (없으면 균일 alpha)
    if 'P' in combined_df.columns:
        combined_df['_alpha'] = _alpha_from_P(combined_df['P'],
                                              alpha_min=alpha_min,
                                              alpha_max=alpha_max,
                                              scale=alpha_scale)
    else:
        combined_df['_alpha'] = alpha_max
    
    combined_df = combined_df[combined_df['m_over_D'] <= m_over_D_max]
    # Create single plot
    fig, ax = plt.subplots(1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(D_list)))
    markers = ['o', 's', '^']  # Different markers
    linestyles = ['-', '--', '-.']
    metric_labels = {
        'ks_U': r'$d_{\mathrm{KS}}(U, Z)$',
        'ks_nu': r'$d_{\mathrm{KS}}(\nu, Z)$',
        'ks_la': r'$d_{\mathrm{KS}}(\lambda, Z)$'
    }
    
    for metric_idx, metric in enumerate(metrics):
        marker = markers[metric_idx % len(markers)]
        linestyle = linestyles[metric_idx % len(linestyles)]
        
        for i, D in enumerate(D_list):
            df_D = combined_df[combined_df['D'] == D]
            
            # alpha loop
            for P in sorted(df_D['P'].unique()):
                df_D_P = df_D[df_D['P'] == P]
                df_D_P = df_D_P.sort_values(by='m_over_D')

                ax.loglog(df_D_P['m_over_D'], df_D_P[metric], marker=marker,
                         color=colors[i], linestyle=linestyle,
                         markersize=4, alpha=df_D_P['_alpha'].iloc[0], linewidth=1.5)
    
    
    # Labels and title
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$m/D$')
    ax.set_ylabel(r'$d_{\mathrm{KS}}$')
    ax.set_title(r'KS distance: $d_{\mathrm{KS}} \propto (m/D)^{3\beta/2-1}$')

    # Create 2-section legend
    from matplotlib.lines import Line2D
    
    # Section 1: D values (colors)
    legend1_elements = []
    for i, D in enumerate(D_list):
        legend1_elements.append(Line2D([0], [0], marker='o', color=colors[i], 
                                     linestyle='-', markersize=4, label=f'D={D}'))

    # Section 2: ξ values
    legend2_elements= []
    for metricdx, metric in enumerate(metrics):
        if metric in fit_results:
            xi = fit_results[metric]['beta']
            if 'ks_U' in metric:
                subscript = 'U'
                marker_shape = 'o'
            elif 'ks_nu' in metric:
                subscript = r'\nu'
                marker_shape = 's'
            elif 'ks_la' in metric:
                subscript = r'\lambda'
                marker_shape = '^'
            else:
                subscript = metric
            legend2_elements.append(Line2D([0], [0], marker=marker_shape, color='black',
                                         linestyle='None', markersize=4, alpha=0.5,
                                         label=rf'$\beta_{{{subscript}}} = {xi*2:.3f}$'))

    # Two legends
    dimensions_legend = fig.legend(handles=legend1_elements,
                                title='Dimensions',
                                bbox_to_anchor=(0.15, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)
    
    exponents_legend = fig.legend(handles=legend2_elements,
                                title='Exponents',
                                bbox_to_anchor=(0.35, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    gx = np.log10([x_min, x_max]); gy = np.log10([y_min, y_max])
    x2 = 10**(gx[1] - 0.15*(gx[1]-gx[0]))          # 오른쪽에서 8% 안쪽
    x1 = 10**(np.log10(x2) - 0.3*(gx[1]-gx[0]))   # 가로 ~0.35 decade 길이
    y2 = 10**(gy[0] + 0.40*(gy[1]-gy[0]))          # 아래에서 10% 위
    slope = 0.5
    y1 = y2 * (x1/x2)**slope
    ax.plot([x1, x2], [y1, y2], 'k-', lw=1.2, alpha=0.9, zorder=4)
    ax.text(1.5*np.sqrt(x1*x2), np.sqrt(y1*y2), r'$\sim 1/2$',
            ha='left', va='bottom', fontsize=6, color='k')

    ax.grid(True, alpha=0.3)
    # plt.tight_layout()
    plt.savefig("./figures/unified_ks_collapse_scatter.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    
    return combined_df

def plot_unified_residual_collapse_scatter(all_data, CFG, fit_results_residual,
                                         metrics=['R_1', 'R_2'],
                                         m_over_D_max=5e-1,
                                         alpha_min=0.25, alpha_max=0.95, alpha_scale='log'):
    """
    Unified residual collapse scatter plot: R vs m/D with fitted slope lines
    - alpha_scale: 'log' (default) or 'linear'
    """
    print("=== UNIFIED RESIDUAL COLLAPSE SCATTER PLOT ===")
    
    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df['m_over_D'] = combined_df['m'] / combined_df['D']
    D_list = sorted(combined_df['D'].unique())
    # P -> per-point alpha
    if 'P' in combined_df.columns:
        combined_df['_alpha'] = _alpha_from_P(combined_df['P'],
                                              alpha_min=alpha_min,
                                              alpha_max=alpha_max,
                                              scale=alpha_scale)
    else:
        combined_df['_alpha'] = alpha_max
    
    combined_df = combined_df[combined_df['m_over_D'] <= m_over_D_max]
    # Create single plot
    fig, ax = plt.subplots(1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(D_list)))
    markers = ['o', 's']  # Different markers for R_1, R_2
    linestyles = ['-', '--']  # (유지, scatter로 전환)
    
    # Plot points for each metric
    for metric_idx, metric in enumerate(metrics):
        marker = markers[metric_idx % len(markers)]
        linestyle = linestyles[metric_idx % len(linestyles)]
        
        for i, D in enumerate(D_list):
            df_D = combined_df[combined_df['D'] == D]
            
            # alpha loop
            for P in sorted(df_D['P'].unique()):
                df_D_P = df_D[df_D['P'] == P]
                # df_D_P sorting
                df_D_P = df_D_P.sort_values(by='m_over_D')

                ax.loglog(df_D_P['m_over_D'], df_D_P[metric], marker=marker,
                         color=colors[i], linestyle=linestyle,
                         markersize=4, alpha=df_D_P['_alpha'].iloc[0], linewidth=1.5)
    
    # Labels and title
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$m/D$')
    ax.set_ylabel(r'Residual')
    ax.set_title(r'Residuals: $R \propto (m/D)^{\gamma}$')
    
    # Create 2-section legend
    from matplotlib.lines import Line2D
    
    # Section 1: D values (colors)
    legend1_elements = []
    for i, D in enumerate(D_list):
        legend1_elements.append(Line2D([0], [0], marker='o', color=colors[i],
                                     linestyle='-', markersize=4, label=f'D={D}'))
    
    # Section 2: ξ values
    legend2_elements = []
    for metric_idx, metric in enumerate(metrics):
        if metric in fit_results_residual:
            xi = fit_results_residual[metric]['beta']
            if 'R_1' in metric:
                subscript = 'R_1'
                marker_shape = 'o'
            elif 'R_2' in metric:
                subscript = 'R_2'
                marker_shape = 's'
            else:
                subscript = metric
            legend2_elements.append(Line2D([0], [0], marker=marker_shape, color='black',
                                         linestyle='None', markersize=4, alpha=0.5,
                                         label=rf'$\gamma_{{{subscript}}} = {xi:.3f}$'))
    
    

    dimensions_legend = fig.legend(handles=legend1_elements,
                                title='Dimensions',
                                bbox_to_anchor=(0.15, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)
    
    exponents_legend = fig.legend(handles=legend2_elements,
                                title='Exponents',
                                bbox_to_anchor=(0.35, 0.90), 
                                loc='upper left',
                                frameon=True,
                                fancybox=True,
                                shadow=False,
                                fontsize=6,
                                borderaxespad=0,
                                columnspacing=0.5,
                                framealpha=0)
    
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    gx = np.log10([x_min, x_max]); gy = np.log10([y_min, y_max])
    x2 = 10**(gx[1] - 0.15*(gx[1]-gx[0]))          
    x1 = 10**(np.log10(x2) - 0.3*(gx[1]-gx[0]))   
    y2 = 10**(gy[0] + 0.65*(gy[1]-gy[0]))         
    slope = 0.5
    y1 = y2 * (x1/x2)**slope
    ax.plot([x1, x2], [y1, y2], 'k-', lw=1.2, alpha=0.9, zorder=4)
    ax.text(1.5*np.sqrt(x1*x2), np.sqrt(y1*y2), r'$\sim 1/2$',
            ha='left', va='bottom', fontsize=6, color='k')

    ax.grid(True, alpha=0.3)
    # plt.tight_layout()
    plt.savefig("./figures/unified_residual_collapse_scatter.pdf", dpi=300, bbox_inches='tight')
    plt.show()
    
    return combined_df