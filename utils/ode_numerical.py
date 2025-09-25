import numpy as np
from utils.orderparams import *

from tqdm import tqdm
import time
rng = np.random.default_rng()  # PCG64DXSM 기본


def timer(func):
    """Decorator to measure execution time of functions."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"[TIMER] {func.__name__} took {elapsed:.6f} seconds")
        return result
    return wrapper

def timer(func):
    "Dummy timer wrapper"
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


# @timer
# def generating_local_fields(Q, R, T, num_samples=10000):
#     K, M = R.shape
#     KM = K + M
    
#     # More efficient covariance matrix construction
#     covs = np.block([[Q, R], [R.T, T]])
    
#     # Perform Cholesky decomposition and generate samples
#     # This can be faster than np.random.multivariate_normal for large num_samples
#     try:
#         L = np.linalg.cholesky(covs)
#     except np.linalg.LinAlgError:
#         # Fallback to multivariate_normal if Cholesky fails (e.g., not positive definite)
#         # It can sometimes handle semi-definite matrices.
#         means = np.zeros(KM)
#         samples = np.random.multivariate_normal(means, covs, num_samples).T
#     else:
#         # Generate samples from standard normal and apply the Cholesky factor
#         random_samples = np.random.randn(KM, num_samples)
#         samples = L @ random_samples

#     lambda_tilde_means = samples[0:K, :].T
#     nu_values = samples[K:KM, :].T
#     return lambda_tilde_means, nu_values

@timer
def generating_local_fields(Q, R, T, num_samples=10000):
    K, M = R.shape
    KM = K + M
    
    # More efficient covariance matrix construction
    covs = np.block([[Q, R], [R.T, T]])
    
    try:
        # Fast path: Cholesky decomposition
        L = np.linalg.cholesky(covs)
        random_samples = np.random.randn(KM, num_samples)
        samples = L @ random_samples
    except np.linalg.LinAlgError:
        # adjusted for non-positive definite matrices
        # Fallback to multivariate_normal if Cholesky fails
        means = np.zeros(KM)
        samples = np.random.multivariate_normal(means, covs, num_samples).T
        
        # raise ValueError("Covariance matrix is not positive definite. Consider adjusting Q, R, T.")
    lambda_values = samples[0:K, :].T
    nu_values = samples[K:KM, :].T
    return lambda_values, nu_values

# from numba import njit, prange

# currently fixed with K=M=2
# @timer
# def generating_local_fields(Q, R, T, num_samples=10000):
#     # 공분산 행렬 구성
#     cov = np.block([[Q, R], [R.T, T]])
#     L = np.linalg.cholesky(cov)

#     # 한 번에 난수 생성 & BLAS 병렬화
#     Z = rng.standard_normal((4, num_samples))
#     S = L @ Z  # BLAS가 내부적으로 멀티스레드 처리

#     lam = S[:2, :].T
#     nu  = S[2:, :].T
#     return lam, nu


@timer
def I2(I2_expr, i1, i2):
    # i1, i2: 미리 계산된 값 (예: g(lambda_values))
    P = i1.shape[0]
    expectation = I2_expr(i1, i2) / P
    return expectation
@timer
def I3(I3_expr, i1, i2, i3):
    # i1, i2, i3: 미리 계산된 값
    P = i1.shape[0]
    expectation = I3_expr(i1, i2, i3) / P
    return expectation
@timer
def I4(I4_expr, i1, i2, i3, i4):
    # i1, i2, i3, i4: 미리 계산된 값
    P = i1.shape[0]
    expectation = I4_expr(i1, i2, i3, i4) / P
    return expectation

@timer
def _update_I(Q, R, T, activations, I_exprs, num_samples=10000):
    lambda_values, nu_values = generating_local_fields(Q, R, T, num_samples)
    g, dg, g_, dg_ = activations

    # 활성화 함수 적용을 미리 한 번만 계산
    g_lam = g(lambda_values)
    g_nu = g_(nu_values)
    dg_lam = dg(lambda_values)
    dg_nu = dg_(nu_values)

    I2_KK_expr, I2_KM_expr, I2_MM_expr = I_exprs[0:3]
    I3_KKK_expr, I3_KKM_expr, I3_KMM_expr = I_exprs[3:6]
    I4_KKKK_expr, I4_KKKM_expr, I4_KKMM_expr = I_exprs[6:9]

    # 미리 계산된 값을 사용하여 I 함수 호출
    I2_KK = I2(I2_KK_expr, g_lam, g_lam)
    I2_KM = I2(I2_KM_expr, g_lam, g_nu)
    I2_MM = I2(I2_MM_expr, g_nu, g_nu)

    I3_KKK = I3(I3_KKK_expr, dg_lam, lambda_values, g_lam)
    I3_KKM = I3(I3_KKM_expr, dg_lam, lambda_values, g_nu)
    I3_KMM = I3(I3_KMM_expr, dg_lam, nu_values, g_nu)

    I4_KKKK = I4(I4_KKKK_expr, dg_lam, dg_lam, g_lam, g_lam)
    I4_KKKM = I4(I4_KKKM_expr, dg_lam, dg_lam, g_lam, g_nu)
    I4_KKMM = I4(I4_KKMM_expr, dg_lam, dg_lam, g_nu, g_nu)

    return I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM

@timer
def r_propagate(r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM, c, b, delta, eta):
    K, K, D = r.shape # NEED TO CHANGE K, M, D
    d = (c-b**2)*delta + (b**2)*rho
    v_j = v.flatten()
    v_j_ = v_.flatten()

    numer1 = np.einsum("j, jj, kkj -> kj", v_j, Q, I3_KKK) - np.einsum("j, kj, kjj -> kj", v_j, Q, I3_KKK)
    numer1[np.arange(K), np.arange(K)] = 0
    denom1 = np.einsum("jj, kk -> kj", Q, Q) - np.einsum("kj, kj -> kj", Q, Q)
    denom1[np.arange(K), np.arange(K)] = 1
    sum1 = np.einsum("kj, kj -> k", numer1, 1/denom1)
    term1 = np.einsum("d, kmd, k -> kmd", d, r, sum1)

    numer2 = np.einsum("j, jmd, kk, kjj -> kjmd", v_j, r, Q, I3_KKK) - np.einsum("j, jmd, kj, kkj -> kjmd", v_j, r, Q, I3_KKK)
    numer2[np.arange(K), np.arange(K), :, :] = 0
    denom2 = np.einsum("jj, kk -> kj", Q, Q) - np.einsum("kj, kj -> kj", Q, Q)
    denom2[np.arange(K), np.arange(K)] = 1
    sum2 = np.einsum("kjmd, kj -> kmd", numer2, 1/denom2)
    term2 = np.einsum("d, kmd -> kmd", d, sum2)

    term3 = np.einsum("k, d, kmd, kkk, kk -> kmd",  v_j, d, r, I3_KKK, 1/Q)

    numer4 = np.einsum("n, nn, kkn -> kn", v_j_, T, I3_KKM) - np.einsum("n, kn, knn -> kn", v_j_, R, I3_KMM)
    denom4 = np.einsum("kk, nn -> kn", Q, T) - np.einsum("kn, kn -> kn", R, R)
    sum4 = np.einsum("kn, kn -> k", numer4, 1/denom4)
    term4 = np.einsum("d, kmd, k -> kmd", -d, r, sum4)


    numer5 = np.einsum("n, nm, kk, knn -> knm", v_j_, T_, Q, I3_KMM) - np.einsum("n, nm, kn, kkn -> knm", v_j_, T_, R, I3_KKM)
    denom5 = np.einsum("kk, nn -> kn", Q, T) - np.einsum("kn, kn -> kn", R, R)
    sum5 = np.einsum("knm, kn -> km", numer5, 1/denom5)
    term5 = np.einsum("d, km -> kmd", -b*rho, sum5)

    dr = (- eta/delta * np.einsum("k, kmd -> kmd", v_j, term1+term2+term3+term4+term5))*dt
    r = r + dr

    return r
@timer
def sigma_propagate(sigma, r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM,
                    I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta):
    K, K, D = sigma.shape

    d = (c-b**2)*delta + (b**2)*rho
    v_j = v.flatten()
    v_j_ = v_.flatten()

    numer1 = np.einsum("j, jj, kkj -> kj", v_j, Q, I3_KKK) - np.einsum("j, kj, kjj -> kj", v_j, Q, I3_KKK)
    numer1[np.arange(K), np.arange(K)] = 0
    denom1 = np.einsum("jj, kk -> kj", Q, Q) - np.einsum("kj, kj -> kj", Q, Q)
    denom1[np.arange(K), np.arange(K)] = 1
    sum1 = np.einsum("kj, kj -> k", numer1, 1/denom1)
    term1 = np.einsum("d, k, kld, k -> kld", d, v_j, sigma, sum1)

    numer2 = np.einsum("j, d, jld, kk, kjj -> kjld", v_j, d, sigma, Q, I3_KKK) - np.einsum("j, d, jld, kj, kkj -> kjld", v_j, d, sigma, Q, I3_KKK)
    numer2[np.arange(K), np.arange(K), :, :] = 0
    denom2 = np.einsum("jj, kk -> kj", Q, Q) - np.einsum("kj, kj -> kj", Q, Q)
    denom2[np.arange(K), np.arange(K)] = 1
    sum2 = np.einsum("kjld, kj -> kld", numer2, 1/denom2)
    term2 = np.einsum("k, kld -> kld", v_j, sum2)

    term3 = np.einsum("k, k, d, kld, kkk, kk -> kld",  v_j, v_j, d, sigma, I3_KKK, 1/Q)

    numer4 = np.einsum("n, nn, kkn -> kn", v_j_, T, I3_KKM) - np.einsum("n, kn, knn -> kn", v_j_, R, I3_KMM)
    denom4 = np.einsum("kk, nn -> kn", Q, T) - np.einsum("kn, kn -> kn", R, R)
    sum4 = np.einsum("kn, kn -> k", numer4, 1/denom4)
    term4 = np.einsum("d, k, kld, k -> kld", -d, v_j, sigma, sum4)


    numer5 = np.einsum("n, lnd, kk, knn -> klnd", v_j_, r, Q, I3_KMM) - np.einsum("n, lnd, kn, kkn -> klnd", v_j_, r, R, I3_KKM)
    denom5 = np.einsum("kk, nn -> kn", Q, T) - np.einsum("kn, kn -> kn", R, R)
    sum5 = np.einsum("klnd, kn -> kld", numer5, 1/denom5)
    term5 = np.einsum("d, k, kld -> kld", -b*rho, v_j, sum5)

    term_kld = term1 + term2 + term3 + term4 + term5

    numer1 = np.einsum("j, jj, llj -> lj", v_j, Q, I3_KKK) - np.einsum("j, lj, ljj -> lj", v_j, Q, I3_KKK)
    numer1[np.arange(K), np.arange(K)] = 0
    denom1 = np.einsum("jj, ll -> lj", Q, Q) - np.einsum("lj, lj -> lj", Q, Q)
    denom1[np.arange(K), np.arange(K)] = 1
    sum1 = np.einsum("lj, lj -> l", numer1, 1/denom1)
    term1 = np.einsum("d, l, lkd, l -> lkd", d, v_j, sigma, sum1)

    numer2 = np.einsum("j, d, jkd, ll, ljj -> ljkd", v_j, d, sigma, Q, I3_KKK) - np.einsum("j, d, jkd, lj, llj -> ljkd", v_j, d, sigma, Q, I3_KKK)
    numer2[np.arange(K), np.arange(K), :, :] = 0
    denom2 = np.einsum("jj, ll -> lj", Q, Q) - np.einsum("lj, lj -> lj", Q, Q)
    denom2[np.arange(K), np.arange(K)] = 1
    sum2 = np.einsum("ljkd, lj -> lkd", numer2, 1/denom2)
    term2 = np.einsum("l, lkd -> lkd", v_j, sum2)

    term3 = np.einsum("l, l, d, lkd, lll, ll -> lkd",  v_j, v_j, d, sigma, I3_KKK, 1/Q)

    numer4 = np.einsum("n, nn, lln -> ln", v_j_, T, I3_KKM) - np.einsum("n, ln, lnn -> ln", v_j_, R, I3_KMM)
    denom4 = np.einsum("ll, nn -> ln", Q, T) - np.einsum("ln, ln -> ln", R, R)
    sum4 = np.einsum("ln, ln -> l", numer4, 1/denom4)
    term4 = np.einsum("d, l, lkd, l -> lkd", -d, v_j, sigma, sum4)


    numer5 = np.einsum("n, knd, ll, lnn -> lknd", v_j_, r, Q, I3_KMM) - np.einsum("n, knd, ln, lln -> lknd", v_j_, r, R, I3_KKM)
    denom5 = np.einsum("ll, nn -> ln", Q, T) - np.einsum("ln, ln -> ln", R, R)
    sum5 = np.einsum("lknd, ln -> lkd", numer5, 1/denom5)
    term5 = np.einsum("d, l, lkd -> lkd", -b*rho, v_j, sum5)



    term_lkd = term1 + term2 + term3 + term4 + term5

    sum_I4 = np.einsum("j, i, klji -> kl", v_j, v_j, I4_KKKK) \
             - 2*np.einsum("j, m, kljm -> kl", v_j, v_j_, I4_KKKM) \
             + np.einsum("n, m, klnm -> kl", v_j_, v_j_, I4_KKMM)

    term_rho = (c-b**2)*rho+((b**2)/delta)*(rho**2)
    term_I4 = (eta**2)*np.einsum("k, l, d, kl -> kld", v_j, v_j, term_rho, sum_I4)

    dsigma = (- eta/delta * (term_kld+term_lkd) + term_I4)*dt
    sigma = sigma + dsigma

    return sigma

@timer
def W_propagate(dt, W, v, v_, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta):

    v_j = v.flatten()
    v_j_ = v_.flatten()

    sum1 = np.einsum("j, klj -> kl", v_j, I3_KKK) - np.einsum("n, kln -> kl", v_j_, I3_KKM)
    term1 = np.einsum("k, kl-> kl", -eta*v_j, sum1)
    sum2 = np.einsum("j, lkj -> lk", v_j, I3_KKK) - np.einsum("n, lkn -> lk", v_j_, I3_KKM)
    term2 = np.einsum("l, lk-> kl", -eta*v_j, sum2)

    sum3 = np.einsum("j, a, klja -> kl", v_j, v_j, I4_KKKK) \
           - 2*np.einsum("j, m, kljm -> kl", v_j, v_j_, I4_KKKM) \
           + np.einsum("n, m, klnm -> kl", v_j_, v_j_, I4_KKMM)
    term3 = c*(eta**2)*np.einsum("k, l, kl -> kl", v_j, v_j, sum3)

    dW = (term1+term2+term3)*dt
    W = W + dW

    return W
@timer
def v_propagate(dt, v, v_, I2_KK, I2_KM, c, b, delta, eta):

    v_j = v.flatten()
    v_j_ = v_.flatten()

    sum = np.einsum("n, kn -> k", v_j_, I2_KM) - np.einsum("j, kj -> k", v_j, I2_KK)
    dv = (eta*sum)*dt

    v = v + dv

    return v
@timer
def gen_error(v,v_, I2_KK, I2_KM, I2_MM):
    v_j = v.flatten()
    v_j_ = v_.flatten()
    e = 0.5 * np.einsum("k,l, kl->", v_j, v_j, I2_KK) + 0.5 * np.einsum("n,m, nm->", v_j_, v_j_, I2_MM) - np.einsum("k,n, kn->", v_j, v_j_, I2_KM)
    return e
@timer
def _get_init_model(teacher_net, student_net):
    F = teacher_net.F()  # D * N
    w_ = teacher_net.w_() # M * D
    v_ = teacher_net.v_()
    # v_ = np.ones_like(v_)
    g_ = teacher_net.g_()
    dg_ = teacher_net.dg_()

    w = student_net.w() # K * N
    v = student_net.v()
    g = student_net.g()
    dg = student_net.dg()

    return F, w_, v_, g_, dg_, w, v, g, dg

@timer
def _get_init_order_params(teacher_net, student_net, f=None):
    F, w_, v_, g_, dg_, w, v, g, dg = _get_init_model(teacher_net, student_net)
    activations = g, dg, g_, dg_

    M, D = w_.shape
    K, N = w.shape
    delta = D/N

    Omega = 1/N * np.einsum("ri, si -> rs", F, F)
    rho, psi = np.linalg.eigh(Omega)
    psi = np.sqrt(D) * psi.T
    omega_ = 1/np.sqrt(D) * np.einsum("mr, tr -> mt", w_, psi)
    T_ = 1 / D * np.einsum("t, mt, nt -> mn", rho, omega_, omega_)

    a, b, c = calc_coeff(f) # currently, a, b, c calculated by normal samples
    W = calc_W(w)

    S = 1/np.sqrt(N) * np.einsum('ki, ri -> kr', w, F)
    Gamma = 1/np.sqrt(D) * np.einsum("kr, tr -> kt", S, psi)

    sigma = np.einsum("kd, ld -> kld", Gamma, Gamma)
    Sigma = np.mean(sigma, axis=2) # B48 as summation

    r = np.einsum("kd, md -> kmd", Gamma, omega_)

    R = b * np.mean(r, axis=2) # B32 as summation, R^km = b E[r^km(\rho)]_\rho
    Q = calc_Q(Sigma, W, a, b, c)
    T = calc_T(w_)


    return r, sigma, Q, R, T, T_, w, w_, W, v, v_, rho, a, b, c, delta, activations


@timer
def _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, I_exprs, steps):
    K, M = R.shape
    D = r.shape[-1]
    rt = np.zeros((steps, K, M, D))
    Rt = np.zeros((steps, K, M))
    sigmat = np.zeros((steps, K, K, D))
    Qt = np.zeros((steps, K, K))
    vt = np.zeros((steps, K))
    egt = np.zeros(steps)
    I2_KK, I2_KM, I2_MM, _, _, _, _, _, _ = _update_I(Q,R,T,activations, I_exprs)
    eg =  gen_error(v, v_, I2_KK, I2_KM, I2_MM)

    rt[0] = r
    sigmat[0] = sigma
    Rt[0] = R
    Qt[0] = Q
    vt[0] = v.flatten()
    egt[0] = eg
    return Qt, Rt, vt, egt

@timer
def _update_order_params(r, sigma, W, a, b, c):
    R = b * np.mean(r, axis=2)
    Sigma = np.mean(sigma, axis=2)
    Q = calc_Q(Sigma, W, a, b, c)
    return R, Q

@timer
def _update_time_evolution(Qt, Rt, vt, egt, Q, R, v, eg, t):
    Qt[t] = Q
    Rt[t] = R
    vt[t] = v
    egt[t] = eg
    return 0

import opt_einsum as oe
# I2_expr = oe.contract_expression('pi, pj -> ij', (10000,2), (10000,2))
# I3_expr = oe.contract_expression('pi, pj, pk -> ijk', (10000,2), (10000,2), (10000,2))
# I4_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (10000,2), (10000,2), (10000,2), (10000,2))


@timer
def ode_(teacher_net, student_net, f, eta, dt=0.01, steps=1000, num_samples=10000):

    # initialization
    r, sigma, Q, R, T, T_, w, w_, W, v, v_, rho, a, b, c, delta, activations = _get_init_order_params(teacher_net, student_net, f)
    print("Folding function coefficients:", a, b, c)
    print(r.shape)
    # time evolution array@timer define
    P = num_samples
    M, D = w_.shape
    K, N = w.shape
    I2_KK_expr = oe.contract_expression('pi, pj -> ij', (P, K), (P, K), optimize='auto', use_blas=True)
    I2_KM_expr = oe.contract_expression('pi, pj -> ij', (P, K), (P, M), optimize='auto', use_blas=True)
    I2_MM_expr = oe.contract_expression('pi, pj -> ij', (P, M), (P, M), optimize='auto', use_blas=True)

    I3_KKK_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, K), (P, K), (P, K), optimize='auto', use_blas=True)
    I3_KKM_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, K), (P, K), (P, M), optimize='auto', use_blas=True)
    I3_KMM_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, M), (P, M), (P, M), optimize='auto', use_blas=True)

    I4_KKKK_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, K), (P, K), optimize='auto', use_blas=True)
    I4_KKKM_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, K), (P, M), optimize='auto', use_blas=True)
    I4_KKMM_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, M), (P, M), optimize='auto', use_blas=True)

    I_exprs = [I2_KK_expr, I2_KM_expr, I2_MM_expr,
               I3_KKK_expr, I3_KKM_expr, I3_KMM_expr,
               I4_KKKK_expr, I4_KKKM_expr, I4_KKMM_expr]


    Qt, Rt, vt, egt = _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, I_exprs, steps)
    # show initial values

    # prepare exprs

    print("Initial loss values", egt[0])
    print("Initial student weight", vt[0])

    for i in tqdm(range(steps-1)):
        I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM = _update_I(Q, R, T, activations, I_exprs, num_samples)

        r_update = r_propagate(r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM, c, b, delta, eta)
        sigma_update = sigma_propagate(sigma, r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM,
                                       I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta)
        W_update = W_propagate(dt, W, v, v_, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta)
        v_update = v_propagate(dt, v, v_, I2_KK, I2_KM, c, b, delta, eta)

        R, Q = _update_order_params(r_update, sigma_update, W_update, a, b, c)
        eg = gen_error(v_update, v_, I2_KK, I2_KM, I2_MM)

        _update_time_evolution(Qt, Rt, vt, egt, Q, R, v_update, eg, i+1)

        r = r_update
        sigma = sigma_update
        W = W_update
        v = v_update

    return Qt, Rt, vt, egt

def _get_init_order_params_fix_init(teacher_net, student_net, a, b, c, Q, R, T):
    F, w_, v_, g_, dg_, w, v, g, dg = _get_init_model(teacher_net, student_net)
    activations = g, dg, g_, dg_

    M, D = w_.shape
    K, N = w.shape
    delta = D/N

    Omega = 1/N * np.einsum("ri, si -> rs", F, F)
    rho, psi = np.linalg.eigh(Omega)
    psi = np.sqrt(D) * psi.T
    omega_ = 1/np.sqrt(D) * np.einsum("mr, tr -> mt", w_, psi)
    T_ = 1 / D * np.einsum("t, mt, nt -> mn", rho, omega_, omega_)

    # a, b, c = calc_coeff(f)
    W = calc_W(w)

    S = 1/np.sqrt(N) * np.einsum('ki, ri -> kr', w, F)
    Gamma = 1/np.sqrt(D) * np.einsum("kr, tr -> kt", S, psi)

    sigma = np.einsum("kd, ld -> kld", Gamma, Gamma)
    Sigma = np.mean(sigma, axis=2) # B48 as summation

    r = np.einsum("kd, md -> kmd", Gamma, omega_)
    # R = b * np.mean(r, axis=2) # B32 as summation, R^km = b E[r^km(\rho)]_\rho
    # Q = calc_Q(Sigma, W, a, b, c)
    # T = calc_T(w_)


    return r, sigma, Q, R, T, T_, w, w_, W, v, v_, rho, a, b, c, delta, activations


def _d_order_params(dr, dsigma, dW, a, b, c):
    dR = b * np.mean(dr, axis=2)
    dSigma = np.mean(dsigma, axis=2)
    dQ = calc_Q(dSigma, dW, a, b, c)
    return dR, dQ

def ode_with_fix_init(teacher_net, student_net, a, b, c, Q, R, T, eta, dt=0.01, steps=1000, num_samples=10000):
    r, sigma, Q, R, T, T_, w, w_, W, v, v_, rho, a, b, c, delta, activations = _get_init_order_params_fix_init(teacher_net, student_net, a, b, c, Q, R, T)
    
    P = num_samples
    M, D = w_.shape
    K, N = w.shape
    I2_KK_expr = oe.contract_expression('pi, pj -> ij', (P, K), (P, K), optimize='auto', use_blas=True)
    I2_KM_expr = oe.contract_expression('pi, pj -> ij', (P, K), (P, M), optimize='auto', use_blas=True)
    I2_MM_expr = oe.contract_expression('pi, pj -> ij', (P, M), (P, M), optimize='auto', use_blas=True)

    I3_KKK_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, K), (P, K), (P, K), optimize='auto', use_blas=True)
    I3_KKM_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, K), (P, K), (P, M), optimize='auto', use_blas=True)
    I3_KMM_expr = oe.contract_expression('pi, pj, pk -> ijk', (P, M), (P, M), (P, M), optimize='auto', use_blas=True)

    I4_KKKK_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, K), (P, K), optimize='auto', use_blas=True)
    I4_KKKM_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, K), (P, M), optimize='auto', use_blas=True)
    I4_KKMM_expr = oe.contract_expression('pi, pj, pk, pl -> ijkl', (P, K), (P, K), (P, M), (P, M), optimize='auto', use_blas=True)

    I_exprs = [I2_KK_expr, I2_KM_expr, I2_MM_expr,
               I3_KKK_expr, I3_KKM_expr, I3_KMM_expr,
               I4_KKKK_expr, I4_KKKM_expr, I4_KKMM_expr]
    # initialization
    print(r.shape, sigma.shape, Q.shape, R.shape, T.shape, T_.shape, W.shape, v.shape, v_.shape)
    # time evolution array define
    Qt, Rt, vt, egt =  _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, I_exprs, steps)
    # show initial values
    print("Initial loss values", egt[0])
    print("Initial teacher weight", vt[0])

    for i in tqdm(range(steps-1)):
        r_origin, sigma_origin, W_origin = r, sigma, W
        I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM = _update_I(Q, R, T, activations, I_exprs, num_samples)

        r_update = r_propagate(r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM, c, b, delta, eta)
        sigma_update = sigma_propagate(sigma, r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM,
                                       I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta)
        W_update = W_propagate(dt, W, v, v_, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM, c, b, delta, eta)
        v_update = v_propagate(dt, v, v_, I2_KK, I2_KM, c, b, delta, eta)

        # R, Q = _update_order_params(r_update, sigma_update, W_update, a=a, b=b, c=c)
        # print(R, Q)
        dR, dQ = _d_order_params(dr=r_update-r_origin, dsigma=sigma_update-sigma_origin, dW=W_update-W_origin, a=a, b=b, c=c)
        R, Q = Rt[i]+dR, Qt[i]+dQ
        eg = gen_error(v_update, v_, I2_KK, I2_KM, I2_MM)

        _update_time_evolution(Qt, Rt, vt, egt, Q, R, v_update, eg, i+1)

        r = r_update
        sigma = sigma_update
        W = W_update
        v = v_update

    return Qt, Rt, vt, egt
