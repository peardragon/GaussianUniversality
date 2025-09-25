import numpy as np
import scipy as sci
from opt_einsum import contract
import time

# def timer(func):
#     """Decorator to measure execution time of functions."""
#     def wrapper(*args, **kwargs):
#         start = time.time()
#         result = func(*args, **kwargs)
#         elapsed = time.time() - start
#         print(f"[TIMER] {func.__name__} took {elapsed:.6f} seconds")
#         return result
#     return wrapper

def timer(func):
    "Dummy timer wrapper"
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@timer
def calc_u(u_expr, C, F):
    """
    :param C: D dimension in latent space ~ with P dataset, P * D dimension
        paper Cr mean C_(#,r) when C is P * D dimension, # is chosen index
    :param F: D*N dimension Random Matrix
        paper Fir mean F_(r,i) when F is D * N dimension
    :return: N dimension, u[i], i=1,...,N
        paper u_i mean u_(#,i) when U is P * N dimension, # is chosen index
    """
    assert F.shape[0] == C.shape[-1], "Dimension Mismatch Error"
    D = C.shape[-1]
    # np.matmul(C, F)/np.sqrt(D)
    return u_expr(C, F) / np.sqrt(D)

def calc_centered(u, f):
    """
    :param u: N dimension pre-activated realworld data
        paper u_i mean u_(#,i) when U is P * N dimension, # is chosen index
    :param f: non-linear function that make realworld data, x = f(u)
    :return: N dimension, centered_u[i], i=1,...,N
        paper centered_u_i mean centered_u_(#,i) when centered_u is P * N dimension, # is chosen index
    """
    fu = f(u)
    E_fu = fu.mean()
    return fu - E_fu

@timer
def calc_cent_lambda(lambda_expr, w, u, f):
    """
    :param w: K*N dimension Student weight (first layer)
        paper w_i^k mean (W)_(k,i) when W is K * N dimension.
    :param u: N dimension pre-activated realworld data
        paper u_i mean u_(#,i) when U is P * N dimension, # is chosen index
    :param f: non-linear function that make realworld data, x = f(u)
    :param num_samples: sample num for calculate expectation value
    :return: K dimension, cent_lambda[i], i=1,...,K
    """
    centered = calc_centered(u, f)
    return lambda_expr(w, centered) / np.sqrt(w.shape[1])

@timer
def calc_nu(nu_expr, C, w_):
    """
    :param C: D dimension in latent space ~ with P dataset, P * D dimension
        paper Cr mean C_(#,r) when C is P * D dimension, # is chosen index
    :param w_: M*D dimension Teacher weight (first layer)
        paper w_r^m mean (W)_(m,r) when W is M * D dimension
    :return: M dimension, nu[i], i=1,...,M
        paper nu_i mean nu_(#,i) when nu is P * M dimension, # is chosen index
    """
    assert w_.T.shape[0] == C.shape[-1], "Dimension Mismatch Error"
    D = C.shape[-1]
    # np.matmul(C, w_.T)/np.sqrt(D)
    return nu_expr(C, w_) / np.sqrt(D)

@timer
def calc_cov(u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr, C, F, w, w_, f):
    """
    Calculate E[cent_lambda, cent_lambda], E[cent_lambda, nu], E[nu, nu] directly
    cent_lambda^k is #,k-th component; lambda_(#,k) from P * K dimension matrix
    nu^m is #,m-th component; nu_(#,m) from P * M dimension matrix
    under assumption full matching case
    """
    P = C.shape[0]
    u = calc_u(u_expr, C, F)
    centered_lambda_values = calc_cent_lambda(lambda_expr, w, u, f) # (P,K)
    nu_values = calc_nu(nu_expr, C, w_) # (P,M)
    # Q = np.matmul(centered_lambda_values.T, centered_lambda_values)/P
    Q = Q_expr(centered_lambda_values, centered_lambda_values) / P
    # R = np.matmul(centered_lambda_values.T, nu_values)/P
    R = R_expr(centered_lambda_values, nu_values) / P
    # T = np.matmul(nu_values.T, nu_values)/P
    T = T_expr(nu_values, nu_values) / P # unchanged under evolution
    return Q, R, T

@timer
def calc_mat(w, F):
    """
    :param w: K*N dimension Student weight (first layer)
        paper w_i^k mean (W)_(k,i) when W is K * N dimension
    :param F: D*N dimension Random Matrix
        paper Fir mean F_(r,i) when F is D * N dimension
    :return:
        S_r^k means S_(k,r) in K * D dimension matrix S
        W^(kl) mean W_(k,l) in K * K dimension matrix W
        Sigma^(kl) mean Sigma_(k,l) in K * K dimension matrix Sigma
    """
    N = F.T.shape[0]
    D = F.shape[0]

    S = contract('ki, ri -> kr', w, F) / np.sqrt(N)
    W = contract('ki, li -> kl', w, w) / N
    Sigma = contract('kr, lr -> kl', S, S) / D

    return S, W, Sigma

@timer
def calc_asym_cov(C, F, w, w_, f):
    """
    Calculate E[cent_lambda, cent_lambda], E[cent_lambda, nu], E[nu, nu] asymptotically
    """
    a, b, c = calc_coeff(f)
    S, W, Sigma = calc_mat(w, F)
    D = F.shape[0]
    Q = (c-a**2-b**2)*W + (b**2)*Sigma
    R = b*1/D*contract('kr, mr -> km', S, w_)
    T = 1/D*contract('mr, nr -> mn', w_, w_)
    return Q, R, T

# def calc_coeff(f, num_samples=10000):
#     rand_u = np.random.normal(0,1, num_samples)
#     a = np.mean(f(rand_u))
#     b = np.mean(rand_u*f(rand_u))
#     c = np.mean((f(rand_u))**2)
#     return a,b,c
from scipy.integrate import quad

def calc_coeff(func):
    def gaussian_pdf(u):
        return (1 / np.sqrt(2 * np.pi)) * np.exp(-u**2 / 2)

    # 각 계수를 정의하는 피적분 함수
    def integrand_a(u):
        return func(u) * gaussian_pdf(u)

    def integrand_b(u):
        return u * func(u) * gaussian_pdf(u)

    def integrand_c(u):
        return (func(u)**2) * gaussian_pdf(u)

    # quad 함수를 사용하여 -inf 부터 +inf 까지 적분
    # quad는 (결과, 추정 오차) 튜플을 반환
    a_integral, _ = quad(integrand_a, -np.inf, np.inf)
    b_integral, _ = quad(integrand_b, -np.inf, np.inf)
    c_integral, _ = quad(integrand_c, -np.inf, np.inf)

    return a_integral, b_integral, c_integral



def calc_Q(Sigma, W, a, b, c):
    return (c-a**2-b**2)*W + (b**2)*Sigma

def calc_T(w_):
    D = w_.shape[-1]
    # np.matmul(w_, w_.T)/D

    return contract('mr, nr -> mn', w_, w_) / D

def calc_S(w, F):
    N = F.T.shape[0]
    return contract('ki, ri -> kr', w, F) / np.sqrt(N)

def calc_W(w):
    N = w.shape[-1]
    # np.matmul(w, w.T)/N
    return contract('ki, li -> kl', w, w) / N

