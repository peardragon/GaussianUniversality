import numpy as np
import scipy as sci
from opt_einsum import contract

def calc_u(C, F):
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
    return contract('pr, ri -> pi', C, F) / np.sqrt(D)


def calc_nu(C, w_):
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
    return contract('pr, mr -> pm', C, w_) / np.sqrt(D)


def calc_lambda(w, u, f):
    """
    :param w: K*N dimension Student weight (first layer)
        paper w_i^k mean (W)_(k,i) when W is K * N dimension.
    :param u: N dimension pre-activated realworld data
        paper u_i mean u_(#,i) when U is P * N dimension, # is chosen index
    :param f: non-linear function that make realworld data, x = f(u)
    :return: K dimension, lambda[i], i=1,...,K
        paper lambda_k mean lambda_(#,k) when lambda is P * K dimension, # is chosen index
    """
    assert w.T.shape[0] == f(u).T.shape[0], "Dimension Mismatch Error"
    N = f(u).T.shape[0]
    # np.matmul(f(u), w.T)/np.sqrt(N)
    return contract('ki, pi -> pk', w, f(u)) / np.sqrt(N)


def calc_cent_lambda(w, u, f, num_samples=1000):
    """
    :param w: K*N dimension Student weight (first layer)
        paper w_i^k mean (W)_(k,i) when W is K * N dimension.
    :param u: N dimension pre-activated realworld data
        paper u_i mean u_(#,i) when U is P * N dimension, # is chosen index
    :param f: non-linear function that make realworld data, x = f(u)
    :param num_samples: sample num for calculate expectation value
    :return: K dimension, cent_lambda[i], i=1,...,K
    """
    assert w.T.shape[0] == f(u).T.shape[0], "Dimension Mismatch Error"
    N = f(u).T.shape[0]
    rand_u = np.random.normal(0,1, num_samples)
    E_fu = np.mean(f(rand_u)) # We assume this value be zero, E_fu = 0 
    return contract('ki, pi -> pk', w, (f(u)-E_fu)) / np.sqrt(N)


def calc_Uij(u, F):
    """
    :return: Uij, calculate expectation value directly,
        Uij_F calculate expectation value by using random matrix F
    """
    P = u.shape[0]
    # Uij = np.matmul(u.T, u)/P, same but below is more obvious match with paper eqn.
    Uij = contract('ri, rj -> ij', u, u) / P
    D = F.shape[0]
    # paper Fir mean F_(r,i) when F is D * N dimension
    Uij_F = contract('ri, rj -> ij', F, F) / D
    return Uij, Uij_F

def calc_mean(C, F, w, w_, f, num_samples=1000):
    """
    Calculate expectation of lambda_(#,k) directly
    lambda_k mean lambda_(#,k) when lambda is P * K dimension
    nu_i mean nu_(#,i) when nu is P * M dimension, # is chosen index
    """
    P = C.shape[0]
    u = calc_u(C, F)
    lambda_values = calc_lambda(w, u, f)
    nu_values = calc_nu(C, w_)
    mean_lambda = contract('pk-> k', lambda_values)/P
    mean_nu = contract('pi-> i', nu_values)/P
    return mean_lambda, mean_nu


def calc_cov(C, F, w, w_, f, num_samples=1000):
    """
    Calculate E[cent_lambda, cent_lambda], E[cent_lambda, nu], E[nu, nu] directly
    cent_lambda^k is #,k-th component; lambda_(#,k) from P * K dimension matrix
    nu^m is #,m-th component; nu_(#,m) from P * M dimension matrix
    """
    P = C.shape[0]
    u = calc_u(C, F)
    centered_lambda_values = calc_cent_lambda(w, u, f, num_samples) # (P,K)
    nu_values = calc_nu(C, w_) # (P,M)
    # Q = np.matmul(centered_lambda_values.T, centered_lambda_values)/P
    Q = contract('pk, pl -> kl', centered_lambda_values, centered_lambda_values) / P
    # R = np.matmul(centered_lambda_values.T, nu_values)/P
    R = contract('pk, pm -> km', centered_lambda_values, nu_values) / P
    # T = np.matmul(nu_values.T, nu_values)/P
    T = contract('pm, pn -> mn', nu_values, nu_values) / P # unchanged under evolution
    return Q, R, T

def calc_coeff(f, num_samples=1000):
    rand_u = np.random.normal(0,1, num_samples)
    a = np.mean(f(rand_u))
    b = np.mean(rand_u*f(rand_u))
    c = np.mean((f(rand_u))**2)
    return a,b,c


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


def calc_asym_mean(C, F, w, w_, f, num_samples=1000):
    """
    Calculate expectation of lambda_(#,k) asymptotically
    """
    a, b, c = calc_coeff(f, num_samples)
    N = w.T.shape[0]
    M = w_.shape[0]
    # paper w_i^k mean (W)_(k,i) when W is K * N dimension
    mean_lambda = a*1/np.sqrt(N)*contract('kn-> k', w)
    mean_nu = np.zeros(M)
    return mean_lambda, mean_nu


def calc_asym_cov(C, F, w, w_, f, num_samples=1000):
    """
    Calculate E[cent_lambda, cent_lambda], E[cent_lambda, nu], E[nu, nu] asymptotically
    """
    a, b, c = calc_coeff(f, num_samples)
    S, W, Sigma = calc_mat(w, F)
    D = F.shape[0]
    Q = (c-a**2-b**2)*W + (b**2)*Sigma
    R = b*1/D*contract('kr, mr -> km', S, w_)
    T = 1/D*contract('mr, nr -> mn', w_, w_)
    return Q, R, T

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

