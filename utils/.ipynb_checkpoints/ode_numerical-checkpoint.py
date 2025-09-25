import numpy as np
from utils.orderparams import *
from tqdm import tqdm

def generating_local_fields(Q, R, T, num_samples=10000):
    K, M = R.shape
    means = np.zeros(K+M).flatten()
    covs = np.zeros((K+M, K+M))
    covs[0:K, 0:K] = Q
    covs[0:K, K:K+M] = R
    covs[K:K+M, 0:K] = R.T
    covs[K:K+M, K:K+M] = T

    samples = np.random.multivariate_normal(means, covs, num_samples).T
    lambda_tilde_means = samples[0:K, :].T
    nu_values = samples[K:K + M, :].T
    return lambda_tilde_means, nu_values

def I2(lambda_values, nu_values, g, g_, max_i1, max_i2):
    # labmda_values, P * K dimension, lambda_k mean lambda_(#,k)
    # nu_values, P * M dimension, nu_i mean nu_(#,i)
    # return max_i1 * max_i2 dimension matrix. element defined by I2(i,j)
    P = lambda_values.shape[0]
    if max_i1 == "K":
        i1 = g(lambda_values)
    else:
        i1 = g_(nu_values)

    if max_i2 == "K":
        i2 = g(lambda_values)
    else:
        i2 = g_(nu_values)

    expectation = np.einsum('pi, pj -> ij', i1, i2)/P
    return expectation

def I3(lambda_values, nu_values, g, g_, dg, dg_, max_i1, max_i2, max_i3):
    # labmda_values, P * K dimension, lambda_k mean lambda_(#,k)
    # nu_values, P * M dimension, nu_i mean nu_(#,i)
    # return max_i1 * max_i2 dimension matrix. element defined by I2(i,j)
    P = lambda_values.shape[0]
    if max_i1 == "K":
        i1 = dg(lambda_values)
    else:
        i1 = dg_(nu_values)

    if max_i2 == "K":
        i2 = lambda_values
    else:
        i2 = nu_values

    if max_i3 == "K":
        i3 = g(lambda_values)
    else:
        i3 = g_(nu_values)

    expectation = np.einsum('pi, pj, pk -> ijk', i1, i2, i3)/P
    return expectation

def I4(lambda_values, nu_values, g, g_, dg, dg_, max_i1, max_i2, max_i3, max_i4):
    # labmda_values, P * K dimension, lambda_k mean lambda_(#,k)
    # nu_values, P * M dimension, nu_i mean nu_(#,i)
    # return max_i1 * max_i2 dimension matrix. element defined by I2(i,j)
    P = lambda_values.shape[0]
    if max_i1 == "K":
        i1 = dg(lambda_values)
    else:
        i1 = dg_(nu_values)

    if max_i2 == "K":
        i2 = dg(lambda_values)
    else:
        i2 = dg_(nu_values)

    if max_i3 == "K":
        i3 = g(lambda_values)
    else:
        i3 = g_(nu_values)

    if max_i4 == "K":
        i4 = g(lambda_values)
    else:
        i4 = g_(nu_values)

    expectation = np.einsum('pi, pj, pk, pl -> ijkl', i1, i2, i3, i4)/P
    return expectation

def _update_I2(Q, R, T, activations):
    lambda_values, nu_values = generating_local_fields(Q, R, T)
    g, dg, g_, dg_ = activations

    I2_KK = I2(lambda_values, nu_values, g, g_, "K", "K")
    I2_KM = I2(lambda_values, nu_values, g, g_, "K", "M")
    I2_MM = I2(lambda_values, nu_values, g, g_, "M", "M")

    return I2_KK, I2_KM, I2_MM

def _update_I(Q, R, T, activations):
    lambda_values, nu_values = generating_local_fields(Q, R, T)
    g, dg, g_, dg_ = activations

    I2_KK = I2(lambda_values, nu_values, g, g_, "K", "K")
    I2_KM = I2(lambda_values, nu_values, g, g_, "K", "M")
    I2_MM = I2(lambda_values, nu_values, g, g_, "M", "M")

    I3_KKK = I3(lambda_values, nu_values, g, g_, dg, dg_, "K", "K", "K")
    I3_KKM = I3(lambda_values, nu_values, g, g_, dg, dg_, "K", "K", "M")
    I3_KMM = I3(lambda_values, nu_values, g, g_, dg, dg_, "K", "M", "M")

    I4_KKKK = I4(lambda_values, nu_values, g, g_, dg, dg_, "K", "K", "K", "K")
    I4_KKKM = I4(lambda_values, nu_values, g, g_, dg, dg_, "K", "K", "K", "M")
    I4_KKMM = I4(lambda_values, nu_values, g, g_, dg, dg_, "K", "K", "M", "M")

    return I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM


def r_propagate(r, dt, rho, v, v_, T, T_, Q, R, I3_KKK, I3_KKM, I3_KMM, c, b, delta, eta):
    K, K, D = r.shape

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

def v_propagate(dt, v, v_, I2_KK, I2_KM, c, b, delta, eta):

    v_j = v.flatten()
    v_j_ = v_.flatten()

    sum = np.einsum("n, kn -> k", v_j_, I2_KM) - np.einsum("j, kj -> k", v_j, I2_KK)
    dv = (eta*sum)*dt

    v = v + dv

    return v

def gen_error(v,v_, I2_KK, I2_KM, I2_MM):
    v_j = v.flatten()
    v_j_ = v_.flatten()
    e = 0.5 * np.einsum("k,l, kl->", v_j, v_j, I2_KK) + 0.5 * np.einsum("n,m, nm->", v_j_, v_j_, I2_MM) - np.einsum("k,n, kn->", v_j, v_j_, I2_KM)
    return e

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

from scipy import linalg as la

def _get_init_order_params(teacher_net, student_net, f):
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

    a, b, c = calc_coeff(f)
    W = calc_W(w)

    S = 1/np.sqrt(N) * np.einsum('ki, ri -> kr', w, F)
    Gamma = 1/np.sqrt(D) * np.einsum("kr, tr -> kt", S, psi)

    sigma = np.einsum("kd, ld -> kld", Gamma, Gamma)
    Sigma = np.mean(sigma, axis=2) # B48 as summation

    r = np.einsum("kd, md -> kmd", Gamma, omega_)

    R = b * np.mean(r, axis=2) # B32 as summation, R^km = b E[r^km(\rho)]_\rho
    Q = calc_Q(Sigma, W, a, b, c)
    T = calc_T(w_)


    return r, sigma, Q, R, T, T_, W, v, v_, rho, a, b, c, delta, activations



def _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, steps):
    K, M = R.shape
    D = r.shape[-1]
    rt = np.zeros((steps, K, M, D))
    Rt = np.zeros((steps, K, M))
    sigmat = np.zeros((steps, K, K, D))
    Qt = np.zeros((steps, K, K))
    vt = np.zeros((steps, K))
    egt = np.zeros(steps)
    I2_KK, I2_KM, I2_MM = _update_I2(Q,R,T,activations)
    eg =  gen_error(v, v_, I2_KK, I2_KM, I2_MM)

    rt[0] = r
    sigmat[0] = sigma
    Rt[0] = R
    Qt[0] = Q
    vt[0] = v.flatten()
    egt[0] = eg
    return Qt, Rt, vt, egt

def _update_order_params(r, sigma, W, a, b, c):
    R = b * np.mean(r, axis=2)
    Sigma = np.mean(sigma, axis=2)
    Q = calc_Q(Sigma, W, a, b, c)
    return R, Q

def _update_order_params_all(r, sigma, W, a, b, c):
    R = b * np.mean(r, axis=2)
    Sigma = np.mean(sigma, axis=2)
    Q = calc_Q(Sigma, W, a, b, c)
    return R, Q


def _update_time_evolution(Qt, Rt, vt, egt, Q, R, v, eg, t):
    Qt[t] = Q
    Rt[t] = R
    vt[t] = v
    egt[t] = eg
    return 0

def _get_init_from_file(path="./c_init_setting.npy"):
    init_dict = dict(np.load(path, allow_pickle=True).item())
    Q = init_dict["Q"]
    R = init_dict["R"]
    T = init_dict["T"]
    T_ = init_dict["T_"]
    W = init_dict["W"]
    v = init_dict["v"]
    v_ = init_dict["A"]
    rho = init_dict["rho"]
    r = init_dict["r"]
    sigma = init_dict["sigma"]
    b = init_dict["b"]
    c = init_dict["c"]
    a = 0
    return r, sigma, Q, R, T, T_, W, v, v_, rho, a, b, c


def ode_params(r, sigma, Q, R, T, T_, W, v, v_, rho, a, b, c, delta, activations, eta, dt=0.01, steps=1000):
    # initialization
    # time evolution array define
    Qt, Rt, vt, egt = _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, steps)
    # show initial values

    for i in tqdm(range(steps-1)):
        I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM = _update_I(Q, R, T, activations)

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

def ode_(teacher_net, student_net, f, eta, dt=0.01, steps=1000):

    # initialization
    r, sigma, Q, R, T, T_, W, v, v_, rho, a, b, c, delta, activations = _get_init_order_params(teacher_net, student_net, f)
    # time evolution array define
    Qt, Rt, vt, egt = _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, steps)
    # show initial values
    print("Initial loss values", egt[0])

    for i in tqdm(range(steps-1)):
        I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM = _update_I(Q, R, T, activations)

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


def ode_ratio(teacher_net, student_net, f, eta, ratio, dt=0.01, steps=1000):

    # initialization
    r, sigma, Q, R, T, T_, W, v, v_, rho, a, b, c, delta, activations = _get_init_order_params(teacher_net, student_net, f)
    # time evolution array define
    Qt, Rt, vt, egt = _get_init_time_evolution(r, sigma, Q, R, T, v, v_, activations, steps)
    # show initial values
    print("Initial loss values", egt[0])

    for i in tqdm(range(steps-1)):
        I2_KK, I2_KM, I2_MM, I3_KKK, I3_KKM, I3_KMM, I4_KKKK, I4_KKKM, I4_KKMM = _update_I(Q, R, T, activations)
        I4_KKKK, I4_KKKM, I4_KKMM = ratio*I4_KKKK, ratio*I4_KKKM, ratio*I4_KKMM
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