import numpy as np

def cov_Phi(Q,R,T):
    K, M = R.shape
    Phi = np.zeros((K+M,K+M))
    Phi[0:K, 0:K] = Q
    Phi[0:K, K:K+M] = R
    Phi[K:K+M, 0:K] = R.T
    Phi[K:K+M, K:K+M] = T
    return Phi

def get_Phi2(Phi, i, j):
    Phi2 = np.zeros((2, 2))

    Phi2[0, 0] = Phi[i, i]
    Phi2[0, 1] = Phi[i, j]
    Phi2[1, 0] = Phi[j, i]
    Phi2[1, 1] = Phi[j, j]

    return Phi2
def get_Phi3(Phi, i, j, k):
    Phi3 = np.zeros((3, 3))

    Phi3[0, 0] = Phi[i, i]
    Phi3[0, 1] = Phi[i, j]
    Phi3[0, 2] = Phi[i, k]
    Phi3[1, 0] = Phi[j, i]
    Phi3[1, 1] = Phi[j, j]
    Phi3[1, 2] = Phi[j, k]
    Phi3[2, 0] = Phi[k, i]
    Phi3[2, 1] = Phi[k, j]
    Phi3[2, 2] = Phi[k, k]


    return Phi3

def get_Phi4(Phi, i, j, k, l):
    Phi4 = np.zeros((4, 4))

    Phi4[0, 0] = Phi[i, i]
    Phi4[0, 1] = Phi[i, j]
    Phi4[0, 2] = Phi[i, k]
    Phi4[0, 3] = Phi[i, l]
    Phi4[1, 0] = Phi[j, i]
    Phi4[1, 1] = Phi[j, j]
    Phi4[1, 2] = Phi[j, k]
    Phi4[1, 3] = Phi[j, l]
    Phi4[2, 0] = Phi[k, i]
    Phi4[2, 1] = Phi[k, j]
    Phi4[2, 2] = Phi[k, k]
    Phi4[2, 3] = Phi[k, l]
    Phi4[3, 0] = Phi[l, i]
    Phi4[3, 1] = Phi[l, j]
    Phi4[3, 2] = Phi[l, k]
    Phi4[3, 3] = Phi[l, l]

    return Phi4

# Functions for calculate I3,I4, version Explicit form when g=g_=erf(x/sqrt(2))

def I2_erf(Phi):
    return 2. / np.pi * np.arcsin(Phi[0, 1] / (np.sqrt(1 + Phi[0, 0]) * np.sqrt(1 + Phi[1, 1])))

def I3_erf(Phi):
    lambda3 = (1 + Phi[0, 0]) * (1 + Phi[2, 2]) - Phi[0, 2]**2

    return (2. / np.pi / np.sqrt(lambda3) *
            (Phi[1, 2] * (1 + Phi[0, 0]) - Phi[0, 1] * Phi[0, 2]) / (1 + Phi[0, 0]))

def I4_erf(Phi):
    lambda4 = (1 + Phi[0, 0]) * (1 + Phi[1, 1]) - Phi[0, 1]**2

    lambda0 = (lambda4 * Phi[2, 3]
               - Phi[1, 2] * Phi[1, 3] * (1 + Phi[0, 0])
               - Phi[0, 2] * Phi[0, 3] * (1 + Phi[1, 1])
               + Phi[0, 1] * Phi[0, 2] * Phi[1, 3]
               + Phi[0, 1] * Phi[0, 3] * Phi[1, 2])
    lambda1 = (lambda4 * (1 + Phi[2, 2])
               - Phi[1, 2]**2 * (1 + Phi[0, 0])
               - Phi[0, 2]**2 * (1 + Phi[1, 1])
               + 2 * Phi[0, 1] * Phi[0, 2] * Phi[1, 2])
    lambda2 = (lambda4 * (1 + Phi[3, 3])
               - Phi[1, 3]**2 * (1 + Phi[0, 0])
               - Phi[0, 3]**2 * (1 + Phi[1, 1])
               + 2 * Phi[0, 1] * Phi[0, 3] * Phi[1, 3])

    return (4 / np.pi**2 / np.sqrt(lambda4) *
            np.arcsin(lambda0 / np.sqrt(lambda1 * lambda2)))