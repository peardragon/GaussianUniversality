import torch
import torch.functional
import torch.nn as nn
import numpy as np
import scipy.special


# class Activation:
#     def __init__(self, activation_type):
#         self.activation_type = activation_type.lower()

#     def val(self, x):
#         if self.activation_type == 'relu':
#             return self._relu(x)
#         elif self.activation_type == 'sigmoidal':
#             return self._sigmoidal(x)
#         else:
#             raise ValueError("Unsupported activation type. Choose 'ReLU' or 'Sigmoidal'.")

#     def val_torch(self, x):
#         if self.activation_type == 'relu':
#             return torch.nn.ReLU()(x)
#         elif self.activation_type == 'sigmoidal':
#             # approximation erf : Tanh( sqrt(2/π)*(x+0.044715*x^3))

#             return torch.special.erf(x / (2 ** (1 / 2)))
#             # return torch.nn.Tanh()(((2/torch.pi)**(1/2))*(x+0.044715*x**3))
#         else:
#             raise ValueError("Unsupported activation type. Choose 'ReLU' or 'Sigmoidal'.")

#     def diff_val(self, x):
#         if self.activation_type == 'relu':
#             return self._relu_diff(x)
#         elif self.activation_type == 'sigmoidal':
#             return self._sigmoidal_diff(x)
#         else:
#             raise ValueError("Unsupported activation type. Choose 'ReLU' or 'Sigmoidal'.")

#     def _relu(self, x):
#         return np.maximum(0, x)

#     def _relu_diff(self, x):
#         return (x > 0).astype(float)

#     def _sigmoidal(self, x):
#         return scipy.special.erf(x / np.sqrt(2))

#     def _sigmoidal_diff(self, x):
#         return np.sqrt(2 / np.pi) * np.exp(-0.5 * (x ** 2))

class Activation:
    def __init__(self, activation_type):
        self.activation_type = activation_type.lower()

    def val(self, x):
        if self.activation_type == 'relu':
            return self._relu(x)
        elif self.activation_type == 'sigmoidal':
            return self._sigmoidal(x)
        elif self.activation_type == 'hardtanh':
            return self._hardtanh(x)
        else:
            raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")

    def val_torch(self, x):
        if self.activation_type == 'relu':
            return torch.nn.ReLU()(x)
        elif self.activation_type == 'sigmoidal':
            return torch.special.erf(x / (2 ** (1 / 2)))
        elif self.activation_type == 'hardtanh':
            return torch.nn.Hardtanh()(x)
        else:
            raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")

    def diff_val(self, x):
        if self.activation_type == 'relu':
            return self._relu_diff(x)
        elif self.activation_type == 'sigmoidal':
            return self._sigmoidal_diff(x)
        elif self.activation_type == 'hardtanh':
            return self._hardtanh_diff(x)
        else:
            raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_diff(self, x):
        return (x > 0).astype(float)

    def _sigmoidal(self, x):
        return scipy.special.erf(x / np.sqrt(2))

    def _sigmoidal_diff(self, x):
        return np.sqrt(2 / np.pi) * np.exp(-0.5 * (x ** 2))

    def _hardtanh(self, x):
        return np.clip(x, -1, 1)

    def _hardtanh_diff(self, x):
        return np.logical_and(x >= -1, x <= 1).astype(float)


class Multiply(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        x = torch.mul(x, self.alpha)
        return x


class StudentNet(nn.Module):
    def __init__(self, N, K, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE"):
        super(StudentNet, self).__init__()
        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01
        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type)

        self.N = N
        self.l1 = nn.Linear(N, K, bias=bias)
        self.scaler = Multiply(1 / (self.N ** (1 / 2)))
        self.l2 = nn.Linear(K, Nc, bias=bias)
        self.activation = self.activation_func.val_torch

        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight.data, mean=0.0, std=std)

    def forward(self, x):
        x = self.l1(x)
        x = self.scaler(x)
        x = self.activation(x)
        x = self.l2(x)
        return x

    def g(self):
        return self.activation_func.val

    def dg(self):
        return self.activation_func.diff_val

    def w(self):
        return self.l1.weight.data.T.detach().cpu().numpy().T

    def v(self):
        return self.l2.weight.data.T.detach().cpu().numpy().T


# class TeacherNet():
#     def __init__(self, D, N, K, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE", seed=42):
#         if init == "INIT_LARGE":
#             prefactor_w_ = 1
#             prefactor_v_ = 1
#         else:
#             prefactor_w_ = 0.01
#             prefactor_v_ = 0.01
#         np.random.seed(seed)
#         self.F = np.random.normal(0, 1, (N, D))
#         self.w_ = prefactor_w_ * np.random.normal(0, 1, (K, N))
#         self.v_ = prefactor_v_ * np.random.normal(0, 1, (Nc, K))
#

# class TeacherNet(nn.Module):
#     def __init__(self, D, N, M, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE"):
#         super(TeacherNet, self).__init__()
#         if init == "INIT_LARGE":
#             std = 1
#         else:
#             std = 0.01
#         self.activation_type = activation.lower()
#         self.activation_func = Activation(self.activation_type)
#
#         self.D = D
#         self.N = N
#         self.l1 = nn.Linear(D, N, bias=bias)
#         self.l2 = nn.Linear(N, M, bias=bias)
#         # self.l1, self.l2 play as one-layer
#         self.l3 = nn.Linear(M, Nc, bias=bias)
#         # self.activation = torch.nn.ReLU()
#         self.activation = self.activation_func.val_torch
#
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 torch.nn.init.normal_(m.weight.data, mean=0.0, std=std)
#         # F need Gaussian
#         torch.nn.init.normal_(self.l1.weight.data, mean=0.0, std=1)
#         self.w_scale = (self.N)**(1/2)
#
#         for param in self.parameters():
#             param.requires_grad = False
#
#     def forward(self, x):
#         x = self.l1(x)
#         # w rescale
#         x = self.l2(x)/((self.N)**(1/2))
#         x = x/(self.D**(1/2))
#         x = self.activation(x)
#         x = self.l3(x)
#         return x
#
#     def g_(self):
#         return self.activation_func.val
#
#     def dg_(self):
#         return self.activation_func.diff_val
#
#     def F(self):
#         return self.l1.weight.data.T.detach().cpu().numpy()
#
#     def u(self, c):
#         c = torch.Tensor(c)
#         u = self.l1(c)/(self.D**(1/2)) # f(c*F/sqrt(D))
#         return u.detach().cpu().numpy()
#
#     def w_(self):
#         # ! matmul
#         return (torch.matmul(self.l1.weight.data.T, self.l2.weight.data.T).detach().cpu().numpy().T)/((self.N)**(1/2))
#
#     def v_(self):
#         return self.l3.weight.data.T.detach().cpu().numpy().T


class TeacherNet(nn.Module):
    def __init__(self, D, N, M, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE", feature_activation="SIGN"):
        super(TeacherNet, self).__init__()
        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01

        if feature_activation == "SIGN":
            print("sign nonlinear")
            self.feat_act = lambda x: torch.sign(x)
        elif feature_activation == "TANH":
            self.feat_act = lambda x: torch.tanh(x)
        elif feature_activation == "RELU":
            print("relu nonlinear")
            self.feat_act = lambda x: torch.nn.ReLU()(x)
        elif feature_activation == "HardTanh":
            print("relu nonlinear")
            self.feat_act = lambda x: torch.nn.Hardtanh()(x)
        else:
            print("default sign nonlinear")
            self.feat_act = lambda x: torch.sign(x)

        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type)

        self.D = D
        self.N = N
        self.l0 = nn.Linear(D, N, bias=bias)

        self.l1 = nn.Linear(D, M, bias=bias)
        self.scaler = Multiply(1 / (self.D ** (1 / 2)))
        self.l2 = nn.Linear(M, Nc, bias=bias)
        self.activation = self.activation_func.val_torch

        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight.data, mean=0.0, std=std)
        # F ~ Gaussian
        torch.nn.init.normal_(self.l0.weight.data, mean=0.0, std=1)

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        x = self.l1(x)
        x = self.scaler(x)
        x = self.activation(x)
        x = self.l2(x)
        return x

    def g_(self):
        return self.activation_func.val

    def dg_(self):
        return self.activation_func.diff_val

    def F(self):
        return self.l0.weight.data.T.detach().cpu().numpy()

    def u(self, c):
        c = torch.Tensor(c)
        u = self.l0(c)
        u = self.scaler(u)
        return u.detach().cpu().numpy()

    def X(self, c):
        x = self.l0(c)
        x = self.scaler(x)
        x = self.feat_act(x)
        return x

    def w_(self):
        return self.l1.weight.data.T.detach().cpu().numpy().T

    def v_(self):
        return self.l2.weight.data.T.detach().cpu().numpy().T

####
### numpy version
####


class TeacherNet_numpy:
    def __init__(self, D, N, M, Nc=1, activation="sigmoidal", init="INIT_LARGE", feature_activation="SIGN", seed=42):
        np.random.seed(seed)
        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01

        if feature_activation == "SIGN":
            self.feat_act = lambda x: np.sign(x)
        elif feature_activation == "Identity":
            self.feat_act = lambda x: x
        else:
            self.feat_act = lambda x: x * (x > 0)

        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type)

        self.D = D
        self.N = N
        self.l0 = np.random.normal(0,1,(D,N)).T
        self.l1 = np.random.normal(0,std, (D, M)).T
        self.scaler = lambda x: x * (1 / (np.sqrt(self.D)))
        self.activation = self.activation_func.val
        self.l2 = np.random.normal(0, std, (M, Nc)).T

    def forward(self, x):
        x = x @ self.l1.T
        x = self.scaler(x)
        x = self.activation(x)
        x = x @ self.l2.T
        return x

    def g_(self):
        return self.activation_func.val

    def dg_(self):
        return self.activation_func.diff_val

    def F(self):
        return self.l0.T

    def u(self, c):
        u = c @ self.l0.T
        u = self.scaler(u)
        return u

    def X(self, c):
        x = c @ self.l0.T
        x = self.scaler(x)
        x = self.feat_act(x)
        return x

    def w_(self):
        return self.l1

    def v_(self):
        return self.l2



class StudentNet_numpy():
    def __init__(self, N, K, Nc=1, activation="sigmoidal", init="INIT_LARGE", seed=42):
        np.random.seed(seed)

        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01
        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type)

        self.N = N
        self.l1 = np.random.normal(0, std, (N,K)).T
        self.scaler = lambda x : x * (1 / np.sqrt(self.N))
        self.l2 = np.random.normal(0, std, (K, Nc)).T
        self.activation = self.activation_func.val

    def forward(self, x):
        x = x @ self.l1.T
        x = self.scaler(x)
        x = self.activation(x)
        x = x @ self.l2.T
        return x

    def g(self):
        return self.activation_func.val

    def dg(self):
        return self.activation_func.diff_val

    def w(self):
        return self.l1

    def v(self):
        return self.l2


def mse_loss(input, target):
    return torch.Tensor(nn.MSELoss(reduction='mean')(input, target) * (1 / 2))
