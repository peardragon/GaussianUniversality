import torch
import torch.functional
import torch.nn as nn
import numpy as np
import scipy.special


class Activation:
    def __init__(self, activation_type, use_torch=False):
        self.activation_type = activation_type.lower()
        self.use_torch = use_torch

    def val(self, x):
        if self.use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(x)
            if self.activation_type == 'relu':
                return torch.nn.functional.relu(x)
            elif self.activation_type == 'sigmoidal':
                return torch.special.erf(x / (2 ** (1 / 2)))
            elif self.activation_type == 'hardtanh':
                return torch.nn.functional.hardtanh(x)
            else:
                raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")
        else:
            if self.activation_type == 'relu':
                return self._relu_np(x)
            elif self.activation_type == 'sigmoidal':
                return self._sigmoidal_np(x)
            elif self.activation_type == 'hardtanh':
                return self._hardtanh_np(x)
            else:
                raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")

    def diff_val(self, x):
        if self.use_torch:
            if not isinstance(x, torch.Tensor):
                x = torch.from_numpy(x)
            if self.activation_type == 'relu':
                return (x > 0).float()
            elif self.activation_type == 'sigmoidal':
                return torch.sqrt(torch.tensor(2.0 / torch.pi, device=x.device)) * torch.exp(-0.5 * (x ** 2))
            elif self.activation_type == 'hardtanh':
                return ((x >= -1) & (x <= 1)).float()
            else:
                raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")
        else:
            if self.activation_type == 'relu':
                return self._relu_diff_np(x)
            elif self.activation_type == 'sigmoidal':
                return self._sigmoidal_diff_np(x)
            elif self.activation_type == 'hardtanh':
                return self._hardtanh_diff_np(x)
            else:
                raise ValueError("Unsupported activation type. Choose 'ReLU', 'Sigmoidal', or 'Hardtanh'.")

    def _relu_np(self, x):
        return np.maximum(0, x)

    def _relu_diff_np(self, x):
        return (x > 0).astype(float)

    def _sigmoidal_np(self, x):
        return scipy.special.erf(x / np.sqrt(2))

    def _sigmoidal_diff_np(self, x):
        return np.sqrt(2 / np.pi) * np.exp(-0.5 * (x ** 2))

    def _hardtanh_np(self, x):
        return np.clip(x, -1, 1)

    def _hardtanh_diff_np(self, x):
        return np.logical_and(x >= -1, x <= 1).astype(float)


class Multiply(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        x = torch.mul(x, self.alpha)
        return x


class StudentNet(nn.Module):
    def __init__(self, N, K, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE", use_torch_activations=True):
        self.use_torch_activations = use_torch_activations
        super(StudentNet, self).__init__()
        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01
        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type, use_torch=use_torch_activations)

        self.N = N
        self.l1 = nn.Linear(N, K, bias=bias)
        self.scaler = Multiply(1 / (self.N ** (1 / 2)))
        self.l2 = nn.Linear(K, Nc, bias=bias)
        self.activation = self.activation_func.val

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

class TeacherNet(nn.Module):
    def __init__(self, D, N, M, Nc=1, bias=False, activation="ReLU", init="INIT_LARGE", feature_activation="SIGN", use_torch_activations=True):
        self.use_torch_activations = use_torch_activations
        super(TeacherNet, self).__init__()
        if init == "INIT_LARGE":
            std = 1
        else:
            std = 0.01
        feature_activation = feature_activation.lower()
        if feature_activation == "sign":
            print("sign nonlinear")
            self.feat_act = lambda x: torch.sign(x)
        elif feature_activation == "tanh":
            print("tanh nonlinear")
            self.feat_act = lambda x: torch.tanh(x)
        elif feature_activation == "relu":
            print("relu nonlinear")
            self.feat_act = lambda x: torch.nn.ReLU()(x)
        elif feature_activation == "hardtanh":
            print("Hard tanh nonlinear")
            self.feat_act = lambda x: torch.nn.Hardtanh()(x)
        else:
            print("default sign nonlinear")
            self.feat_act = lambda x: torch.sign(x)

        self.activation_type = activation.lower()
        self.activation_func = Activation(self.activation_type, use_torch=use_torch_activations)

        self.D = D
        self.N = N
        self.l0 = nn.Linear(D, N, bias=bias)

        self.l1 = nn.Linear(D, M, bias=bias)
        self.scaler = Multiply(1 / (self.D ** (1 / 2)))
        self.l2 = nn.Linear(M, Nc, bias=bias)
        self.activation = self.activation_func.val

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


def mse_loss(input, target):
    return torch.nn.functional.mse_loss(input, target, reduction='mean') / 2