import torch
import torch.nn as nn
import model.functionals as functions
from typing import Any
import math
from .SPDMLR import SPDRMLR

def calcuK(S: torch.Tensor) -> torch.Tensor:
    # b, c, h = S.shape
    Sr = S.unsqueeze(-2)
    Sc = S.unsqueeze(-1)
    K = Sc - Sr
    K = 1.0 / K
    K[torch.isinf(K)] = 0
    K[torch.isnan(K)] = 0
    return K


class OrthMapFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p):
        # U, S, V = torch.linalg.svd(x)
        S, U = torch.linalg.eigh(x)
        S, indices = torch.sort(S, descending=True)
        U = torch.gather(U, -1, indices.unsqueeze(-2).expand_as(U))
        ctx.save_for_backward(U, S)
        return U[..., :p]

    @staticmethod
    def backward(ctx, grad_output):
        U, S = ctx.saved_tensors
        *batch_dims, h, w = grad_output.shape
        p = h - w
        pad_zero = torch.zeros(*batch_dims, h, p)
        # 调整输出格式
        grad_output = torch.cat((grad_output, pad_zero), -1)
        Ut = U.transpose(-1, -2)
        K = calcuK(S)
        mid_1 = K.transpose(-1, -2) * torch.matmul(Ut, grad_output)
        mid_2 = torch.matmul(U, mid_1)
        return torch.matmul(mid_2, Ut), None


class Signal2Spd(nn.Module):
    # convert signal epoch to SPD matrix
    def __init__(self, power=1.0, device='cuda', tr_norm=True):
        super().__init__()
        self.device = device
        self.power = torch.tensor(power, device=self.device)
        self.tr_norm = tr_norm

    def forward(self, x):
        x = x.squeeze()
        x = x - x.mean(dim=-1, keepdim=True)
        cov = x @ x.transpose(-1, -2) / (x.shape[-1] - 1)
        if self.tr_norm:
            cov /= cov.diagonal(offset=0, dim1=-1, dim2=-2).sum(-1, keepdim=True).unsqueeze(-1)
        cov = cov + (1e-5 * torch.eye(cov.shape[-1], device=x.device))
        return cov


def patch_len(n, epochs):
    base = n // epochs
    remainder = n % epochs
    list_len = [base + 1 if i < remainder else base for i in range(epochs)]
    return list_len


class E2R(nn.Module):
    def __init__(self, epochs, power=1.0, device='cuda', dim=-1):
        super().__init__()
        self.epochs = epochs
        self.device = device
        self.power = power
        self.signal2spd = Signal2Spd(self.power, device=device)
        self.dim = dim

    def forward(self, x):
        # x with shape[bs, ch, time]
        list_patch = patch_len(x.shape[self.dim], int(self.epochs))
        x_list = list(torch.split(x, list_patch, dim=self.dim))
        for i, item in enumerate(x_list):
            x_list[i] = self.signal2spd(item)

        x = torch.stack(x_list)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = x.permute(1, 0, 2, 3)
        return x


class E2RTimeLevel(nn.Module):
    """
    Split and transform the signal into a SPD matrix.
    """

    def __init__(self, epochs):
        super().__init__()
        self.epochs = epochs
        self.proj = Signal2Spd()
        self.epochs_dimension = -1

    def forward(self, x):
        x = x.squeeze()
        x_list = []
        for j in range(1, self.epochs + 1):
            list_patch = patch_len(x.shape[-1], int(j))
            x_len_list = list(torch.split(x, list_patch, dim=-1))
            for i, item in enumerate(x_len_list):
                x_list.append(self.proj(item))
        output = torch.stack(x_list)
        if output.ndim == 3:
            output = output.unsqueeze(1)
        output = output.permute(1, 0, 2, 3)
        return output


class SPDAttention(nn.Module):
    def __init__(self, in_size, out_size, num_class, epoch, metric="lem", device='cpu', spe_device='cpu'):
        super(SPDAttention, self).__init__()
        self.device = device
        self.spd_device = spe_device
        self.d_in = in_size
        self.d_out = out_size
        self.metric = metric
        self.dtype = torch.float32
        self.W = nn.Parameter(torch.ones(out_size).to(self.device, self.dtype))
        self.q_weight = nn.Parameter((torch.randn(in_size, out_size) * 2 - 1).to(self.device, self.dtype),
                                     requires_grad=True)
        self.k_weight = nn.Parameter((torch.randn(in_size, out_size) * 2 - 1).to(self.device, self.dtype),
                                     requires_grad=True)
        self.v_weight = nn.Parameter((torch.randn(in_size, out_size) * 2 - 1).to(self.device, self.dtype),
                                     requires_grad=True)
        self.rmlr = SPDRMLR(out_size, num_class,  self.device, metric=self.metric)
        self.diffeo = functions.sym_Glogm.apply
        self.inv_diffeo = functions.sym_Gexpm.apply

    @staticmethod
    def transformation(x: torch.Tensor, y: torch.Tensor) -> torch:
        # mat_orth = cayley_map(matrix2skew(x))
        mat_orth = torch.linalg.qr(x)[0]
        y = mat_orth.transpose(-1, -2) @ y @ mat_orth
        return y.tril(-1) + y.tril(-1).transpose(-1, -2)

    @staticmethod
    def distance(mat_a, mat_b):
        inner_term = mat_a - mat_b
        return torch.norm(inner_term, dim=[-1, -2])

    @staticmethod
    def w_mean(weight, cov):
        weight = weight.unsqueeze(-1).unsqueeze(-1)
        w_mean = cov.unsqueeze(2) * weight
        return w_mean.sum(dim=1)

    def forward(self, x):
        q = self.transformation(self.q_weight, x)
        k = self.transformation(self.k_weight, x)
        v = self.transformation(self.v_weight, x)
        q = self.diffeo(q, self.W)
        k = self.diffeo(k, self.W)
        v = self.diffeo(v, self.W)

        atten_energy = self.distance(q.unsqueeze(1), k.unsqueeze(2))

        atten_prob = nn.Softmax(dim=-2)(1 / (1 + torch.log(1 + atten_energy))).permute(0, 2, 1)
        x = self.w_mean(atten_prob, v)
        x = x.mean(1, keepdim=True)
        x = self.rmlr(x, self.W)
        return x

class SPDAttBci2a(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.device = args.device
        self.spd_device = args.spd_device
        # FE
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 22, (22, 1)).to(self.device),
            nn.BatchNorm2d(22).to(self.device),
            nn.Conv2d(22, args.in_size, (1, 12), padding=(0, 6)).to(self.device),
            nn.BatchNorm2d(args.in_size).to(self.device),
        )

        # E2R
        self.ract = E2R(epochs=args.epochs, power=args.power, device=args.device).to(self.device)
        # riemannian part
        self.att = SPDAttention(args.in_size, args.out_size, args.num_class, args.epochs, metric=args.metric, device=self.device)


    def forward(self, x):
        x = self.cnn(x)
        x = self.ract(x)
        x = self.att(x)
        return x


class SPDAttMamem(nn.Module):
    def __init__(self, args: Any):
        super().__init__()
        self.device = args.device
        self.spd_device = args.spd_device
        # FE
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 125, (8, 1)).to(self.device),
            nn.BatchNorm2d(125).to(self.device),
            nn.Conv2d(125, args.in_size, (1, 36), padding=(0, 18)).to(self.device),
            nn.BatchNorm2d(args.in_size).to(self.device)
        )
        # E2R
        self.ract1 = E2R(args.epochs).to(self.device)
        # riemannian part
        self.att2 = SPDAttention(args.in_size, args.out_size, args.num_class, args.epochs, args.metric, self.device, self.spd_device)


    def forward(self, x):
        x = self.cnn(x)
        x = self.ract(x)
        x = self.att(x)
        return x.to(self.spd_device)



def extract_spd_patches(x, k=3, stride=1):
    """
    Extract SPD sub-patches (principal submatrices) from CxC SPD matrices.

    Args:
        x: Tensor of shape [Bz, T, C, C], where each [C, C] is SPD
        k: size of sliding window (patch size)
        stride: sliding step size

    Returns:
        patches: Tensor of shape [Bz, T, N_patch, k, k]
    """
    Bz, T, C, _ = x.shape
    assert C >= k, "k must be less than or equal to matrix size C"

    out_size = (C - k) // stride + 1
    N_patch = out_size ** 2
    patches = []

    for i in range(out_size):
        for j in range(out_size):
            row_idx = torch.arange(i, i + k)
            col_idx = torch.arange(j, j + k)
            grid = torch.cartesian_prod(row_idx, col_idx)
            patch = x[..., row_idx[:, None], col_idx]  # shape: [Bz, T, k, k]
            patches.append(patch)

    # shape: [N_patch, Bz, T, k, k] → [Bz, T, N_patch, k, k]
    patches = torch.stack(patches, dim=0).permute(1, 2, 0, 3, 4)
    return patches
