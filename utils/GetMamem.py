import os
import torch
from torch.utils import data
from scipy import io


# session 123 is training set, session4 is validation set, and session5 is testing set. 
def get_all_dataloader(args):
    dev = torch.device("cpu")
    train = io.loadmat(os.path.join(args.data_path, 'U' + f'{args.sub:03d}' + '.mat'))
    temp_data = torch.Tensor(train['x_test']).unsqueeze(1)
    temp_label = torch.Tensor(train['y_test']).view(-1)

    # 划分训练集，验证集，测试集
    x_train = temp_data[:300]
    y_train = temp_label[:300]
    x_valid = temp_data[300:400]
    y_valid = temp_label[300:400]

    x_test = temp_data[400:500]
    y_test = temp_label[400:500]

    x_train = x_train.to(dev)
    y_train = y_train.long().to(dev)
    x_valid = x_valid.to(dev)
    y_valid = y_valid.long().to(dev)
    x_test = x_test.to(dev)
    y_test = y_test.long().to(dev)

    print(x_train.shape)
    print(y_train.shape)
    print(x_valid.shape)
    print(y_valid.shape)
    print(x_test.shape)
    print(y_test.shape)

    train_dataset = data.TensorDataset(x_train, y_train)
    valid_dataset = data.TensorDataset(x_valid, y_valid)
    test_dataset = data.TensorDataset(x_test, y_test)

    train_loader = data.DataLoader(
        dataset=train_dataset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    valid_loader = data.DataLoader(
        dataset=valid_dataset,
        batch_size=100,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    test_loader = data.DataLoader(
        dataset=test_dataset,
        batch_size=60,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, valid_loader, test_loader


# def get_all_dataloader(args):
#     dev = torch.device("cpu")
#
#     mat_files = sorted(glob.glob(os.path.join(args.data_path, 'U*.mat')))
#
#     # 测试集路径（只包含当前sub）
#     test_file = os.path.join(args.data_path, f'U{args.sub:03d}.mat')
#
#     # 加载测试集数据
#     test_data = io.loadmat(test_file)
#     x_test = torch.Tensor(test_data['x_test']).unsqueeze(1)
#     y_test = torch.Tensor(test_data['y_test']).view(-1)
#
#     # 加载除测试集以外的所有数据为训练+验证集
#     x_train_list, y_train_list = [], []
#     for file in mat_files:
#         if file == test_file:
#             continue
#         data = io.loadmat(file)
#         x_train_list.append(torch.Tensor(data['x_test']).unsqueeze(1))
#         y_train_list.append(torch.Tensor(data['y_test']).view(-1))
#
#     # 拼接所有训练数据
#     x_all = torch.cat(x_train_list, dim=0)
#     y_all = torch.cat(y_train_list, dim=0)
#
#     # 可选划分验证集：这里使用前 90% 为训练集，后 10% 为验证集
#     num_total = x_all.shape[0]
#     split_idx = int(num_total * 0.9)
#     x_train, x_valid = x_all[:split_idx], x_all[split_idx:]
#     y_train, y_valid = y_all[:split_idx], y_all[split_idx:]
#
#     train = io.loadmat(os.path.join(args.data_path, 'U' + f'{args.sub:03d}' + '.mat'))
#     temp_data = torch.Tensor(train['x_test']).unsqueeze(1)
#     temp_label = torch.Tensor(train['y_test']).view(-1)
#
#     # 划分训练集，验证集，测试集
#     # x_train = temp_data[:300]
#     # y_train = temp_label[:300]
#     # x_valid = temp_data[300:400]
#     # y_valid = temp_label[300:400]
#     #
#     # x_test = temp_data[400:500]
#     # y_test = temp_label[400:500]
#
#     x_train = x_train.to(dev)
#     y_train = y_train.long().to(dev)
#     x_valid = x_valid.to(dev)
#     y_valid = y_valid.long().to(dev)
#     x_test = x_test.to(dev)
#     y_test = y_test.long().to(dev)
#
#     x_all = torch.cat([x_train, x_valid, x_test], dim=0)  # [N_total, 1, C, T]
#     B, _, C, T = x_all.shape
#     x_all = x_all.squeeze(1)  # [B, C, T]
#
#     # 去均值：对每个样本在时间维度上减均值
#     x_all = x_all - x_all.mean(dim=-1, keepdim=True)  # [B, C, T]
#
#     # 计算协方差：x @ x.T / (T - 1)
#     cov_all = torch.matmul(x_all, x_all.transpose(1, 2)) / (T - 1)  # [B, C, C]
#     cov_mean = cov_all.mean(dim=0)
#
#     cov_mean = cov_mean + 1e-5 * torch.eye(C, device=x_all.device)
#
#     # Step 4: 求协方差的逆平方根（用 SVD 更稳）
#     U, S, V = torch.svd(cov_mean)
#     S_inv_sqrt = torch.diag(S.pow(-0.5))
#     cov_inv_sqrt = U @ S_inv_sqrt @ U.T  # [C, C]
#
#     x_train = cov_inv_sqrt.unsqueeze(0).unsqueeze(0) @ x_train.to(dev)
#     x_valid = cov_inv_sqrt.unsqueeze(0).unsqueeze(0) @ x_valid.to(dev)
#     x_test = cov_inv_sqrt.unsqueeze(0).unsqueeze(0) @ x_test.to(dev)
#
#     print(x_train.shape)
#     print(y_train.shape)
#     print(x_valid.shape)
#     print(y_valid.shape)
#     print(x_test.shape)
#     print(y_test.shape)
#
#     import torch.utils.data as data
#     train_dataset = data.TensorDataset(x_train, y_train)
#     valid_dataset = data.TensorDataset(x_valid, y_valid)
#     test_dataset = data.TensorDataset(x_test, y_test)
#
#     train_loader = data.DataLoader(
#         dataset=train_dataset,
#         batch_size=args.bs,
#         shuffle=True,
#         num_workers=0,
#         pin_memory=True
#     )
#     valid_loader = data.DataLoader(
#         dataset=valid_dataset,
#         batch_size=100,
#         shuffle=False,
#         num_workers=0,
#         pin_memory=True
#     )
#     test_loader = data.DataLoader(
#         dataset=test_dataset,
#         batch_size=100,
#         shuffle=False,
#         num_workers=0,
#         pin_memory=True
#     )
#
#     return train_loader, valid_loader, test_loader