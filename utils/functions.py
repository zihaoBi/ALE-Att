import sys
import os
import torch.nn as nn
from sklearn.metrics import roc_auc_score as ras
import numpy as np
from torch.optim import RAdam, NAdam, Adadelta, Adam, SGD
import torch
from mAtt.optimizer import MixOptimizer
sys.path.append("..")


def select_optimizer(model_parameters, optimizer_name, lr=1e-3, weight_decay=0):
    optimizer_name = optimizer_name.lower()
    # print(optimizer_name)
    model_parameters = [p for p in model_parameters if p.requires_grad]
    if optimizer_name == 'radam' and RAdam is not None:
        return RAdam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adadelta':
        return Adadelta(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'adam':
        return Adam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'nadam' and NAdam is not None:
        return NAdam(model_parameters, lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'sgd' and SGD is not None:
        return SGD(model_parameters, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}.")


def generate_model_path(args):
    filename = (f'repeat{args.repeat}_sub{args.sub}_bs{args.bs}_epochs{args.epochs}_lr{args.lr}_wd{args.wd}_'
                f'in_size{args.in_size}_out_size{args.out_size}_power{args.power}_{args.metric}.pt')

    return filename


def testNetwork(net, testloader):
    net.eval()
    acc, test_len = 0, 0
    for xb, yb in testloader:
        with torch.no_grad():
            test_len += yb.shape[0]
            pred = net(xb)
            acc += (torch.max(pred, 1).indices == yb).sum().item()
            # if torch.argmax(softmax(pred)) == yb:
            #     acc += 1

    return acc / test_len


def testNetwork_auc(net, testloader):
    net.eval()
    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    for xb, yb in testloader:
        with torch.no_grad():
            pred = net(xb).cpu()
            y_pred = torch.cat((y_pred, pred[:, 1]), 0)
            y_true = torch.cat((y_true, yb.cpu()), 0)

    return ras(y_true.detach().numpy(), y_pred.detach().numpy())


def Network_acc(net, loader):
    net.eval()
    acc = 0
    softmax = nn.Softmax(dim=1)
    for xb, yb in loader:
        with torch.no_grad():
            pred = net(xb)
            if torch.argmax(softmax(pred)).item() == yb:
                acc += 1

    return acc / len(loader)


def Network_auc(net, loader):
    net.eval()
    y_pred = torch.empty(0)
    y_true = torch.empty(0)
    for xb, yb in loader:
        with torch.no_grad():
            pred = net(xb)
            y_pred = torch.cat((y_pred, pred[:, 1]), 0)
            y_true = torch.cat((y_true, yb), 0)

    return ras(y_true.detach().numpy(), y_pred.detach().numpy())


def save_res(res, res_path):
    res = res.numpy()
    mean = np.mean(res).item()
    std = np.std(res, axis=1, ddof=0).mean()
    mean_st = [f'{x:.4f}' for x in np.mean(res, axis=1).tolist()]
    std_st = [f'{x:.4f}' for x in np.std(res, axis=1, ddof=0).tolist()]
    print(f"mean:{mean:.2f}\tstd:{std:.2f}")
    header_info = 'Mean: {:.4f}\t'.format(mean) + 'Std: {:.4f}\n'.format(std) \
                  + f'St.Mean: {", ".join(mean_st)}\n' + f'St.Std:  {", ".join(std_st)}\n'

    np.savetxt(res_path, res, fmt='%.4f', comments='', delimiter='\t', header=header_info)


def check_model_nan(model):
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            print(f"🛑 NaN detected in parameter: {name}")

def train_network(net, train_loader, valid_loader, test_loader, args):

    CE = nn.CrossEntropyLoss()
    # 优化器初始化

    optimizer = select_optimizer(net.parameters(), args.optim, lr=args.lr, weight_decay=args.wd)
    optimizer = MixOptimizer(optimizer)
    bestLoss = 1e10
    test_metric = 0
    for ite in range(args.iterations):
        # check_model_nan(net)
        # for name, param in net.named_parameters():
        #     if param.grad is not None:
        #         grad_norm = torch.norm(param.grad)
        #         if torch.isnan(grad_norm) or grad_norm > 1e6:
        #             print(f"⚠️ Gradient exploding in {name}: norm={grad_norm:.2e}")

        net.train()
        acc_val, acc_tr, tr_len, val_len, TL, train_loss = 0, 0, 0, 0, 0, 0
        for xb, yb in train_loader:
            tr_len += yb.shape[0]
            out = net(xb)
            loss = CE(out, yb)
            optimizer.zero_grad()
            loss.backward()
            # nn.utils.clip_grad_norm_(net.parameters(), max_norm=3.0)
            optimizer.step()
            acc_tr += (torch.max(out, 1).indices == yb).sum().item()
            train_loss += loss.item() * yb.shape[0]
        net.eval()
        for xb, yb in valid_loader:
            val_len += yb.shape[0]
            with torch.no_grad():
                out = net(xb)
                # if torch.argmax(softmax(out)) == yb:
                #     acc_val += 1
                acc_val += (torch.max(out, 1).indices == yb).sum().item()
                TL += CE(out, yb).item() * yb.shape[0]

        if TL < bestLoss:
            if not os.path.exists(args.model_path):
                os.makedirs(args.model_path)
            bestLoss = TL
            final_path = generate_model_path(args)
            final_path = os.path.join(args.model_path, final_path)
            torch.save(net, final_path)
            testnet = torch.load(final_path)

            if args.scoring_metric == 'acc':
                test_metric = testNetwork(testnet, test_loader)
            elif args.scoring_metric == 'auc':
                test_metric = testNetwork_auc(testnet, test_loader)

        print(
            f'epoch:{ite + 1:03d}/{args.iterations} '
            f'train_loss:{train_loss / tr_len:.4f} train_acc:{acc_tr / tr_len:.4f} '
            f'val_loss:{TL / val_len:.4f} val_acc:{acc_val / val_len:.4f} '
            f'test_{args.scoring_metric}:{test_metric:.4f}')

    return test_metric


# def train_network(net, train_loader, valid_loader, test_loader, args):
#
#     CE = nn.CrossEntropyLoss()
#     # 优化器初始化
#
#     optimizer = select_optimizer(net.parameters(), args.optim, lr=args.lr, weight_decay=args.wd)
#     optimizer = MixOptimizer(optimizer)
#     bestLoss = 1e10
#     test_metric = 0
#     for ite in range(args.iterations):
#
#         net.train()
#         acc_val, acc_tr, tr_len, val_len, TL, train_loss = 0, 0, 0, 0, 0, 0
#         for xb, yb in train_loader:
#             # --------- NaN 检查点 1：输入是否为 NaN ----------
#             if torch.isnan(xb).any():
#                 print("🛑 NaN detected in training input xb")
#             if torch.isinf(xb).any():
#                 print("🛑 Inf detected in training input xb")
#
#             tr_len += yb.shape[0]
#             out = net(xb)
#
#             # --------- NaN 检查点 2：模型输出 ----------
#             if torch.isnan(out).any():
#                 print("🛑 NaN detected in model output!")
#             if torch.isinf(out).any():
#                 print("🛑 Inf detected in model output!")
#
#             loss = CE(out, yb)
#
#             # --------- NaN 检查点 3：loss ----------
#             if torch.isnan(loss).any() or torch.isinf(loss).any():
#                 print(f"🛑 NaN/Inf in loss at iteration {ite + 1}. Skipping step.")
#                 continue  # 跳过这次训练
#
#             optimizer.zero_grad()
#             loss.backward()
#
#             # --------- NaN 检查点 4：梯度 ----------
#             for name, param in net.named_parameters():
#                 if param.grad is not None:
#                     if torch.isnan(param.grad).any():
#                         print(f"🛑 NaN in gradients of {name}")
#                     if torch.norm(param.grad) > 1e6:
#                         print(f"⚠️  Large gradient in {name}: {torch.norm(param.grad).item():.2e}")
#
#             # 可选：梯度裁剪
#             # torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=3.0)
#
#             optimizer.step()
#             acc_tr += (torch.max(out, 1).indices == yb).sum().item()
#             train_loss += loss.item() * yb.shape[0]
#         net.eval()
#         for xb, yb in valid_loader:
#             val_len += yb.shape[0]
#             with torch.no_grad():
#                 out = net(xb)
#                 # if torch.argmax(softmax(out)) == yb:
#                 #     acc_val += 1
#                 acc_val += (torch.max(out, 1).indices == yb).sum().item()
#                 TL += CE(out, yb).item() * yb.shape[0]
#
#         if TL < bestLoss:
#             if not os.path.exists(args.model_path):
#                 os.makedirs(args.model_path)
#             bestLoss = TL
#             final_path = generate_model_path(args)
#             final_path = os.path.join(args.model_path, final_path)
#             torch.save(net, final_path)
#             testnet = torch.load(final_path)
#             if args.scoring_metric == 'acc':
#                 test_metric = testNetwork(testnet, test_loader)
#             elif args.scoring_metric == 'auc':
#                 test_metric = testNetwork_auc(testnet, test_loader)
#
#         print(
#             f'epoch:{ite + 1:03d}/{args.iterations} '
#             f'train_loss:{train_loss / tr_len:.4f} train_acc:{acc_tr / tr_len:.4f} '
#             f'val_loss:{TL / val_len:.4f} val_acc:{acc_val / val_len:.4f} '
#             f'test_{args.scoring_metric}:{test_metric:.4f}')
#
#     return test_metric