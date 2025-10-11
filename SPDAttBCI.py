import torch
from utils.functions import train_network, save_res
from model.SDPAtt import SPDAttBci2a
from utils.GetBci2a import get_all_dataloader
import os
import argparse
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(config_path="./conf/", config_name="bci.yaml", version_base=None)
def main(cfg: DictConfig) -> None:
            print(cfg.path)
            ap = argparse.ArgumentParser()
            ap.add_argument('--repeat', type=int, default=0, help='No.xxx repeat for training model')
            ap.add_argument('--sub', type=int, default=1, help='subjectxx you want to triain')
            ap.add_argument('--lr', type=float, default=cfg.lr, help='learning rate')
            ap.add_argument('--wd', type=float, default=cfg.wd, help='weight decay')
            ap.add_argument('--iterations', type=int, default=350, help='number of training iterations')
            ap.add_argument('--epochs', type=int, default=cfg.epochs,
                            help='number of epochs that you want to use for split EEG signals')
            ap.add_argument('--drop_out', type=float, default=0, help='')
            ap.add_argument('--bs', type=int, default=128, help='batch size')
            ap.add_argument('--model_path', type=str, default=cfg.path,
                            help='the folder path for saving the model')
            ap.add_argument('--data_path', type=str, default='./data/BCICIV_2a_mat', help='data path')
            ap.add_argument('--res_path', type=str, default='./result/bci2a/ablation_tangent',
                            help='data path')
            ap.add_argument("--scoring_metric", choices=["acc", "auc"], default="acc", help="performance_metric")
            ap.add_argument('--optim', type=str, default=cfg.optim, help='Optimization method.')
            ap.add_argument('--device', type=str, default=cfg.device)
            ap.add_argument('--spd_device', type=str, default='cpu')
            ap.add_argument('--in_size', type=int, default=cfg.in_size)
            ap.add_argument('--out_size', type=int, default=cfg.in_size)
            ap.add_argument('--metric', type=str, default=cfg.metric)
            ap.add_argument('--power', type=float, default=cfg.power)
            args, unknown = ap.parse_known_args()
            args.model_path = cfg.path
            trainLoader, validLoader, testLoader = get_all_dataloader(args)
            net = SPDAttBci2a(args)
            acc = train_network(net, trainLoader, validLoader, testLoader, args)
            print(f'{acc * 100:.2f}')



if __name__ == '__main__':
    main()
