import argparse
import os
import random

import numpy as np
import torch

VARIANT_NAMES = [
    'full', 'no_icvae', 'no_slog', 'no_triplet', 'no_cpa', 'cpa_fixed_gate', 'no_tcg',
    'mean_fusion', 'concat_fusion', 'matched_fusion', 'gen_only', 'raw_only',
]


def get_parser():
    parser = argparse.ArgumentParser(description='UnifiedHMSL: multi-task heterogeneous GNN for Ethereum Ponzi and phishing detection')
    parser.add_argument('--mode', choices=['multi', 'single'], default='multi')
    parser.add_argument('--task', choices=['Ponzi', 'Phish'], default='Ponzi')
    parser.add_argument('--variant', choices=VARIANT_NAMES, default='full')
    parser.add_argument('--seeds', type=int, nargs='+', default=[14, 21, 42, 77, 100, 7, 11, 33, 55, 88])
    parser.add_argument('--split_seed', type=int, default=14)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--K', type=int, default=3)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--margin', type=float, default=0.3)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--tcg_hidden', type=int, default=64)
    parser.add_argument('--fusion_hidden', type=int, default=260)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_neighbors', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--latent_size', type=int, default=50)
    parser.add_argument('--pretrain_epochs', type=int, default=3)
    parser.add_argument('--pretrain_lr', type=float, default=0.01)
    parser.add_argument('--pretrain_batch_size', type=int, default=512)
    parser.add_argument('--pretrain_seed', type=int, default=14)
    parser.add_argument('--icvae_dir', type=str, default='pretrain_model')
    parser.add_argument('--out_dir', type=str, default='result')
    parser.add_argument('--save_preds', action='store_true')
    parser.add_argument('--dump_gates', action='store_true')
    parser.add_argument('--save_ckpt', action='store_true')
    parser.add_argument('--gpu', type=str, default='0')
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(gpu):
    return torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')


def mkdir(path):
    os.makedirs(path, exist_ok=True)
    return path


def slog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def l1_normalize(x):
    s = x.abs().sum(dim=-1, keepdim=True)
    return x / s.masked_fill(s == 0, 1.0)


def metrics_from_counts(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    prec_n = tn / (tn + fn) if tn + fn else 0.0
    rec_n = tn / (tn + fp) if tn + fp else 0.0
    f1_n = 2 * prec_n * rec_n / (prec_n + rec_n) if prec_n + rec_n else 0.0
    return {'Prec': 100 * prec, 'Rec': 100 * rec, 'F1': 100 * f1, 'Macro': 100 * (f1 + f1_n) / 2}


def confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def mean_std(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0
