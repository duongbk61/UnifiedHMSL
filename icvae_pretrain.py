import os.path as osp
import time

import torch
from tqdm import tqdm

from dataset import load_task_graph
from icvae import build_icvae, icvae_loss
from utils import get_device, get_parser, mkdir, seed_everything

BASE_DIR = osp.dirname(osp.realpath(__file__))


def edge_tensors(data):
    offsets, start = {}, 0
    for nt in data.node_types:
        offsets[nt] = start
        start += data[nt].num_nodes
    x_all = torch.cat([data[nt].x for nt in data.node_types], dim=0)
    src, dst, rel = [], [], []
    for i, edge_type in enumerate(data.edge_types):
        edge_index = data[edge_type].edge_index
        src.append((edge_index[0] + offsets[edge_type[0]]).to(torch.int32))
        dst.append((edge_index[1] + offsets[edge_type[2]]).to(torch.int32))
        rel.append(torch.full((edge_index.size(1),), i, dtype=torch.uint8))
    return x_all, torch.cat(src), torch.cat(dst), torch.cat(rel)


def pretrain(args, data, device):
    x_all, src, dst, rel = edge_tensors(data)
    x_all = x_all.to(device)
    eye = torch.eye(len(data.edge_types), device=device)
    in_dim = x_all.size(1)
    model = build_icvae(in_dim, data.edge_types, args.latent_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.pretrain_lr)
    num_edges = src.numel()
    model.train()
    for epoch in range(args.pretrain_epochs):
        perm = torch.randperm(num_edges)
        total = total_bce = total_kld = 0.0
        steps = 0
        for start in tqdm(range(0, num_edges, args.pretrain_batch_size), desc=f'ICVAE epoch {epoch + 1}'):
            idx = perm[start:start + args.pretrain_batch_size]
            u = src[idx].long().to(device)
            v = dst[idx].long().to(device)
            r = rel[idx].long().to(device)
            x, c, e = x_all[v], x_all[u], eye[r]
            recon_x, mean, log_var, _ = model(x, c, e)
            loss, bce, kld = icvae_loss(recon_x, x, mean, log_var)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss)
            total_bce += float(bce)
            total_kld += float(kld)
            steps += 1
        print(f'epoch {epoch + 1}: loss {total / steps:.4f}  bce {total_bce / steps:.4f}  kl {total_kld / steps:.4f}')
    return model


if __name__ == '__main__':
    args = get_parser()
    device = get_device(args.gpu)
    tasks = ['Ponzi', 'Phish'] if args.mode == 'multi' else [args.task]
    out_dir = mkdir(osp.join(BASE_DIR, args.icvae_dir))
    for task in tasks:
        seed_everything(args.pretrain_seed)
        data = load_task_graph(task, args.split_seed)
        print(task, data)
        t0 = time.perf_counter()
        model = pretrain(args, data, device)
        print(f'{task}: pre-training time {(time.perf_counter() - t0) / 60:.1f} min')
        torch.save(model.state_dict(), osp.join(out_dir, f'icvae_{task}.pkl'))
