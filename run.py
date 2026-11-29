import copy
import csv
import os
import os.path as osp
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader

from dataset import load_task_graph
from icvae import ViewGenerator, load_icvae
from model import TARGET, VARIANTS, UnifiedHMSL, count_parameters
from utils import (confusion_counts, get_device, get_parser, mean_std, metrics_from_counts, mkdir,
                   seed_everything)

warnings.filterwarnings('ignore')
BASE_DIR = osp.dirname(osp.realpath(__file__))


class Task:
    def __init__(self, name, args, device):
        self.name = name
        self.target = TARGET[name]
        self.device = device
        self.data = load_task_graph(name, args.split_seed)
        cfg = VARIANTS[args.variant]
        self.icvae = None
        self.views = None
        if cfg['gen']:
            if cfg['icvae']:
                path = osp.join(BASE_DIR, args.icvae_dir, f'icvae_{name}.pkl')
                in_dim = self.data[self.target].x.size(1)
                self.icvae = load_icvae(path, in_dim, self.data.edge_types, args.latent_size, device)
                self.views = ViewGenerator(self.data.edge_types, args.K, 'icvae', self.icvae)
            else:
                self.views = ViewGenerator(self.data.edge_types, args.K, 'copy')
        self.loaders = {split: self.make_loader(split, args) for split in ('train', 'val', 'test')}

    def make_loader(self, split, args):
        mask = self.data[self.target][f'{split}_mask']
        return NeighborLoader(self.data, num_neighbors=[args.num_neighbors] * 2, shuffle=split == 'train',
                              input_nodes=(self.target, mask), batch_size=args.batch_size)

    def forward(self, model, batch):
        batch = batch.to(self.device)
        views = self.views(batch.x_dict) if self.views is not None else None
        logits, loss_tri, gates = model(views, batch.x_dict, batch.edge_index_dict, self.name)
        bs = batch[self.target].batch_size
        return batch, bs, logits, loss_tri, gates


def train_epoch(model, tasks, optimizer, lam):
    model.train()
    steps, total = 0, 0.0
    for batches in zip(*[t.loaders['train'] for t in tasks]):
        optimizer.zero_grad()
        loss = 0.0
        for task, batch in zip(tasks, batches):
            batch, bs, logits, loss_tri, _ = task.forward(model, batch)
            loss = loss + F.cross_entropy(logits[:bs], batch[task.target].y[:bs]) + lam * loss_tri
        loss.backward()
        optimizer.step()
        steps += 1
        total += float(loss)
    return steps, total / max(steps, 1)


@torch.no_grad()
def predict(model, task, split, with_gates=False):
    model.eval()
    out = {'node_id': [], 'y_true': [], 'prob': [], 'y_pred': [], 'gates': {}}
    for batch in task.loaders[split]:
        batch, bs, logits, _, gates = task.forward(model, batch)
        logits = logits[:bs]
        out['node_id'].append(batch[task.target].n_id[:bs].cpu())
        out['y_true'].append(batch[task.target].y[:bs].cpu())
        out['prob'].append(torch.softmax(logits, dim=-1)[:, 1].cpu())
        out['y_pred'].append(logits.argmax(dim=-1).cpu())
        if with_gates:
            for name, value in gates.get(task.target, {}).items():
                out['gates'].setdefault(name, []).append(value[:bs].view(-1).cpu())
    for key in ('node_id', 'y_true', 'prob', 'y_pred'):
        out[key] = torch.cat(out[key]).numpy()
    out['gates'] = {k: torch.cat(v).numpy() for k, v in out['gates'].items()}
    return out


def evaluate(model, task, split, with_gates=False):
    pred = predict(model, task, split, with_gates)
    counts = confusion_counts(pred['y_true'], pred['y_pred'])
    return pred, counts, metrics_from_counts(*counts)


def append_csv(path, rows, fieldnames):
    exists = osp.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


GATE_FIELDS = ['seed', 'stage', 'task', 'node_type', 'node_id', 'y_true', 'alpha_gc', 'alpha_cg', 'alpha_tcg']
PRED_FIELDS = ['seed', 'split', 'node_id', 'y_true', 'prob', 'y_pred']


def gate_rows(seed, stage, task, pred):
    rows = []
    for i in range(len(pred['node_id'])):
        row = {'seed': seed, 'stage': stage, 'task': task.name, 'node_type': task.target,
               'node_id': int(pred['node_id'][i]), 'y_true': int(pred['y_true'][i])}
        for name in ('alpha_gc', 'alpha_cg', 'alpha_tcg'):
            row[name] = f"{pred['gates'][name][i]:.6f}" if name in pred['gates'] else ''
        rows.append(row)
    return rows


def pred_rows(seed, split, pred):
    return [{'seed': seed, 'split': split, 'node_id': int(pred['node_id'][i]), 'y_true': int(pred['y_true'][i]),
             'prob': f"{pred['prob'][i]:.6f}", 'y_pred': int(pred['y_pred'][i])}
            for i in range(len(pred['node_id']))]


def build_model(args, tasks, device):
    first = tasks[0].data
    in_dims = {nt: first[nt].x.size(1) for nt in first.node_types}
    return UnifiedHMSL(first.metadata(), in_dims, [t.name for t in tasks], args.variant, args.hidden,
                       args.margin, args.dropout, args.tcg_hidden, args.fusion_hidden).to(device)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed_inference(model, tasks, device):
    sync(device)
    t = time.perf_counter()
    results = {task.name: evaluate(model, task, 'test') for task in tasks}
    sync(device)
    return results, time.perf_counter() - t


def run_seed(seed, args, tasks, device, tag, out_dir):
    seed_everything(seed)
    model = build_model(args, tasks, device)
    lam = args.lam if VARIANTS[args.variant]['triplet'] else 0.0
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_params = count_parameters(model)
    n_frozen = sum(sum(p.numel() for p in t.icvae.parameters()) for t in tasks if t.icvae is not None)
    print(f'[{tag}] seed {seed}: trainable GNN parameters {n_params:,}; frozen ICVAE parameters {n_frozen:,}')

    if args.dump_gates:
        for task in tasks:
            pred = predict(model, task, 'test', with_gates=True)
            append_csv(osp.join(out_dir, f'gates_{tag}.csv'), gate_rows(seed, 'init', task, pred), GATE_FIELDS)
        seed_everything(seed)
        model = build_model(args, tasks, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    best_score, best_state, best_epoch, wait = -np.inf, None, 0, 0
    steps_total, steps_at_best, epoch, val_time = 0, 0, 0, 0.0
    sync(device)
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        steps, loss = train_epoch(model, tasks, optimizer, lam)
        steps_total += steps
        sync(device)
        tv = time.perf_counter()
        val_macro = {t.name: evaluate(model, t, 'val')[2]['Macro'] for t in tasks}
        sync(device)
        val_time += time.perf_counter() - tv
        score = sum(val_macro.values())
        if score > best_score:
            best_score, best_epoch, wait = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            steps_at_best = steps_total
        else:
            wait += 1
        print(f'[{tag}] seed {seed} epoch {epoch:3d} loss {loss:.4f} '
              + ' '.join(f'val_macro_{k} {v:.2f}' for k, v in val_macro.items()))
        if wait > args.patience:
            break
    sync(device)
    total_time = time.perf_counter() - t0
    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == 'cuda' else 0.0

    ckpt_path = osp.join(mkdir(osp.join(out_dir, 'ckpt')), f'{tag}_seed{seed}.pt')
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)
    results, infer_time = timed_inference(model, tasks, device)

    sync(device)
    t2 = time.perf_counter()
    loaded = build_model(args, tasks, device)
    loaded.load_state_dict(torch.load(ckpt_path, map_location=device))
    timed_inference(loaded, tasks, device)
    infer_load_time = time.perf_counter() - t2
    del loaded
    if not args.save_ckpt:
        os.remove(ckpt_path)

    rows = []
    for task in tasks:
        _, counts, m = results[task.name]
        tp, fp, fn, tn = counts
        rows.append({'tag': tag, 'variant': args.variant, 'mode': args.mode, 'seed': seed, 'task': task.name,
                     'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                     'Prec': round(m['Prec'], 4), 'Rec': round(m['Rec'], 4), 'F1': round(m['F1'], 4),
                     'Macro': round(m['Macro'], 4), 'best_epoch': best_epoch, 'stop_epoch': epoch,
                     'steps_total': steps_total, 'steps_at_best': steps_at_best,
                     'train_time_s': round(total_time - val_time, 2), 'val_time_s': round(val_time, 2),
                     'total_time_s': round(total_time, 2), 'infer_time_s': round(infer_time, 2),
                     'infer_with_load_time_s': round(infer_load_time, 2),
                     'peak_mem_gb': round(peak_mem, 4), 'params': n_params, 'frozen_params': n_frozen})
        print(f'[{tag}] seed {seed} {task.name} test: TP {tp} FP {fp} FN {fn} TN {tn} '
              f"Prec {m['Prec']:.2f} Rec {m['Rec']:.2f} F1 {m['F1']:.2f} Macro {m['Macro']:.2f}")
        if args.save_preds or args.dump_gates:
            test_pred = predict(model, task, 'test', with_gates=args.dump_gates)
        if args.save_preds:
            val_pred = predict(model, task, 'val')
            path = osp.join(out_dir, f'preds_{tag}_{task.name}.csv')
            append_csv(path, pred_rows(seed, 'val', val_pred) + pred_rows(seed, 'test', test_pred), PRED_FIELDS)
        if args.dump_gates:
            append_csv(osp.join(out_dir, f'gates_{tag}.csv'), gate_rows(seed, 'best', task, test_pred), GATE_FIELDS)
    return rows


SUMMARY_KEYS = ('Prec', 'Rec', 'F1', 'Macro', 'TP', 'FP', 'FN', 'TN', 'best_epoch', 'stop_epoch', 'steps_total',
                'steps_at_best', 'train_time_s', 'val_time_s', 'total_time_s', 'infer_time_s',
                'infer_with_load_time_s', 'peak_mem_gb')


def summarize(all_rows, tag, out_dir):
    summary = []
    for task in sorted({r['task'] for r in all_rows}):
        rows = [r for r in all_rows if r['task'] == task]
        entry = {'tag': tag, 'task': task, 'runs': len(rows), 'params': rows[0]['params']}
        for key in SUMMARY_KEYS:
            m, s = mean_std([r[key] for r in rows])
            entry[key] = f'{m:.2f}±{s:.2f}'
        for key in ('best_epoch', 'stop_epoch', 'steps_total'):
            values = [r[key] for r in rows]
            entry[f'{key}_range'] = f'{min(values)}-{max(values)}'
        summary.append(entry)
        print(f'[{tag}] {task}: ' + ' '.join(f'{k} {entry[k]}' for k in ('Prec', 'Rec', 'F1', 'Macro')))
    append_csv(osp.join(out_dir, f'summary_{tag}.csv'), summary, list(summary[0].keys()))


def main():
    args = get_parser()
    print(args)
    device = get_device(args.gpu)
    task_names = ['Ponzi', 'Phish'] if args.mode == 'multi' else [args.task]
    tag = f'{args.mode}_{args.variant}' + ('' if args.mode == 'multi' else f'_{args.task}')
    out_dir = mkdir(osp.join(BASE_DIR, args.out_dir))
    tasks = [Task(name, args, device) for name in task_names]
    all_rows = []
    for seed in args.seeds:
        rows = run_seed(seed, args, tasks, device, tag, out_dir)
        append_csv(osp.join(out_dir, f'runs_{tag}.csv'), rows, list(rows[0].keys()))
        all_rows.extend(rows)
    summarize(all_rows, tag, out_dir)


if __name__ == '__main__':
    main()
