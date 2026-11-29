import os.path as osp
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.data import HeteroData, InMemoryDataset

BASE_DIR = osp.dirname(osp.realpath(__file__))
RAW_DIR = osp.join(BASE_DIR, 'dataset')
EDGE_FILES = [
    (('CA', 'call', 'CA'), 'call_ca_ca.csv'),
    (('EOA', 'call', 'CA'), 'call_eoa_ca.csv'),
    (('EOA', 'trans', 'CA'), 'trans_eoa_ca.csv'),
    (('CA', 'trans', 'CA'), 'trans_ca_ca.csv'),
    (('CA', 'trans', 'EOA'), 'trans_ca_eoa.csv'),
    (('EOA', 'trans', 'EOA'), 'trans_eoa_eoa.csv'),
]


def drop_inactive(df):
    inactive = (df['N_inv_c'] == 0) & (df['N_return_c'] == 0) & (df['N_inv_t'] == 0) & (df['N_return_t'] == 0)
    return df.drop(df[inactive].index)


def load_edges(path, maps):
    edge_index, edge_attr = {}, {}
    for edge_type, file_name in EDGE_FILES:
        src_map, dst_map = maps[edge_type[0]], maps[edge_type[2]]
        df = pd.read_csv(osp.join(path, 'edge', file_name))
        df = df[df[':START_ID'].isin(list(src_map)) & df[':END_ID'].isin(list(dst_map))].copy()
        df[':START_ID'] = df[':START_ID'].map(src_map)
        df[':END_ID'] = df[':END_ID'].map(dst_map)
        values = torch.tensor(df.values.astype(np.float64))
        edge_index[edge_type] = values[:, :2].to(torch.long).t().contiguous()
        edge_attr[edge_type] = values[:, 2:].to(torch.float)
    return edge_index, edge_attr


def stratified_split(num_labeled, y, seed):
    index = np.arange(num_labeled)
    train_index, test_index = train_test_split(index, test_size=0.2, random_state=seed, stratify=y)
    train_index, val_index = train_test_split(train_index, test_size=0.25, random_state=seed, stratify=y[train_index])
    return train_index, val_index, test_index


def index_to_mask(index, size):
    mask = torch.zeros((size,), dtype=torch.bool)
    mask[index] = True
    return mask


def build_graph(x_dict, edge_index, edge_attr, target, y, splits):
    data = HeteroData()
    for node_type, x in x_dict.items():
        data[node_type].x = x
    data[target].y = F.pad(y, pad=(0, x_dict[target].shape[0] - y.shape[0]), mode='constant', value=2)
    for edge_type, _ in EDGE_FILES:
        data[edge_type].edge_index = edge_index[edge_type]
        data[edge_type].edge_attr = edge_attr[edge_type]
    size = x_dict[target].shape[0]
    for name, index in zip(('train', 'val', 'test'), splits):
        data[target][f'{name}_mask'] = index_to_mask(index, size)
    return data


class HEIGDataset(InMemoryDataset):
    def __init__(self, root: str, split_seed: int = 14, transform: Optional[Callable] = None,
                 pre_transform: Optional[Callable] = None):
        self.split_seed = split_seed
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self) -> str:
        return f'data_split{self.split_seed}.pt'

    def save_graph(self, data):
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        torch.save(self.collate([data]), self.processed_paths[0])

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}()'


class Ponzi(HEIGDataset):
    def process(self):
        path = osp.join(RAW_DIR, 'Ponzi_unbalance')
        ca_labeled = drop_inactive(pd.read_csv(osp.join(path, 'CA_labeled.csv')))
        ca = pd.concat([ca_labeled, pd.read_csv(osp.join(path, 'CA_unlabeled.csv'))])
        ca_x = torch.tensor(ca.iloc[:, 1:].values).to(torch.float)

        eoa_names = pd.read_csv(osp.join(path, 'EOA.csv'))['name'].tolist()
        eoa_all = pd.read_csv(osp.join(RAW_DIR, 'node_hete_EOA.csv'))
        eoa = eoa_all[eoa_all['Address'].isin(eoa_names)]
        eoa_x = torch.tensor(eoa.iloc[:, 1:].values).to(torch.float)

        maps = {
            'CA': {name: i for i, name in enumerate(ca['Address'])},
            'EOA': {name: i for i, name in enumerate(eoa['Address'])},
        }
        edge_index, edge_attr = load_edges(path, maps)

        y = torch.tensor([1] * 191 + [0] * 1151)
        splits = stratified_split(1342, y, self.split_seed)
        data = build_graph({'CA': ca_x, 'EOA': eoa_x}, edge_index, edge_attr, 'CA', y, splits)
        self.save_graph(data)


class Phish(HEIGDataset):
    def process(self):
        path = osp.join(RAW_DIR, 'Phish_unbalance')
        ca = pd.read_csv(osp.join(path, 'CA.csv'))
        ca_x = torch.tensor(ca.iloc[:, 1:].values).to(torch.float)

        labeled = pd.read_csv(osp.join(path, 'EOA_labeled.csv'))['name'].tolist()
        unlabeled = pd.read_csv(osp.join(path, 'EOA_unlabeled.csv'))['name'].tolist()
        eoa_all = pd.read_csv(osp.join(RAW_DIR, 'node_hete_EOA.csv'))
        eoa_phish = eoa_all[eoa_all['Address'].isin(labeled[:1207])].drop_duplicates()
        eoa_normal = eoa_all[eoa_all['Address'].isin(labeled[1207:])]
        eoa_unlabeled = eoa_all[eoa_all['Address'].isin(unlabeled)]
        eoa = drop_inactive(pd.concat([eoa_phish, eoa_normal], axis=0))
        eoa = pd.concat([eoa, eoa_unlabeled], axis=0)
        eoa_x = torch.tensor(eoa.iloc[:, 1:].values).to(torch.float)

        maps = {
            'CA': {name: i for i, name in enumerate(ca['Address'])},
            'EOA': {name: i for i, name in enumerate(eoa['Address'])},
        }
        edge_index, edge_attr = load_edges(path, maps)

        y = torch.tensor([1] * 1206 + [0] * 1557)
        splits = stratified_split(1206 + 1557, y, self.split_seed)
        data = build_graph({'CA': ca_x, 'EOA': eoa_x}, edge_index, edge_attr, 'EOA', y, splits)
        self.save_graph(data)


def load_task_graph(task, split_seed=14):
    cls = {'Ponzi': Ponzi, 'Phish': Phish}[task]
    return cls(osp.join(BASE_DIR, 'data', task), split_seed=split_seed)[0]
