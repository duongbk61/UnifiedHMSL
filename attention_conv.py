from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import EdgeType, Metadata, NodeType


class TypeAwareConv(MessagePassing):
    def __init__(self, in_channels: int, out_channels: int, metadata: Metadata):
        super().__init__(aggr='add', node_dim=0)
        self.out_channels = out_channels
        self.v_lin = nn.ModuleDict()
        self.a_lin = nn.ModuleDict()
        self.skip = nn.ParameterDict()
        for node_type in metadata[0]:
            self.v_lin[node_type] = nn.Linear(in_channels, out_channels)
            self.a_lin[node_type] = nn.Linear(in_channels + out_channels, out_channels)
            self.skip[node_type] = Parameter(torch.ones(1))

    def forward(self, x_dict: Dict[NodeType, Tensor], edge_index_dict: Dict[EdgeType, Tensor]) -> Dict[NodeType, Tensor]:
        v_dict = {nt: self.v_lin[nt](x) for nt, x in x_dict.items()}
        messages = {nt: [] for nt in x_dict}
        for (src, _, dst), edge_index in edge_index_dict.items():
            if src not in v_dict or dst not in v_dict:
                continue
            size = (v_dict[src].size(0), v_dict[dst].size(0))
            messages[dst].append(self.propagate(edge_index, x=(v_dict[src], v_dict[dst]), size=size))
        out_dict = {}
        for nt, x in x_dict.items():
            if messages[nt]:
                m = torch.stack(messages[nt], dim=0).sum(dim=0)
            else:
                m = torch.zeros(x.size(0), self.out_channels, device=x.device, dtype=x.dtype)
            out_dict[nt] = self.a_lin[nt](torch.tanh(torch.cat([x, m], dim=-1)))
        return out_dict

    def message(self, x_j: Tensor) -> Tensor:
        return x_j

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.out_channels})'
