import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import l1_normalize

REL_ORDER = {
    'CA': [('CA', 'call', 'CA'), ('CA', 'trans', 'CA'), ('CA', 'trans', 'EOA')],
    'EOA': [('EOA', 'call', 'CA'), ('EOA', 'trans', 'CA'), ('EOA', 'trans', 'EOA')],
}


class ICVAE(nn.Module):
    def __init__(self, encoder_layer_sizes, latent_size, decoder_layer_sizes, edge_type_size,
                 conditional=True, conditional_size=0):
        super().__init__()
        assert conditional_size > 0
        self.latent_size = latent_size
        self.encoder = Encoder(list(encoder_layer_sizes), latent_size, conditional_size, len(edge_type_size))
        self.decoder = Decoder(list(decoder_layer_sizes), latent_size, conditional_size, len(edge_type_size))

    def forward(self, x, c, edge_type):
        means, log_var = self.encoder(x, c, edge_type)
        z = self.reparameterize(means, log_var)
        recon_x = self.decoder(z, c, edge_type)
        return recon_x, means, log_var, z

    def reparameterize(self, means, log_var):
        std = torch.exp(0.5 * log_var)
        return means + torch.randn_like(std) * std

    def inference(self, z, c, edge_type):
        return self.decoder(z, c, edge_type)


class Encoder(nn.Module):
    def __init__(self, layer_sizes, latent_size, conditional_size, num_edge_types):
        super().__init__()
        layer_sizes[0] += conditional_size + num_edge_types
        self.MLP = nn.Sequential()
        for i, (in_size, _) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.MLP.add_module(name=f'L{i}', module=nn.Linear(in_size, 32))
            self.MLP.add_module(name=f'L2{i}', module=nn.Linear(32, 64))
            self.MLP.add_module(name=f'A{i}', module=nn.Tanh())
        self.linear_means = nn.Linear(layer_sizes[-1], latent_size)
        self.linear_log_var = nn.Linear(layer_sizes[-1], latent_size)

    def forward(self, x, c, edge_type):
        h = self.MLP(torch.cat((x, c, edge_type), dim=-1))
        return self.linear_means(h), self.linear_log_var(h)


class Decoder(nn.Module):
    def __init__(self, layer_sizes, latent_size, conditional_size, num_edge_types):
        super().__init__()
        layer_sizes[0] = latent_size + conditional_size + num_edge_types
        self.MLP = nn.Sequential()
        for i, (in_size, out_size) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            self.MLP.add_module(name=f'L{i}', module=nn.Linear(in_size, 32))
            self.MLP.add_module(name=f'A{i}', module=nn.Tanh())
            self.MLP.add_module(name=f'L_out{i}', module=nn.Linear(32, out_size))

    def forward(self, z, c, edge_type):
        return torch.sigmoid(self.MLP(torch.cat((z, c, edge_type), dim=-1)))


def build_icvae(in_dim, edge_types, latent_size=50):
    return ICVAE(encoder_layer_sizes=[in_dim, 64], latent_size=latent_size,
                 decoder_layer_sizes=[64, in_dim], edge_type_size=list(edge_types),
                 conditional_size=in_dim)


def icvae_loss(recon_x, x, mean, log_var):
    bce = F.binary_cross_entropy(recon_x, torch.sigmoid(x), reduction='sum')
    kld = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())
    return (bce + kld) / x.size(0), bce / x.size(0), kld / x.size(0)


def load_icvae(path, in_dim, edge_types, latent_size, device):
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, nn.Module):
        model = obj
    else:
        model = build_icvae(in_dim, edge_types, latent_size)
        model.load_state_dict(obj)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class ViewGenerator:
    def __init__(self, edge_types, K, mode, icvae=None):
        assert mode in ('icvae', 'copy')
        self.K = K
        self.mode = mode
        self.icvae = icvae
        self.num_rel = len(edge_types)
        self.rel_index = {nt: [list(edge_types).index(r) for r in rels] for nt, rels in REL_ORDER.items()}

    @torch.no_grad()
    def __call__(self, x_dict):
        views = {}
        for nt, x in x_dict.items():
            n = x.size(0)
            draws = []
            for _ in range(self.K):
                per_rel = []
                for r in self.rel_index[nt]:
                    if self.mode == 'icvae':
                        e = torch.zeros(n, self.num_rel, device=x.device)
                        e[:, r] = 1.0
                        z = torch.randn(n, self.icvae.latent_size, device=x.device)
                        x_gen = self.icvae.inference(z, x, e)
                    else:
                        x_gen = x
                    per_rel.append(l1_normalize(x_gen))
                per_rel.append(x)
                draws.append(torch.stack(per_rel, dim=0))
            views[nt] = torch.stack(draws, dim=0)
        return views
