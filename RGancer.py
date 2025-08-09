
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
import random
from torch_sparse import SparseTensor, matmul

class GraphConvSparse(nn.Module):
    def __init__(self, input_dim, output_dim, num_views, n, device, activation=None):
        super(GraphConvSparse, self).__init__()
        self.device = device
        self.weight = glorot_init(input_dim, output_dim)
        self.ortho_weight = torch.zeros_like(self.weight)
        self.activation = activation
        self.num_views = num_views


        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)


    def forward(self, inputs, edge_index, edge_weight):
        N, H = inputs.shape[0], inputs.shape[1]
        row, col = edge_index
        value = torch.nan_to_num(edge_weight, nan=0.0, posinf=0.0, neginf=0.0)
        adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N)).to(self.device)
        output = matmul(adj, inputs)
        if self.activation==None:
            return output
        else:
            return self.activation(output)


def glorot_init(input_dim, output_dim):
    init_range = np.sqrt(6.0/(input_dim + output_dim))
    initial = torch.rand(input_dim, output_dim)*2*init_range - init_range
    return nn.Parameter(initial)

class IntraDiffCov(nn.Module):
    def __init__(self, view, lns, args):
        super(IntraDiffCov, self).__init__()
        self.views = view
        self.lns = lns
        self.device = args.device
        self.dropout = args.dropout

    def forward(self, latent_feature, adj_list, i):
        # feature transformation
        intra_view = []
        for v in range(self.views):
            adj_f = adj_list[v].coalesce()
            row = (adj_f.indices())[0].long()
            col = (adj_f.indices())[1].long()
            edge_index = torch.stack([row, col])
            edge_weight = adj_f.values()
            N, H = latent_feature[v,:,:].shape[0], latent_feature[v,:,:].shape[1]
            row, col = edge_index
            value = torch.nan_to_num(edge_weight, nan=0.0, posinf=0.0, neginf=0.0)
            adj = SparseTensor(row=col, col=row, value=value, sparse_sizes=(N, N)).to(self.device)
            output = matmul(adj, latent_feature[v,:,:])
            hidden_v = F.relu(output)
            # if self.use_ln:
            hidden_v = self.lns[v][i + 1](hidden_v)
            hidden_v = F.dropout(hidden_v, self.dropout, training=self.training)
            intra_view.append(hidden_v)
        intra_view = torch.stack(intra_view, dim=0)
        return intra_view

class InterDiffCov(nn.Module):
    def __init__(self, args):
        super(InterDiffCov, self).__init__()
        self.args = args

    def forward(self, latent_feature, share_adj, i):
        Z_new = torch.einsum('vu,uid->vid', share_adj, latent_feature)
        hidden_share = F.relu(Z_new)
        hidden_share = F.dropout(hidden_share, self.args.dropout, training=self.training)
        return hidden_share


class RGancer(nn.Module):
    def __init__(self, args, num_features, num_views, num_class):
        super(RGancer, self).__init__()
        self.hidden_dims = [args.hdim]
        self.dropout = args.dropout
        self.device = args.device
        self.args = args
        self.layers = int(args.layers)
        self.num_views = num_views
        self.num_class = num_class

        self.Intraconvs = nn.ModuleList()
        self.Intercovs = nn.ModuleList()
        self.fcs = nn.ModuleList()
        self.lns = nn.ModuleList()
        for v in range(self.num_views):
            self.fcs.append(nn.Linear(num_features[v], self.hidden_dims[0] // 2))
            layer_norms = nn.ModuleList()
            layer_norms.append(nn.LayerNorm(self.hidden_dims[0] // 2))
            for i in range(self.layers):
                layer_norms.append(nn.LayerNorm(self.hidden_dims[0] // 2))
            self.lns.append(layer_norms)
        self.fcs.append(nn.Linear(self.hidden_dims[0] // 2, num_class))
        for i in range(self.layers):
            self.Intraconvs.append(IntraDiffCov(self.num_views, self.lns, args))
            self.Intercovs.append(InterDiffCov(self.args))
        self.layer_norm_first = True
        self.use_ln = True

    def forward(self, feature_list, adj_list, combined_weights, share_adj):
        hidden_v = []
        for v in range(self.num_views):
            feature_list[v].requires_grad_(True)
            input = self.fcs[v](feature_list[v])
            if self.layer_norm_first:
                input = self.lns[v][0](input)
            hidden_v.append(input)
        x = torch.stack(hidden_v, dim=0)
        x_latent = x.clone()
        V, N, D = x_latent.shape
        for i in range(self.layers):
            Intra = self.Intraconvs[i](x_latent, adj_list, i)
            Inter = self.Intercovs[i](x_latent, share_adj, i)
            x_latent = self.args.alpha * Intra + (1 - self.args.alpha) * Inter
            x_latent = self.args.beta * x + (1 - self.args.beta) * x_latent
        W_expand = combined_weights.view(V, 1, 1)
        Z_weighted = x_latent * W_expand
        output = torch.sum(Z_weighted, dim=0)
        output = self.fcs[-1](output)
        return output


    def forward_energy(self, feature_list, adj_list, v, flag):
        if flag == 'adjust':
            feature_list.requires_grad_(True)
            input = self.fcs[v](feature_list)
            if self.layer_norm_first:
                input = self.lns[v][0](input)
            hidden = input.clone()
            adj_f = adj_list.coalesce()
            for i in range(self.args.layers):
                hidden = torch.sparse.mm(adj_f, hidden)
                hidden = F.relu(hidden)
                hidden = self.lns[v][i + 1](hidden)
                hidden = F.dropout(hidden, self.dropout, training=self.training)
                hidden = self.args.beta * input + (1 - self.args.beta) * hidden
            output = self.fcs[-1](hidden) + 1e-8
            p = output.logsumexp(dim=1)
            return p
        else:
            client_energies = []
            for i in range(self.num_views):
                feature_list[i].requires_grad_(True)
                input = self.fcs[i](feature_list[i])
                if self.layer_norm_first:
                    input = self.lns[i][0](input)
                hidden = input.clone()
                adj_f = adj_list[i].coalesce()
                for l in range(self.args.layers):
                    hidden = torch.sparse.mm(adj_f, hidden)
                    hidden = F.relu(hidden)
                    hidden = self.lns[v][l + 1](hidden)
                    hidden = F.dropout(hidden, self.dropout, training=self.training)
                    hidden = self.args.beta * input + (1 - self.args.beta) * hidden
                output = self.fcs[-1](hidden) + 1e-8
                client_energies.append(output.logsumexp(dim=1))
            return client_energies

    def adjust_bn_layers(self, feature_list, adj_list, args, agu_adj_sparse):
        for v in range(self.num_views):
            num_nodes = feature_list[v].size(0)
            bn_params = list(self.lns[v].parameters())
            optimizer_ = torch.optim.Adam(bn_params, lr=args.lr, weight_decay=args.weight_decay)
            self.train()
            optimizer_.zero_grad()
            p_data = self.forward_energy(feature_list[v], adj_list[v], v, 'adjust')
            shuf_feats = feature_list[v][:, torch.randperm(feature_list[v].size(1))]  # shuffle features
            p_neigh = self.forward_energy(shuf_feats, agu_adj_sparse[v], v, 'adjust')
            energy = p_data - p_neigh / p_data
            feature_list[v].requires_grad_(True)
            energy_grad = torch.autograd.grad(energy.sum(), feature_list[v], create_graph=True)[0]
            energy_grad_inner = torch.sum(energy_grad ** 2)
            energy_squared_sum = torch.sum(energy ** 2)
            neigh_loss = 1 / num_nodes * (energy_grad_inner + 1 / 2 * energy_squared_sum)
            neigh_loss.backward()
            optimizer_.step()

    def thred_proj(self, theta):
        theta_sigmoid = torch.sigmoid(theta)
        theta_sigmoid_mat = theta_sigmoid.repeat(1, theta_sigmoid.shape[0])
        theta_sigmoid_triu = torch.triu(theta_sigmoid_mat)
        theta_sigmoid_diag = torch.diag(theta_sigmoid_triu.diag())
        theta_sigmoid_tri = theta_sigmoid_triu + theta_sigmoid_triu.t() - theta_sigmoid_diag
        return theta_sigmoid_tri
