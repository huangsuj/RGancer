
from texttable import Texttable
from sklearn import metrics
import torch.nn as nn
import torch.nn.functional as F
import os
import pdb
import time
import random
import torch
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
# from torch.sparse import coalesce
import math
import scipy.sparse as ss
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def tab_printer(args):
    args = vars(args)
    keys = sorted(args.keys())
    t = Texttable()
    t.add_rows([["Parameter", "Value"]] + [[k.replace("_", " ").capitalize(), args[k]] for k in keys])
    print(t.draw())

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_evaluation_results(labels_true, labels_pred):
    ACC = metrics.accuracy_score(labels_true, labels_pred)
    P = metrics.precision_score(labels_true, labels_pred, average='macro')
    R = metrics.recall_score(labels_true, labels_pred, average='macro')
    F1_ma = metrics.f1_score(labels_true, labels_pred, average='macro')
    F1_mi = metrics.f1_score(labels_true, labels_pred, average='micro')

    return ACC, P, R, F1_ma, F1_mi

def accuracy(output, labels):
    """Return accuracy of output compared to labels.
    Parameters
    ----------
    output : torch.Tensor
        output from model
    labels : torch.Tensor or numpy.array
        node labels
    Returns
    -------
    float
        accuracy
    """
    if not hasattr(labels, '__len__'):
        labels = [labels]
    if type(labels) is not torch.Tensor:
        labels = torch.LongTensor(labels)
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def aug_random_edge(nb_nodes, edge_index, perturb_percent=0.2, drop_edge=True, add_edge=True, self_loop=True,
                     use_avg_deg=True, seed=None):
    if seed is not None:
        set_random_seed(seed)

    total_edges = edge_index.shape[1]
    avg_degree = int(total_edges / nb_nodes)

    edge_dict = {}
    for i in range(nb_nodes):
        edge_dict[i] = set()

    for edge in edge_index:
        i, j = edge[0], edge[1]
        i = i.item()
        j = j.item()
        edge_dict[i].add(j)
        edge_dict[j].add(i)

    if drop_edge:
        for i in range(nb_nodes):
            d = len(edge_dict[i])
            if use_avg_deg:
                num_edge_to_drop = avg_degree
            else:
                num_edge_to_drop = int(d * perturb_percent)  ##

            node_list = list(edge_dict[i])
            num_edge_to_drop = min(num_edge_to_drop, d)
            sampled_nodes = random.sample(node_list, num_edge_to_drop)

            for j in sampled_nodes:
                edge_dict[i].discard(j)
                edge_dict[j].discard(i)

    node_list = [i for i in range(nb_nodes)]
    add_list = []
    for i in range(nb_nodes):
        if use_avg_deg:
            num_edge_to_add = avg_degree
        else:
            d = len(edge_dict[i])
            num_edge_to_add = int(d * perturb_percent)

        sampled_nodes = random.sample(node_list, num_edge_to_add)
        for j in sampled_nodes:
            add_list.append((i, j))

    if add_edge:
        for edge in add_list:
            u = edge[0]
            v = edge[1]
            edge_dict[u].add(v)
            edge_dict[v].add(u)

    if self_loop:
        for i in range(nb_nodes):
            edge_dict[i].add(i)

    updated_edges = set()
    for i in range(nb_nodes):
        for j in edge_dict[i]:
            updated_edges.add((i, j))
            updated_edges.add((j, i))

    row = []
    col = []
    for edge in updated_edges:
        u = edge[0]
        v = edge[1]
        row.append(u)
        col.append(v)

    aug_edge_index = [row, col]
    aug_edge_index = torch.tensor(aug_edge_index)

    return aug_edge_index

def construct_agu_adj(feature, data_edge_index, device, args):
    set_random_seed(args.seed)

    clean_edge_index = data_edge_index.to(device)
    num_nodes = feature.size(0)
    ### _aug_random_edge: 处理（增、删边）训练集的图，产生增广图
    aug_clean_edge_index = aug_random_edge(num_nodes, clean_edge_index, perturb_percent=0.2,
                                            drop_edge=True, add_edge=True, self_loop=True, use_avg_deg=True,seed=args.seed)
    aug_clean_edge_index = aug_clean_edge_index.to(device)
    ### 增广图边权为1
    aug_clean_edge_weights = torch.ones(aug_clean_edge_index.size(1), dtype=torch.float, device=device)
    adj_sparse = torch.sparse_coo_tensor(
        indices=aug_clean_edge_index,
        values=aug_clean_edge_weights,
        size=(num_nodes, num_nodes)
    )

    return adj_sparse


class DifferentiableAdjMask(nn.Module):
    def __init__(self, device, temperature=0.1):
        super(DifferentiableAdjMask, self).__init__()
        self.temperature = temperature
        self.kernel = torch.tensor([1.0, 1.0, 1.0], device=device).view(1, 1, 3) / 3

    def forward(self, A, T, D, M):
        edge_indices = A.indices()
        edge_rows, edge_cols = edge_indices
        N = A.size(0)

        sorted_idx = torch.argsort(T, descending=True, stable=True)
        sorted_edges = torch.stack([edge_rows[sorted_idx], edge_cols[sorted_idx]], dim=0)
        sorted_T = T[sorted_idx]  #

        mask_high = (D >= D.mean()) & (M >= M.mean()) & (T >= T.mean())
        High_l = torch.nonzero(mask_high, as_tuple=False).view(-1)

        mask = torch.isin(sorted_idx, High_l)
        cumulative_counts = torch.cumsum(mask.long(), dim=0)

        mu_k = cumulative_counts / (High_l.numel() + 1e-8)

        total_edges = sorted_T.numel()
        self_loop_ratio = N / total_edges
        adjustment = int(total_edges * self_loop_ratio)
        non_self_T = sorted_T[:total_edges - adjustment]
        mu_k = mu_k[:total_edges - adjustment]
        T_smooth = (torch.cat([non_self_T[:1], non_self_T[:-1]]) + non_self_T + torch.cat(
            [non_self_T[1:], non_self_T[-1:]])) / 3

        T_ratios = T_smooth[:-1] / (T_smooth[1:] + 1e-8)
        T_ratios = torch.cat([T_ratios, torch.ones(1, device=T_smooth.device)])
        TGap = mu_k * T_ratios

        search_ratio = 0.5
        search_range = max(1, int(TGap.numel() * search_ratio))
        L = torch.argmax(TGap[:search_range]).item()

        delete_num = L
        delete_edges = sorted_edges[:, :delete_num]

        original_linear = edge_rows * N + edge_cols
        delete_linear = delete_edges[0] * N + delete_edges[1]
        retain_mask = ~torch.isin(original_linear, delete_linear)
        retain_indices = edge_indices[:, retain_mask]
        retain_values = A.values()[retain_mask]
        A_new = torch.sparse_coo_tensor(retain_indices, retain_values, size=A.size())

        return A_new


def Rewire_adj_matrix(A, feature, energy, args):
    x = feature.detach()

    adj = A.coalesce()

    edge_idx = adj.indices()
    node_i, node_j = edge_idx[0], edge_idx[1]
    D = torch.norm(x[node_i] - x[node_j], p=2, dim=1)
    M = energy[node_i] * energy[node_j]
    T = D * M

    masker = DifferentiableAdjMask(args.device)
    A_rewired = masker(adj, T, D, M)

    return A_rewired



