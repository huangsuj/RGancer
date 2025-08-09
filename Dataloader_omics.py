
import random
import torch
import numpy as np
from args import parameter_parser
import scipy.sparse as ss
import scipy.io as sio
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
import time
import os

def load_omics_data(args):
    data = sio.loadmat(args.path_omics + '/'+ args.dataset + '/'+ args.dataset + '.mat')
    num_view = len(data['X'][0])
    fea_list = []
    adj_list = []
    adj_list_without_loop = []
    dimension = []
    for i in range(num_view):
        feature = data['X'][0][i]
        feature = np.array(feature)
        feature = np.squeeze(feature)
        feature = normalize(feature)
        if ss.isspmatrix(feature):
            feature = feature.todense()

        direction_judge = './adj_matrix/' + args.dataset + '/' + 'v' + str(i) + '/' + str(args.knns) + '_adj.npz'
        if os.path.exists(direction_judge):
            print("Loading laplacian matrix from " + str(i) + "th view of " + args.dataset)
            sp_mat = ss.load_npz(direction_judge).tocoo()
            row = torch.from_numpy(sp_mat.row).long().to(args.device)
            col = torch.from_numpy(sp_mat.col).long().to(args.device)
            values = torch.from_numpy(sp_mat.data).float().to(args.device)
            indices = torch.stack([row, col], dim=0)
            N = sp_mat.shape[0]  #
            adj_sparse = torch.sparse_coo_tensor(
                indices,
                values,
                size=(N, N),
                device=args.device
            ).coalesce()
        else:
            print("Constructing the adjacency matrix of " + 'v' + str(i) + args.dataset)
            adj_s = construct_adjacency_matrix(feature, args.knns)
            adj_s = ss.coo_matrix(adj_s)
            adj_s = adj_s + adj_s.T.multiply(adj_s.T > adj_s) - adj_s.multiply(adj_s.T > adj_s)
            adj = adj_s.tocoo()
            row = torch.from_numpy(adj.row).long().to(args.device)  # shape=(nnz,)
            col = torch.from_numpy(adj.col).long().to(args.device)  # shape=(nnz,)
            values = torch.from_numpy(adj.data).float().to(args.device)  # shape=(nnz,)
            indices = torch.vstack([row, col])  # shape=(2, nnz)
            N = adj.shape[0]
            adj_sparse = torch.sparse_coo_tensor(
                indices,  # (2, nnz)
                values,  # (nnz,)
                torch.Size([N, N]),
                device=args.device
            ).coalesce()
            save_dir = os.path.join(
                './adj_matrix',
                args.dataset,
                f'v{i}'
            )
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f'{args.knns}_adj.npz')
            print(f"Saving adjacency matrix to {save_path} ...")

            cpu_sparse = adj_sparse.coalesce().cpu()
            idx = cpu_sparse.indices().numpy()  # shape=(2, nnz)
            vals = cpu_sparse.values().numpy()  # shape=(nnz,)
            sp_to_save = ss.coo_matrix(
                (vals, (idx[0, :], idx[1, :])),
                shape=(N, N)
            )
            ss.save_npz(save_path, sp_to_save)
        adj_list.append(adj_sparse)
        indices = adj_sparse.coalesce().indices()
        values = adj_sparse.coalesce().values()
        mask = indices[0] != indices[1]
        A_without_self_loop = torch.sparse_coo_tensor(
            indices[:, mask],
            values[mask],
            adj_sparse.shape
        ).coalesce().to(args.device)
        adj_list_without_loop.append(A_without_self_loop)

        feature = torch.from_numpy(feature).float().to(args.device)
        fea_list.append(feature)
        dimension.append(feature.shape[1])
        del feature

    Y = np.array(data['Y']).flatten()
    Y = Y - min(set(Y))

    from scipy.io import loadmat
    base = './split/'
    train_idx = torch.from_numpy(loadmat(os.path.join(base, 'train_idx.mat'))['train_idx'].squeeze()).long()
    test_idx = torch.from_numpy(loadmat(os.path.join(base, 'test_idx.mat'))['test_idx'].squeeze()).long()

    Y = torch.from_numpy(Y).long()
    return adj_list_without_loop, adj_list, fea_list,  Y, train_idx, test_idx

`

def construct_adjacency_matrix(features, k_nearest_neighobrs):
    start_time = time.time()
    nbrs = NearestNeighbors(n_neighbors=k_nearest_neighobrs + 1, algorithm='ball_tree').fit(features)
    adj_construct = nbrs.kneighbors_graph(features)  # <class 'scipy.sparse.csr.csr_matrix'>
    adj = ss.coo_matrix(adj_construct)
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

    print("The construction of Laplacian matrix is finished!")
    print("The time cost of construction: ", time.time() - start_time)
    adj = ss.coo_matrix(adj)
    return adj
