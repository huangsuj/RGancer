
import warnings
from tqdm import tqdm
from args import parameter_parser
from utils import *
from Dataloader_omics import load_omics_data
import configparser
import random
from RGancer import RGancer
from aggregators.aggregation import fed_EnergyBelief
import numpy as np
import wandb
import torch.nn.functional as F
import copy
from copy import deepcopy
import torch


def train_start(feature_list, adj_list, idx_labeled, idx_unlabeled, args, labels, model, optimizer, combined_weights, share_adj):
    loss_function1 = torch.nn.NLLLoss()
    model.train()
    output = model(feature_list, adj_list, combined_weights, share_adj)
    output_softmax = F.log_softmax(output, dim=1)
    Loss = loss_function1(output_softmax[idx_labeled], labels[idx_labeled])
    optimizer.zero_grad()
    Loss.backward()
    optimizer.step()

    pred_labels = torch.argmax(output, 1).data.cpu().numpy()
    Train_ACC, _, _, F1_ma, F1_mi = get_evaluation_results(
        labels.cpu().detach().numpy()[idx_labeled],
        pred_labels[idx_labeled])

    with torch.no_grad():
        model.eval()
        output_nonsoft = model(feature_list, adj_list, combined_weights, share_adj)
        pred_labels = torch.argmax(output_nonsoft, 1).cpu().detach().numpy()
        Test_ACC, _, _, Test_F1_ma, F1_mi = get_evaluation_results(
            labels.cpu().detach().numpy()[idx_unlabeled],
            pred_labels[idx_unlabeled])

    return Loss.item(), Test_ACC, Test_F1_ma, Train_ACC, output_nonsoft

if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    conf = configparser.ConfigParser()
    args = parameter_parser()

    if args.fix_seed:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    Multi_omics = ['LGG']
    args.path_omics = './data/'
    for index, item in enumerate(Multi_omics):
        args.dataset = item
        print('--------------Multi-omics Datasets: {}--------------------'.format(args.dataset))

        conf = configparser.ConfigParser()
        config_path = './config_demo_multi' + '.ini'
        conf.read(config_path)
        args.num_epoch = int(conf.getfloat(args.dataset, 'epoch'))
        args.hdim = int(conf.getfloat(args.dataset, 'hdim'))
        args.lr = conf.getfloat(args.dataset, 'lr')
        args.layers = int(conf.getfloat(args.dataset, 'layers'))
        args.weight_decay = conf.getfloat(args.dataset, 'weight_decay')
        args.dropout = conf.getfloat(args.dataset, 'dropout')
        args.alpha = conf.getfloat(args.dataset, 'alpha')
        args.beta = conf.getfloat(args.dataset, 'beta')

        tab_printer(args)
        acc_test_all = []
        F1_ma_test_all = []
        F1_mi_test_all = []
        for r in range(args.n_repeated):
            args.device = 'cuda:0'
            adj_list_without_loop, adj_list_ori, fea_list, labels, idx_labeled, idx_unlabeled = load_omics_data(args)
            #### 构建增广图
            data_edge_index_list = []
            data_edge_weight_list = []
            agu_adj_sparse_list = []
            candidates_list = []
            for i in range(len(adj_list_without_loop)):
                adj = adj_list_without_loop[i].coalesce()
                edge_indices = adj.indices()
                data_edge_index = edge_indices.to(torch.long).contiguous()
                agu_adj_sparse_list.append(construct_agu_adj(fea_list[i], data_edge_index, args.device, args))

            n = fea_list[0].shape[0]
            print("#########Number of Nodes:", n)
            args.num_nodes = n
            num_classes = len(np.unique(labels))
            num_view = len(adj_list_ori)
            labels = labels.to(args.device)

            input_dims = []
            for i in range(num_view):
                input_dims.append(fea_list[i].shape[1])
            test_model = RGancer(args, input_dims, num_view, num_classes).to(args.device)
            optimizer = torch.optim.Adam(test_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            with torch.no_grad():
                client_energies = test_model.forward_energy(fea_list, adj_list_ori, 0, 'all')

            adj_list = adj_list_ori.copy()
            with tqdm(total=args.num_epoch, desc="Training") as pbar:
                for epoch in range(args.num_epoch):
                    combined_weights, share_adj = fed_EnergyBelief(num_view, client_energies, args, adj_list)
                    loss, Test_ACC, F1, Train_ACC, _ = \
                        train_start(fea_list, adj_list, idx_labeled, idx_unlabeled, args, labels, test_model, optimizer, combined_weights, share_adj)

                    if args.is_energy:
                        for k in range(args.energy_epochs):
                            test_model.adjust_bn_layers(fea_list, adj_list, args, agu_adj_sparse_list)
                        loss, Test_ACC, F1, Train_ACC, rep = \
                            train_start(fea_list, adj_list, idx_labeled, idx_unlabeled, args, labels, test_model, optimizer, combined_weights, share_adj)

                        with torch.no_grad():
                            client_energies = test_model.forward_energy(fea_list, adj_list, 0, 'all')

                        if args.flag == 'continue':
                            with torch.autograd.set_detect_anomaly(True):
                                for i in range(len(adj_list)):
                                    rewire_adj = Rewire_adj_matrix(adj_list_ori[i], rep, client_energies[i], args)
                                    adj_list[i] = rewire_adj.detach().clone().requires_grad_(False)
                    pbar.set_postfix({
                        "Epoch": epoch + 1,
                        'Loss_train': '{:.4f}'.format(np.mean(loss)),
                        'Train_ACC': '{:.2f}'.format(Train_ACC * 100),
                    })
                    pbar.update(1)

            acc_test_all.append(Test_ACC)
            F1_ma_test_all.append(F1)
        print("-----------------------")
        print("ACC: {:.2f} ({:.2f})".format(np.mean(acc_test_all) * 100, np.std(acc_test_all) * 100))
        print("F1_macro : {:.2f} ({:.2f})".format(np.mean(F1_ma_test_all) * 100, np.std(F1_ma_test_all) * 100))
        print("-----------------------")