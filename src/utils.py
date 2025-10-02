from copy import deepcopy

import networkx as nx
import numpy as np
import pandas as pd
import random

from torch_geometric.data import Data
import matplotlib.pyplot as plt
# from scipy import interp
from sklearn.decomposition import PCA
import random
from collections import defaultdict
from community import community_louvain
import torch
# from mamba_ssm import Mamba

import math
from typing import Any
import torch
from torch import Tensor
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# device = torch.device('cpu')


def decrease_to_max_value(x, max_value):
    x[x > max_value] = max_value
    return x


# construct association matrix
def constructNet(association_matrix):
    n, m = association_matrix.shape
    drug_matrix = torch.zeros((n, n), dtype=torch.int8)
    meta_matrix = torch.zeros((m, m), dtype=torch.int8)
    mat1 = torch.cat((drug_matrix, association_matrix), dim=1)
    mat2 = torch.cat((association_matrix.t(), meta_matrix), dim=1)
    adj_0 = torch.cat((mat1, mat2), dim=0)
    return adj_0

#############################motif选择##################################
# 整合metabolite、disease特征到md_adj（邻接矩阵）中
def generate_combined_adj(adj, mm, dd, T):
    # T is the threshold for similarity matrices
    nm = mm.shape[0]
    nd = dd.shape[0]
    md_adj = np.zeros((nm+nd, nm+nd))
    for i in range(adj.shape[0]):  # i for miRNA (0-494)
        for j in range(adj.shape[1]):  # j for disease 495+(0-382)
            if adj[i][j] > 0:
                md_adj[i][j + nm] = 1
                md_adj[j + nm][i] = 1

    for i in range(nm):
        for j in range(nm):
            if mm[i][j] >= T:
                md_adj[i][j] = 1
                md_adj[j][i] = 1
    for i in range(nd):
        for j in range(nd):
            if dd[i][j] >= T:
                md_adj[i + nm][j + nm] = 1
                md_adj[i + nm][j + nm] = 1

    # drop self_loop:
    for i in range(nm+nd):
        md_adj[i][i] = 0
    np.savetxt(f'D:\Project\MGF\data\independent_data\md_adj_{T}.txt', md_adj, fmt='%.6f')
    return torch.FloatTensor(md_adj)

# 在邻域采样的实例存储在矩阵中，shape(k, i, j) k是采样的个数，i是目标节点index，j是实例节点的index
def fill_k_neighbors(entity_list, node_i, k_neighbors):
    for _k in range(len(entity_list)):
        for j in entity_list[_k]:
            k_neighbors[_k, node_i, j] = 1

# 采样k个实例
def sample_k_entities(k, entity_list, node_i, k_neighbors):
    if len(entity_list) >= k:
        # sample
        entity_list = random.sample(entity_list, k)
        # fill
        fill_k_neighbors(entity_list, node_i, k_neighbors)
    elif (len(entity_list) > 0) and (len(entity_list) < k):
        origin_list = deepcopy(entity_list)
        for _ in range(k-len(origin_list)):
            entity_list.append(random.choice(origin_list))
        fill_k_neighbors(entity_list, node_i, k_neighbors)

#motif1 m-d-m
def mdm_channel_entities(k, md_adj, mn, dn):
    md_adj = np.array(md_adj)  # tensor transfer to np
    k_neighbors = np.zeros((k, md_adj.shape[0], md_adj.shape[1]))

    for i in range(md_adj.shape[0]):
        i_related_nodes = np.nonzero(md_adj[i])[0]
        i_related_metabolite = [node for node in i_related_nodes if node < mn]
        i_related_disease = [node for node in i_related_nodes if node >= mn]
        i_related_entities = []
        if i < mn:  # i is metabolite node
            for j in i_related_disease:
                for l in [m1 for m1 in np.nonzero(md_adj[j])[0] if m1 < mn]:
                    if l != i:
                        i_related_entities.append((j, l))
        else:               # i is disease node
            for j in range(len(i_related_metabolite) - 1):
                for l in range(j + 1, len(i_related_metabolite)):
                    i_related_entities.append((i_related_metabolite[j], i_related_metabolite[l]))
        sample_k_entities(k, i_related_entities, i, k_neighbors)
    # k_neighbors shape (k, nm+nd, nm+nd)
    md_adj = torch.FloatTensor(md_adj)  # np transfer to tensor
    return torch.FloatTensor(k_neighbors)

#motif2 d-m-d
def dmd_channel_entities(k, md_adj, mn, dn):
    md_adj = np.array(md_adj)  # tensor transfer to np
    k_neighbors = np.zeros((k, md_adj.shape[0], md_adj.shape[1]))

    for i in range(md_adj.shape[0]):
        i_related_nodes = np.nonzero(md_adj[i])[0]
        i_related_metabolite = [node for node in i_related_nodes if node < mn]
        i_related_disease = [node for node in i_related_nodes if node >= mn]
        i_related_entities = []
        if i < mn:  # i is metabolite node
            for j in range(len(i_related_disease) - 1):
                for l in range(j + 1, len(i_related_disease)):
                    i_related_entities.append((i_related_disease[j], i_related_disease[l]))
        else:  # i is disease node
            for j in i_related_metabolite:
                for l in [[d1 for d1 in np.nonzero(md_adj[j])[0] if d1 >= mn]]:
                    if l != i:
                        i_related_entities.append((j, l))
        sample_k_entities(k, i_related_entities, i, k_neighbors)
    # k_neighbors shape (k, nm+nd, nm+nd)
    md_adj = torch.FloatTensor(md_adj)  # np transfer to tensor
    return torch.FloatTensor(k_neighbors)

#motif3
#m-d
#| |
#d-m
def rectangle1_channel_entities(k, md_adj, mn, dn):
    """
    m:d=2:2, rectangle1 为相同类型的节点在对角线 (为HiSCMDA里的mmotif-6，是性能提升的那一类)

    """
    md_adj = np.array(md_adj)  # tensor transfer to np
    k_neighbors = np.zeros((k, md_adj.shape[0], md_adj.shape[1]))

    for i in range(md_adj.shape[0]):
        i_related_nodes = np.nonzero(md_adj[i])[0]
        i_related_metabolite = [node for node in i_related_nodes if node < mn]
        i_related_disease = [node for node in i_related_nodes if node >= mn]
        i_related_entities = []
        if i < mn:  # i is miRNA node
            for d1 in range(len(i_related_disease) - 1):
                for d2 in range(d1 + 1, len(i_related_disease)):
                    d1_related_nodes = [node for node in np.nonzero(md_adj[i_related_disease[d1]])[0] if node < mn]
                    d2_related_nodes = [node for node in np.nonzero(md_adj[i_related_disease[d2]])[0] if node < mn]
                    common_list = list(set(d1_related_nodes).intersection(set(d2_related_nodes)))
                    if len(common_list) > k:
                        common_list = random.sample(common_list, k)
                    for m1 in common_list:
                        if m1 != i:
                            i_related_entities.append((i_related_disease[d1], i_related_disease[d2], m1))
        else:              # i is disease node
            for m1 in range(len(i_related_metabolite) - 1):
                for m2 in range(m1 + 1, len(i_related_metabolite)):
                    m1_related_nodes = [node for node in np.nonzero(md_adj[i_related_metabolite[m1]])[0] if node >= mn]
                    m2_related_nodes = [node for node in np.nonzero(md_adj[i_related_metabolite[m2]])[0] if node >= mn]
                    common_list = list(set(m1_related_nodes).intersection(set(m2_related_nodes)))
                    if len(common_list) > k:
                        common_list = random.sample(common_list, k)
                    for d1 in common_list:
                        if d1 != i:
                            i_related_entities.append((i_related_metabolite[m1], i_related_metabolite[m2], d1))
        sample_k_entities(k, i_related_entities, i, k_neighbors)
    # k_neighbors shape (k, nm+nd, nm+nd)
    md_adj = torch.FloatTensor(md_adj)  # np transfer to tensor
    return torch.FloatTensor(k_neighbors)

#motif4
def mddd_channel_entities(k, md_adj, mn, dn):
    """
    中心节点为m，其他3个关联节点为d
    """
    md_adj = np.array(md_adj)  # tensor transfer to np
    k_neighbors = np.zeros((k, md_adj.shape[0], md_adj.shape[1]))

    for i in range(md_adj.shape[0]):
        i_related_nodes = np.nonzero(md_adj[i])[0]
        i_related_metabolite = [node for node in i_related_nodes if node < mn]
        i_related_disease = [node for node in i_related_nodes if node >= mn]
        i_related_entities = []
        if i < mn:  # i is metabolite node
            # travelling i related 3 diseases noodes
            for d1 in range(len(i_related_disease) - 2):
                for d2 in range(d1 + 1, len(i_related_disease) - 1):
                    for d3 in range(d2 + 1, len(i_related_disease)):
                        i_related_entities.append((i_related_disease[d1], i_related_disease[d2], i_related_disease[d3]))
        else:               # i is disease node
            for m in i_related_metabolite:
                m_related_disease = [node for node in np.nonzero(md_adj[m])[0] if node >= mn]
                for d1 in range(len(m_related_disease) - 1):
                    if m_related_disease[d1] == i:
                        continue
                    for d2 in range(d1 + 1, len(m_related_disease)):
                        if m_related_disease[d2] == i:
                            continue
                        i_related_entities.append((m, m_related_disease[d1], m_related_disease[d2]))
        sample_k_entities(k, i_related_entities, i, k_neighbors)
    # k_neighbors shape (k, nm+nd, nm+nd)
    md_adj = torch.FloatTensor(md_adj)  # np transfer to tensor
    return torch.FloatTensor(k_neighbors)

#motif5
def triangle2disease_channel_entities(k, md_adj, mn, dn):
    md_adj = np.array(md_adj)  # tensor transfer to np
    k_neighbors = np.zeros((k, md_adj.shape[0], md_adj.shape[1]))

    for i in range(md_adj.shape[0]):
        i_related_nodes = np.nonzero(md_adj[i])[0]
        i_related_metabolite = [node for node in i_related_nodes if node < mn]
        i_related_disease = [node for node in i_related_nodes if node >= mn]
        i_related_entities = []
        if i < mn:  # i is metabolite node
            for j in range(len(i_related_disease) - 1):
                for l in range(j + 1, len(i_related_disease)):
                    if md_adj[i_related_disease[j]][i_related_disease[l]] == 1 or md_adj[i_related_disease[l]][i_related_disease[j]] == 1:
                        i_related_entities.append((i_related_disease[j], i_related_disease[l]))
        else:               # i is disease node
            for j in i_related_disease:
                for l in i_related_metabolite:
                    if md_adj[j][l] == 1 or md_adj[l][j] == 1:
                        i_related_entities.append((j, l))
        sample_k_entities(k, i_related_entities, i, k_neighbors)
    # k_neighbors shape (k, nm+nd, nm+nd)
    md_adj = torch.FloatTensor(md_adj)  # np transfer to tensor
    return torch.FloatTensor(k_neighbors)


#community
def community_division(md_adj,mn):
    # 计算度矩阵
    # 转换为NetworkX图
    G = nx.from_numpy_array(md_adj)

    # Louvain社区划分
    partition = community_louvain.best_partition(G, resolution=0.5)
    communities = np.array([partition[node] for node in G.nodes()])

    # 分割代谢物和疾病社区
    meta_clusters = communities[:mn]
    dis_clusters = communities[mn:]
    # ---- 新增功能：按社区分组节点索引 ----
    # 生成代谢物社区字典 {社区ID: [节点索引列表]}
    unique_communities_meta = np.unique(meta_clusters)
    community_dict_meta = {}
    for comm_id in unique_communities_meta:
        node_indices = np.where(meta_clusters == comm_id)[0].tolist()
        community_dict_meta[f"C_M{comm_id}"] = node_indices  # 按公式 C_Dp 格式命名

    # 打印社区分组结果（按公式格式）
    # print("代谢物社区划分结果 C_M = {")
    # for comm_id, indices in community_dict_meta.items():
    #     print(f"  {comm_id}: {indices},")
    # print("}")

    unique_communities_dis = np.unique(dis_clusters)
    community_dict_dis = {}
    for comm_id in unique_communities_dis:
        node_indices = np.where(dis_clusters == comm_id)[0].tolist()
        community_dict_dis[f"C_D{comm_id}"] = node_indices  # 按公式 C_Dp 格式命名

    # 打印社区分组结果（按公式格式）
    # print("疾病社区划分结果 C_D = {")
    # for comm_id, indices in community_dict_dis.items():
    #     print(f"  {comm_id}: {indices},")
    # print("}")

    return community_dict_meta, community_dict_dis, meta_clusters, dis_clusters  # 返回字典供后续分析使用

def build_hypergraph_incidence_matrix(meta_clusters, dis_clusters,original_adj, total_nodes, lambda_weight):
    """
    构建超图关联矩阵
    参数:
        meta_clusters: 代谢物社区标签数组 [m], 值范围 0~q
        dis_clusters: 疾病社区标签数组 [d], 值范围 0~p
    返回:
        H: 超图关联矩阵 [m+d, q+p+2]
    """
    m = len(meta_clusters)
    d = len(dis_clusters)
    q = max(meta_clusters) + 1  # 代谢物社区数
    p = max(dis_clusters) + 1  # 疾病社区数
    H = np.zeros((m + d, q + p))

    # 填充代谢物社区超边
    for i in range(m):
        comm = meta_clusters[i]
        H[i, comm] = 1

    # 填充疾病社区超边（列偏移q）
    for j in range(d):
        comm = dis_clusters[j]
        H[m + j, q + comm] = 1

    W = np.eye(H.shape[1])  # 超边权重矩阵（默认单位矩阵）
    A_hyper = H @ W @ H.T
    np.fill_diagonal(A_hyper, 0)  # 去除自环

    m, d = original_adj.shape  # m=2315, d=265
    expanded_adj = np.zeros((total_nodes, total_nodes))
    print("exp:",type(expanded_adj))
    expanded_adj[:m, m:] = original_adj  # 代谢物-疾病关联
    expanded_adj[m:, :m] = original_adj.T  # 疾病-代谢物关联（对称）
    A_final = expanded_adj + lambda_weight * A_hyper
    # 转换为 PyTorch 张量并移至 GPU
    return torch.tensor(A_final, dtype=torch.float32).to(device)  # 新增此行

#top-k
def build_hetero_semantic_matrix(adj, mm, dd, top_k=50):
    """
    构建异构语义矩阵（显式处理代谢物和疾病节点类型）
    :param adj: 代谢物-疾病关联矩阵 [nm, nd]
    :param mm: 代谢物相似性矩阵 [nm, nm]
    :param dd: 疾病相似性矩阵 [nd, nd]
    :param top_k: 每行保留的Top-K连接数
    :return: 稀疏异构矩阵 [nm+nd, nm+nd]
    """
    device = adj.device  # 继承输入矩阵的设备类型
    nm, nd = adj.shape

    # 初始化全零异构矩阵（显式分块）
    S = torch.zeros((nm + nd, nm + nd), device=device)

    # ---- 同类型连接 ----
    # 代谢物-代谢物（仅相似性，无自环）
    S[:nm, :nm] = mm

    # 疾病-疾病（仅相似性，无自环）
    S[nm:, nm:] = dd

    # ---- 跨类型连接 ----
    # 代谢物->疾病关联（双向对称）
    S[:nm, nm:] = adj  # 代谢物到疾病
    S[nm:, :nm] = adj.T  # 疾病到代谢物

    # 稀疏化处理：每行保留Top-K连接（跨类型+同类型）
    for i in range(nm + nd):
        row = S[i]
        # 获取非零值中前Top-K的索引（防止取到零值）
        non_zero_mask = (row != 0)
        non_zero_values = row[non_zero_mask]
        k = min(top_k, len(non_zero_values))
        if k > 0:
            topk_values, topk_indices = torch.topk(non_zero_values, k=k)
            # 生成原始索引的掩码
            original_indices = non_zero_mask.nonzero()[topk_indices].squeeze()
            mask = torch.zeros_like(row, dtype=torch.bool)
            mask[original_indices] = True
            S[i] = S[i] * mask.float()

    return S


def load_data(seed, n_components,T,flag):
    flag = flag
    # Disease-metabolite association matrix
    Adj = pd.read_csv(f'D:\Project\MGF\data\data{flag}\\association_matrix.csv', header=0)
    count_ones = np.count_nonzero(Adj == 1)
    print(Adj.shape)
    print("元素为1的个数：", count_ones)
    # Disease similarity matrix and its network construction
    with open(f'D:\Project\MGF\data\data{flag}\disease_fused_matrix.txt', 'r') as f:
        Dis_simi = np.array([list(map(float, line.strip().split())) for line in f])
    Dis_adj = np.where(Dis_simi > T, Dis_simi, 0)  # Formula (11) in the paper
    Dis_adj = torch.tensor(Dis_adj).to(device)
    with open(f'D:\Project\MGF\data\data{flag}\metabolite_fused_matrix.txt', 'r') as f:
        Meta_simi = np.array([list(map(float, line.strip().split())) for line in f])
    Meta_adj = np.where(Meta_simi > T, Meta_simi, 0)  # Formula (12) in the paper
    Meta_adj = torch.tensor(Meta_adj).to(device)

    Dis_MESH2vec = pd.read_csv(f'D:\Project\MGF\data\data{flag}\\MeSHHeading2vec.csv', header=0)
    Meta_mol2vec = pd.read_csv(f'D:\Project\MGF\data\data{flag}\\metabolite_mol2vec.csv', header=0)

    # PCA Dimensionality Reduction
    pca = PCA(n_components=n_components)
    PCA_dis_feature = pca.fit_transform(Dis_MESH2vec.values)
    PCA_metabolite_feature = pca.fit_transform(Meta_mol2vec.values)
    Dis_feature = torch.FloatTensor(PCA_dis_feature).to(device)
    Meta_feature = torch.FloatTensor(PCA_metabolite_feature).to(device)
    feature = torch.cat((Dis_feature, Meta_feature), dim=0).to(device)

    # Five-fold division of positive samples
    index_matrix = np.mat(np.where(Adj == 1))
    association_nam = index_matrix.shape[1]
    random_index = index_matrix.T.tolist()
    random.seed(seed)
    random.shuffle(random_index)
    k_folds = 5
    CV_size = int(association_nam / k_folds)
    temp = np.array(random_index[:association_nam - association_nam %
                                  k_folds]).reshape(k_folds, CV_size, -1).tolist()
    temp[k_folds - 1] = temp[k_folds - 1] + \
                        random_index[association_nam - association_nam % k_folds:]
    random_index = temp
    return Adj, Dis_adj, Meta_adj, feature, random_index, k_folds


# def load_data_independent(seed, n_components,T,flag):
#     flag = flag
#     # Disease-metabolite association matrix
#     Adj = pd.read_csv(f'D:\Project\MGF\data\independent_data\\association_matrix.csv', header=0)
#     count_ones = np.count_nonzero(Adj == 1)
#     print(Adj.shape)
#     print("元素为1的个数：", count_ones)
#     # Disease similarity matrix and its network construction
#     with open(f'D:\Project\MGF\data\independent_data\disease_fused_matrix.txt', 'r') as f:
#         Dis_simi = np.array([list(map(float, line.strip().split())) for line in f])
#     Dis_adj = np.where(Dis_simi > T, Dis_simi, 0)  # Formula (11) in the paper
#     Dis_adj = torch.tensor(Dis_adj).to(device)
#     with open(f'D:\Project\MGF\data\independent_data\metabolite_fused_matrix.txt', 'r') as f:
#         Meta_simi = np.array([list(map(float, line.strip().split())) for line in f])
#     Meta_adj = np.where(Meta_simi > T, Meta_simi, 0)  # Formula (12) in the paper
#     Meta_adj = torch.tensor(Meta_adj).to(device)
#
#     Dis_MESH2vec = pd.read_csv(f'D:\Project\MGF\data\independent_data\\MeSHHeading2vec.csv', header=0)
#     Meta_mol2vec = pd.read_csv(f'D:\Project\MGF\data\independent_data\\metabolite_mol2vec.csv', header=0)
#
#     # PCA Dimensionality Reduction
#     pca = PCA(n_components=64)
#
#     PCA_dis_feature = Dis_MESH2vec.values
#     PCA_metabolite_feature = pca.fit_transform(Meta_mol2vec.values)
#     Dis_feature = torch.FloatTensor(PCA_dis_feature).to(device)
#     Meta_feature = torch.FloatTensor(PCA_metabolite_feature).to(device)
#     feature = torch.cat((Dis_feature, Meta_feature), dim=0).to(device)
#
#     # Five-fold division of positive samples
#     index_matrix = np.mat(np.where(Adj == 1))
#     association_nam = index_matrix.shape[1]
#     random_index = index_matrix.T.tolist()
#     random.seed(seed)
#     random.shuffle(random_index)
#     k_folds = 5
#     CV_size = int(association_nam / k_folds)
#     temp = np.array(random_index[:association_nam - association_nam %
#                                   k_folds]).reshape(k_folds, CV_size, -1).tolist()
#     temp[k_folds - 1] = temp[k_folds - 1] + \
#                         random_index[association_nam - association_nam % k_folds:]
#     random_index = temp
#     return Adj, Dis_adj, Meta_adj, feature, random_index, k_folds


def glorot(value: Any):
    if isinstance(value, Tensor):
        stdv = math.sqrt(6.0 / (value.size(-2) + value.size(-1)))
        value.data.uniform_(-stdv, stdv)
    else:
        for v in value.parameters() if hasattr(value, 'parameters') else []:
            glorot(v)
        for v in value.buffers() if hasattr(value, 'buffers') else []:
            glorot(v)


# Constructing positive and negative sample labels
def get_link_labels(pos_edge_index, neg_edge_index):
    num_links = pos_edge_index.size(1) + neg_edge_index.size(1)
    link_labels = torch.zeros(num_links, dtype=torch.float)
    link_labels[:pos_edge_index.size(1)] = 1
    return link_labels


# plot the ROC curve for five-fold cross validation
def plot_auc_curves(fprs, tprs, auc, directory, name):
    mean_fpr = np.linspace(0, 1, 20000)
    tpr = []

    for i in range(len(fprs)):
        tpr.append(np.interp(mean_fpr, fprs[i], tprs[i]))
        tpr[-1][0] = 0.0
        plt.plot(fprs[i], tprs[i], alpha=0.4, linestyle='--', label='Fold %d AUC: %.4f' % (i + 1, auc[i]))

    mean_tpr = np.mean(tpr, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(auc)
    auc_std = np.std(auc)
    plt.plot(mean_fpr, mean_tpr, color='BlueViolet', alpha=0.9, label='Mean AUC: %.4f $\pm$ %.4f' % (mean_auc, auc_std))
    plt.plot([0, 1], [0, 1], linestyle='--', color='black', alpha=0.4)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curve')
    plt.legend(loc='lower right')
    plt.savefig(directory + '/%s.pdf' % name, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()


# plot the PR curve for five-fold cross validation
def plot_prc_curves(precisions, recalls, prc, directory, name):
    mean_recall = np.linspace(0, 1, 20000)
    precision = []

    for i in range(len(recalls)):
        precision.append(np.interp(1 - mean_recall, 1 - recalls[i], precisions[i]))
        precision[-1][0] = 1.0
        plt.plot(recalls[i], precisions[i], alpha=0.4, linestyle='--', label='Fold %d AUPR: %.4f' % (i + 1, prc[i]))

    mean_precision = np.mean(precision, axis=0)
    mean_precision[-1] = 0
    mean_prc = np.mean(prc)
    prc_std = np.std(prc)
    plt.plot(mean_recall, mean_precision, color='BlueViolet', alpha=0.9,
             label='Mean AUPR: %.4f $\pm$ %.4f' % (mean_prc, prc_std))  # AP: Average Precision

    plt.plot([1, 0], [0, 1], linestyle='--', color='black', alpha=0.4)

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('PR curve')
    plt.legend(loc='lower left')
    plt.savefig(directory + '/%s.pdf' % name, dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
