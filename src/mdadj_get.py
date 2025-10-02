from copy import deepcopy

import networkx as nx
import numpy as np
import pandas as pd
import random

from torch.optim.lr_scheduler import _LRScheduler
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
import src
from src.utils import generate_combined_adj

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Adj = pd.read_csv('D:\Project\MGF\data\independent_data\\association_matrix.csv', header=0)
count_ones = np.count_nonzero(Adj == 1)
print(Adj.shape)
print("元素为1的个数：", count_ones)
mn=Adj.shape[0]
dn=Adj.shape[1]
T = 0.8
# Disease similarity matrix and its network construction
with open('D:\Project\MGF\data\independent_data\disease_fused_matrix.txt', 'r') as f:
    Dis_simi = np.array([list(map(float, line.strip().split())) for line in f])
Dis_adj = np.where(Dis_simi > T, Dis_simi, 0)  # Formula (11) in the paper
Dis_adj = torch.tensor(Dis_adj).to(device)
with open('D:\Project\MGF\data\independent_data\metabolite_fused_matrix.txt', 'r') as f:
     Meta_simi = np.array([list(map(float, line.strip().split())) for line in f])
Meta_adj = np.where(Meta_simi > T, Meta_simi, 0)  # Formula (12) in the paper
Meta_adj = torch.tensor(Meta_adj).to(device)

generate_combined_adj(T=T, adj=Adj.values, mm=Meta_adj, dd=Dis_adj)