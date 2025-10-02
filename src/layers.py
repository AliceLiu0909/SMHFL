import torch
import torch.nn as nn
import torch.nn.functional as F
from config import device
############################################局部特征###############################################
class Sub_channel(nn.Module):

    def __init__(self, in_dim, out1_dim, out2_dim, K):
        super(Sub_channel, self).__init__()

        self.K = K

        self.linear_1 = nn.Linear(in_dim, out1_dim)
        nn.init.xavier_uniform_(self.linear_1.weight)
        self.activation_1 = nn.LeakyReLU()

        self.linear_2 = nn.Linear(out1_dim, 2 * out1_dim)
        nn.init.xavier_uniform_(self.linear_2.weight)
        self.activation_2 = nn.LeakyReLU()

        self.linear_3 = nn.Linear(2 * out1_dim, out1_dim)
        nn.init.xavier_uniform_(self.linear_3.weight)
        self.activation_3 = nn.LeakyReLU()



    def forward(self, node_init_embed, k_neighbor_adj, neighbor_size):

        # 公式（4-1）  获得各个实例的特征表示
        ent_side_embed = torch.matmul(k_neighbor_adj, node_init_embed).to(device)  # shape: (k, nm+nd, _dim)
        ent_embed = self.activation_1(self.linear_1(torch.div(ent_side_embed + node_init_embed, neighbor_size)))  # shape: (k, nm+nd, _dim)
        print("ent", ent_embed.shape)
        # 聚合K个实例的特征表示，得到该motif视角下，节点的高阶结构特征。
        ent_sum_embed = torch.div(ent_embed.sum(dim=0), self.K)  # shape: (nm+nd, out1_dim)
        # 两层FNN
        ent_sum_embed = self.activation_2(self.linear_2(ent_sum_embed))  # shape: (nm+nd, out1_dim * 2)

        ent_sum_embed = self.activation_3(self.linear_3(ent_sum_embed))  # shape: (nm+nd, out1_dim)

        return ent_sum_embed

class CrossMotifGAT(nn.Module):
    def __init__(self, feat_dim, num_motifs=2):
        super().__init__()
        self.num_motifs = num_motifs

        # 门控权重生成器
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, num_motifs),
            nn.Sigmoid()
        )

        # 注意力参数
        self.attn_weights = nn.Parameter(torch.Tensor(num_motifs, feat_dim))
        nn.init.xavier_uniform_(self.attn_weights)

    def forward(self, motif_features):
        """
        :param motif_features: 已聚合的 Motif 特征列表 [[N, D], ...]
        :return: 融合后的特征 [N, D]
        """
        # 堆叠特征 [N, M, D]
        stacked = torch.stack(motif_features, dim=1)
        print("stacked",stacked.shape)
        # 计算跨 Motif 注意力权重
        energy = torch.einsum('nmd,md->nm', stacked, self.attn_weights)
        attn = F.softmax(energy, dim=1)  # [N, M]

        # 门控权重动态调整
        gate = self.gate(stacked.mean(dim=1))  # [N, M]

        # 加权聚合
        final = torch.einsum('nm,nmd->nd', attn * gate, stacked)
        return final

class HierarchicalMotifGNN(nn.Module):
    def __init__(self, in_dim=None, out_dim=None, num_motifs=2, num_samples=None, mn=None, dn=None):
        super().__init__()
        self.m_size = mn
        self.d_size = dn
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.node_init_embed = nn.Embedding(self.m_size + self.d_size, self.in_dim)
        self.ch1 = Sub_channel(self.in_dim, out_dim, out_dim/2, num_samples)
        self.ch2 = Sub_channel(self.in_dim, out_dim, out_dim/2, num_samples)
        self.ch3 = Sub_channel(self.in_dim, out_dim, out_dim / 2, num_samples)
        self.ch4 = Sub_channel(self.in_dim, out_dim, out_dim / 2, num_samples)
        self.layer = CrossMotifGAT(feat_dim=out_dim, num_motifs=num_motifs)

    def forward(self, all_motif_samples):
        node_c1_ent_embed = self.ch1(self.node_init_embed.weight, all_motif_samples[0], 3)
        # node_c2_ent_embed = self.ch2(self.node_init_embed.weight, all_motif_samples[1], 3)
        node_c2_ent_embed = self.ch3(self.node_init_embed.weight, all_motif_samples[1], 4)
        # print(node_c1_ent_embed)
        # print(node_c2_ent_embed)
        final_feature = self.layer(
            motif_features=[node_c1_ent_embed, node_c2_ent_embed],  # [N, 32 * 2]
            # motif_features=[node_c1_ent_embed, node_c2_ent_embed, node_c3_ent_embed],  # [N, 32 * 2]

            # motif_adjs=all_motif_samples  # 直接传递邻接矩阵列表 [M, N, N]
        )
        return final_feature

############################################中层特征###############################################
class ResidualGCNLayer(nn.Module):
    def __init__(self, in_dim, alpha_init=0.2):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.weight = nn.Linear(in_dim, in_dim, bias=False)
        self.norm = nn.BatchNorm1d(in_dim)
        nn.init.xavier_uniform_(self.weight.weight)  # Xavier初始化

    def forward(self, H, A_hat, H0):
        H_transformed = self.weight(H)
        propagated = torch.sparse.mm(A_hat, H_transformed)
        H_new = (1 - torch.sigmoid(self.alpha)) * propagated + torch.sigmoid(self.alpha) * H0
        return self.norm(H_new)

class ResidualGCN(nn.Module):
    def __init__(self, feat_dim, num_layers=3, alpha=None):
        super().__init__()
        self.alpha = alpha
        self.layers = nn.ModuleList([ResidualGCNLayer(feat_dim, alpha) for _ in range(num_layers)])
        self.activation = nn.Tanh()

    def forward(self, H0, A_hat):
        H = H0
        for layer in self.layers:
            H = layer(H, A_hat, H0)
        return self.activation(H)

############################全局特征##################
class GraphTransformerLayer(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # 多头注意力
        self.WQ = nn.Linear(d_model, d_model)
        self.WK = nn.Linear(d_model, d_model)
        self.WV = nn.Linear(d_model, d_model)

        # 残差连接与归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, h, S_semantic=None):
        """
        :param h: 节点特征 [N, d_model]
        :param S_semantic: 语义矩阵 [N, N]（可选，用于偏置注意力）
        """
        # 1. 多头自注意力
        Q = self.WQ(h).view(-1, self.num_heads, self.head_dim)  # [N, heads, head_dim]
        K = self.WK(h).view(-1, self.num_heads, self.head_dim)
        V = self.WV(h).view(-1, self.num_heads, self.head_dim)

        # 注意力得分（缩放点积）
        attn_scores = torch.einsum('nhd,mhd->nhm', Q, K) / (self.head_dim  ** 0.5)  # [N, heads, M]

        # 添加语义矩阵偏置（可选）
        if S_semantic is not None:
            attn_scores += S_semantic.unsqueeze(1)  # [N, heads, M]

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.einsum('nhm,mhd->nhd', attn_weights, V)  # [N, heads, head_dim]
        attn_output = attn_output.reshape(-1, self.d_model)  # [N, d_model]

        # 残差连接与归一化
        h = self.norm1(h + self.dropout1(attn_output))

        # 2. 前馈网络
        ffn_output = self.ffn(h)
        h = self.norm2(h + self.dropout2(ffn_output))

        return h


class GraphTransformer(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, h, S_semantic):
        for layer in self.layers:
            h = layer(h, S_semantic)  # 每层均传入 h 和 S_semantic
        return h


class Feature(nn.Module):
    def __init__(
            self,
            mn,
            dn,
            input_dim,
            output_dim,
            GCN_layer,
            Gtransformer_layer,
            Gtransformer_heads,
            k,
            num_motif,
            alpha,
            # dropout_rate,

    ):
        super().__init__()
        self.mn = mn
        self.dn = dn
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.GCN_layer = GCN_layer
        self.Gtransformer_layer = Gtransformer_layer
        self.Gtransformer_heads = Gtransformer_heads
        self.k = k
        self.num_motif = num_motif
        self.alpha = alpha
        # self.dropout_rate = dropout_rate
        # local
        self.Local_model = HierarchicalMotifGNN(in_dim=self.input_dim, out_dim=self.output_dim, mn=self.mn, dn=self.dn, num_motifs=self.num_motif, num_samples=k)

        # middle
        self.Middle_model = ResidualGCN(self.output_dim, self.GCN_layer, self.alpha)

        # global
        self.Global_model = GraphTransformer(
            [GraphTransformerLayer(self.output_dim, Gtransformer_heads) for _ in range(Gtransformer_layer)])
        # Multi-layer perceptron (MLP)
        # self.mlp = nn.Sequential(
        #     nn.Linear(192, 256),
        #     nn.ReLU(),
        #     nn.Dropout(self.dropout_rate),
        #     nn.Linear(256, 64),
        # )
        # self.mlp2 = nn.Sequential(
        #     nn.Linear(128, 64),
        #     nn.ReLU(),
        #     nn.Linear(64, 1),
        #     nn.Sigmoid()  # 确保输出在0-1之间
        # )
        # # 在模型类中添加
        # self.at3 = Attention_layer_3ch(self.output_dim, self.output_dim)  # 3 channel inputs
        # # 修改原代码部分：
        # self.outlayer_sigmoid = nn.Sigmoid()

    def forward(self, motif_adj, feature, community_data, top_k_data):  ############
        # local_feature = self.Local_model(motif_adj).to(device)
        #
        # middle_feature = self.Middle_model(feature, community_data).to(device)
        # global_feature = self.Global_model(feature, top_k_data).to(device)
        local_feature = self.Local_model(motif_adj).to(device)
        # feature = torch.cat([local_feature, feature], dim=1)
        # print("localf:",local_feature.shape)
        # print("feature:",feature.shape)

        middle_feature = self.Middle_model(feature, community_data).to(device)
        # feature = torch.cat([middle_feature, feature], dim=1)
        # print("fe:",feature.shape)
        global_feature = self.Global_model(feature, top_k_data).to(device)
        # node_embed = self.at3(local_feature, middle_feature, global_feature)
        # # all_feature = torch.cat((local_feature, middle_feature, global_feature), dim=1).to(device)
        # meta_embed = node_embed[:self.mn]
        # disease_embed = node_embed[self.mn:]
        # score = torch.matmul(meta_embed, disease_embed.t())
        # print(score.shape)
        # return self.outlayer_sigmoid(score)
        return local_feature, middle_feature, global_feature
        # return global_feature

        # return local_feature, middle_feature

# class Feature(nn.Module):
#     def __init__(
#             self,
#             mn,
#             dn,
#             input_dim,
#             output_dim,
#             GCN_layer,
#             Gtransformer_layer,
#             Gtransformer_heads,
#             k,
#             num_motif,
#             alpha,
#             # dropout_rate,
#
#     ):
#         super().__init__()
#         self.mn = mn
#         self.dn = dn
#         self.input_dim = input_dim
#         self.output_dim = output_dim
#         self.GCN_layer = GCN_layer
#         self.Gtransformer_layer = Gtransformer_layer
#         self.Gtransformer_heads = Gtransformer_heads
#         self.k = k
#         self.num_motif = num_motif
#         self.alpha = alpha
#         # self.dropout_rate = dropout_rate
#         # local
#         self.Local_model = HierarchicalMotifGNN(in_dim=self.input_dim, out_dim=self.output_dim, mn=self.mn, dn=self.dn, num_motifs=self.num_motif, num_samples=k)
#
#         # middle
#         self.Middle_model = ResidualGCN(self.output_dim*2, self.GCN_layer, self.alpha)
#
#         # global
#         self.Global_model = GraphTransformer(
#             [GraphTransformerLayer(self.output_dim*4, Gtransformer_heads) for _ in range(Gtransformer_layer)])
#         # Multi-layer perceptron (MLP)
#         # self.mlp = nn.Sequential(
#         #     nn.Linear(192, 256),
#         #     nn.ReLU(),
#         #     nn.Dropout(self.dropout_rate),
#         #     nn.Linear(256, 64),
#         # )
#         # self.mlp2 = nn.Sequential(
#         #     nn.Linear(128, 64),
#         #     nn.ReLU(),
#         #     nn.Linear(64, 1),
#         #     nn.Sigmoid()  # 确保输出在0-1之间
#         # )
#         # # 在模型类中添加
#         # self.at3 = Attention_layer_3ch(self.output_dim, self.output_dim)  # 3 channel inputs
#         # # 修改原代码部分：
#         # self.outlayer_sigmoid = nn.Sigmoid()
#
#     def forward(self, motif_adj, feature, community_data, top_k_data):  ############
#         # local_feature = self.Local_model(motif_adj).to(device)
#         #
#         # middle_feature = self.Middle_model(feature, community_data).to(device)
#         # global_feature = self.Global_model(feature, top_k_data).to(device)
#         local_feature = self.Local_model(motif_adj).to(device)
#         feature = torch.cat([local_feature, feature], dim=1)
#         print("localf:",local_feature.shape)
#         print("feature:",feature.shape)
#
#         middle_feature = self.Middle_model(feature, community_data).to(device)
#         feature = torch.cat([middle_feature, feature], dim=1)
#         print("fe:",feature.shape)
#         global_feature = self.Global_model(feature, top_k_data).to(device)
#         # node_embed = self.at3(local_feature, middle_feature, global_feature)
#         # # all_feature = torch.cat((local_feature, middle_feature, global_feature), dim=1).to(device)
#         # meta_embed = node_embed[:self.mn]
#         # disease_embed = node_embed[self.mn:]
#         # score = torch.matmul(meta_embed, disease_embed.t())
#         # print(score.shape)
#         # return self.outlayer_sigmoid(score)
#         # return local_feature, middle_feature, global_feature
#         return global_feature
#
#         # return local_feature, middle_feature

