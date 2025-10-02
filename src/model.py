

from src.layers import *
from config import device

class Model(nn.Module):
    def __init__(
            self,
            mn,
            # dn,
            # input_dim,
            output_dim,
            # GCN_layer,
            # Gtransformer_layer,
            # Gtransformer_heads,
            dropout_rate,

    ):

        super().__init__()
        self.mn = mn
        # self.dn = dn
        # self.input_dim = input_dim
        self.output_dim = output_dim
        # self.GCN_layer = GCN_layer
        # self.Gtransformer_layer = Gtransformer_layer
        # self.Gtransformer_heads = Gtransformer_heads
        self.dropout_rate = dropout_rate
        # local
        # self.Local_model = HierarchicalMotifGNN(in_dim=self.input_dim, out_dim=self.output_dim, mn=self.mn, dn=self.dn)
        #
        # # middle
        # self.Middle_model = ResidualGCN(self.output_dim, self.GCN_layer)
        #
        # #global
        # self.Global_model = GraphTransformer([GraphTransformerLayer(self.output_dim, Gtransformer_heads) for _ in range(Gtransformer_layer)])
        # Multi-layer perceptron (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(192, 256),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, 64),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()  # 确保输出在0-1之间
        )
        self.decoder = InnerProductDecoder(self.output_dim, self.dropout_rate, self.mn)
        #
        # self.cnn = CNN1D()
        # 在模型类中添加
        self.at3 = Attention_layer_3ch(self.output_dim, self.output_dim)  # 3 channel inputs

        # 修改原代码部分：

        self.outlayer_sigmoid = nn.Sigmoid()
    def forward(self, local_feature, middle_feature, global_feature):  ############

        # node_embed = self.at3(local_feature, middle_feature, global_feature)
        # all_feature = torch.cat((local_feature, middle_feature, global_feature), dim=1).to(device)
        # meta_embed = node_embed[:self.mn]
        # disease_embed = node_embed[self.mn:]
        # score = torch.matmul(meta_embed, disease_embed.t())
        # print(score.shape)
        # return self.outlayer_sigmoid(score)
        # return meta_embed, disease_embed
        output = torch.cat((local_feature, middle_feature, global_feature), dim=1)
        embedings = self.mlp(output)
        x1 = self.decoder(embedings)  # Equation (30) in the paper
        return x1







