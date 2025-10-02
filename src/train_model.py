from random import random

import matplotlib.cm as cm
import numpy as np

import src.metric
from model import *
from src import utils
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
T = 0.8 #[0.1,0.2,0.3,0.4,0.5,0.6]
kk = 7
lamada_weight = 1 
top_k = 30 
GCN_layer = 2
Gtransformrt_layer = 2
head = 2
num_leaves = 60
alpha = 0.1
flag_data = 5
Adj, Dis_adj, Meta_adj, feature, random_index, k_folds = utils.load_data(seed=42, n_components=64,T=T,flag=flag_data)

with open(f'D:\Project\MGF\data\data{flag_data}\md_adj_{T}.txt', 'r') as f:
    md_adj = np.array([list(map(float, line.strip().split())) for line in f])
print(md_adj.shape)
mn = Adj.shape[0]
dn = Adj.shape[1]
dataset = dict()
# kk = 1

# 评估输出函数
def print_summary(kk, lamada_weight, top_k, GCN_layer, Gtransformrt_layer, head,
                  accuracies, precisions, recalls, f1s, mccs, aucs, auprs):
    import numpy as np

    def metric_str(name, values):
        mean = np.mean(values) * 100
        std = np.std(values) * 100
        return f"{name}: {mean:.2f} ± {std:.2f} (%)"

    # 打印到控制台
    print(f"\n[PARAMS] kk={kk}, λ={lamada_weight}, top_k={top_k}, GCN={GCN_layer}, GT_layer={Gtransformrt_layer}, heads={head}, T={T}, num_leaves={num_leaves},alpha={alpha}")
    print(metric_str("Accuracy", accuracies))
    print(metric_str("Precision", precisions))
    print(metric_str("Recall", recalls))
    print(metric_str("F1-score", f1s))
    print(metric_str("MCC", mccs))
    print(metric_str("AUC", aucs))
    print(metric_str("AUPR", auprs))

    # 写入txt文件
    # with open("D:\Project\MGF\data\data5\\sum.txt", "a", encoding="utf-8") as f:
    #     f.write(f"[PARAMS] kk={kk}, λ={lamada_weight}, top_k={top_k}, GCN={GCN_layer}, GT_layer={Gtransformrt_layer}, heads={head}, T={T}, num_leaves={num_leaves},alpha={alpha}\n")
    #     f.write(metric_str("Accuracy", accuracies) + "\n")
    #     f.write(metric_str("Precision", precisions) + "\n")
    #     f.write(metric_str("Recall", recalls) + "\n")
    #     f.write(metric_str("F1-score", f1s) + "\n")
    #     f.write(metric_str("MCC", mccs) + "\n")
    #     f.write(metric_str("AUC", aucs) + "\n")
    #     f.write(metric_str("AUPR", auprs) + "\n")
    #     # f.write("namata=0.8\n")
    #     f.write("=" * 80 + "\n")



dataset['channel_1_k_neighbors'] = src.utils.mdm_channel_entities(kk, md_adj, mn, dn)
print("flag", dataset['channel_1_k_neighbors'].shape)
dataset['channel_2_k_neighbors'] = src.utils.dmd_channel_entities(kk, md_adj, mn, dn)
# dataset['channel_3_k_neighbors'] = src.utils.rectangle1_channel_entities(kk, md_adj, mn, dn)
# dataset['channel_4_k_neighbors'] = src.utils.mddd_channel_entities(kk, md_adj, mn, dn)
combined = torch.stack([dataset['channel_1_k_neighbors'], dataset['channel_2_k_neighbors']], dim=0)
# combined = torch.stack([dataset['channel_1_k_neighbors'],dataset['channel_2_k_neighbors'],dataset['channel_3_k_neighbors']], dim=0)

community_dict_meta, community_dict_dis, meta_clusters, dis_clusters = src.utils.community_division(md_adj, mn)
# adj = Or_train_matrix.cpu().detach().numpy().copy()
community_data = src.utils.build_hypergraph_incidence_matrix(meta_clusters, dis_clusters, Adj.values,
                                                                  total_nodes=mn + dn,
                                                                  lambda_weight=lamada_weight)
AA = torch.tensor(Adj.values).to(device)
top_k_data = src.utils.build_hetero_semantic_matrix(AA, Meta_adj, Dis_adj, top_k=top_k)
all_feature = Feature(
             mn=mn, dn=dn, input_dim=64, output_dim=64, GCN_layer=GCN_layer, Gtransformer_layer=Gtransformrt_layer, Gtransformer_heads=head, num_motif=2, k=kk, alpha=alpha).to(device)
all_feature.to(device)
combined = combined.to(device)
feature = feature.to(device)
community_data = community_data.to(device)
top_k_data = top_k_data.to(device)
local_feature, middle_feature, global_feature = all_feature(combined, feature, community_data, top_k_data)
# local_feature, middle_feature, global_feature = all_feature(combined, feature, community_data, top_k_data)
Features = torch.cat((local_feature, middle_feature, global_feature), dim=1).to(device)
# Features= all_feature(combined, feature, community_data, top_k_data)

print("feature:",Features.shape)
meta_embed = Features[:mn]
disease_embed = Features[mn:]
meta_exp = meta_embed.unsqueeze(1)    # [2315, 1, 192]
dis_exp = disease_embed.unsqueeze(0)      # [1, 265, 192]

# 2. 广播到相同形状 [2315, 265, 192]
meta_exp, dis_exp = torch.broadcast_tensors(meta_exp, dis_exp)

# 3. 沿最后一个维度拼接
combined = torch.cat([meta_exp, dis_exp], dim=-1)  # [2315, 265, 384]
combined_2d = combined.reshape(-1, 64 * 3 * 2)
# combined_2d = combined.reshape(-1, 64 * 8)
combined_np = combined_2d.cpu().detach().numpy().copy()  # 确保张量在 CPU 上
print(combined.shape)  # 输出: torch.Size([2315, 265, 384])

A = Adj.values.flatten()
# 定义过采样器并设置所需的正负样本比例
import numpy as np

from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, precision_recall_curve, average_precision_score, roc_curve
)
from sklearn.model_selection import KFold
from lightgbm import LGBMClassifier



# 设置随机种子


# 初始化统计指标
aucs, accuracies, f1s, precisions, recalls, mccs, auprs = [], [], [], [], [], [], []
tprs, precisions_curve = [], []
mean_fpr = np.linspace(0, 1, 100)
mean_recall = np.linspace(0, 1, 100)
from sklearn.model_selection import train_test_split, StratifiedKFold

# 交叉验证
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
X = combined_np
y = A
Adj = Adj.values

for fold, (train_index, val_index) in enumerate(kfold.split(X, y)):
    print(f"\n=== Fold {fold + 1} ===")

    X_train, X_val = X[train_index], X[val_index]
    y_train, y_val = y[train_index], y[val_index]
    pos_train_idx = np.where(y_train == 1)[0]
    neg_train_idx = np.where(y_train == 0)[0]
    num_pos_train = len(pos_train_idx)
    num_neg_train = len(neg_train_idx)
    neg_train_idx_balanced = np.random.choice(neg_train_idx, num_pos_train, replace=False)
    balanced_train_idx = np.concatenate([pos_train_idx, neg_train_idx_balanced])
    X_train = X_train[balanced_train_idx]
    y_train = y_train[balanced_train_idx]
    pos_val_idx = np.where(y_val == 1)[0]
    neg_val_idx = np.where(y_val == 0)[0]
    num_pos_val = len(pos_val_idx)
    num_neg_val = len(neg_val_idx)
    neg_val_idx_balanced = np.random.choice(neg_val_idx, num_pos_val, replace=False)
    balanced_val_idx = np.concatenate([pos_val_idx, neg_val_idx_balanced])
    X_val = X_val[balanced_val_idx]
    y_val = y_val[balanced_val_idx]


    # 初始化 LightGBM 模型
    model = LGBMClassifier(
        objective='binary',
        learning_rate=0.05,
        num_leaves=num_leaves,
        n_estimators=1000,
        random_state=42,
        verbose=-1
    )

    # 训练模型，使用早停机制
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='auc',
        # early_stopping_rounds=10,
        # verbose=50
    )

    # 预测概率
    y_pred = model.predict_proba(X_val)[:, 1]

    # AUC
    auc = roc_auc_score(y_val, y_pred)
    aucs.append(auc)

    # 最佳阈值（Youden's J statistic）
    fpr, tpr, thresholds = roc_curve(y_val, y_pred)
    J = tpr - fpr
    best_threshold = thresholds[np.argmax(J)]

    # 二值化预测结果
    y_pred_binary = (y_pred >= best_threshold).astype(int)

    # 各种指标
    accuracy = accuracy_score(y_val, y_pred_binary)
    precision = precision_score(y_val, y_pred_binary)
    recall = recall_score(y_val, y_pred_binary)
    f1 = f1_score(y_val, y_pred_binary)
    mcc = matthews_corrcoef(y_val, y_pred_binary)
    aupr = average_precision_score(y_val, y_pred)

    accuracies.append(accuracy)
    precisions.append(precision)
    recalls.append(recall)
    f1s.append(f1)
    mccs.append(mcc)
    auprs.append(aupr)

    # print(f"Best Threshold: {best_threshold:.4f}, Accuracy: {accuracy:.4f}, AUC: {auc:.4f}, AUPR: {aupr:.4f}")

                            # ROC 曲线平滑处理
    tprs.append(np.interp(mean_fpr, fpr, tpr))
    tprs[-1][0] = 0.0

    # PR 曲线平滑处理
    p_curve, r_curve, _ = precision_recall_curve(y_val, y_pred)
    precisions_curve.append(np.interp(mean_recall, r_curve[::-1], p_curve[::-1]))
    precisions_curve[-1][0] = 1.0
print_summary(kk, lamada_weight, top_k, GCN_layer, Gtransformrt_layer, head,
                                      accuracies, precisions, recalls, f1s, mccs, aucs, auprs)

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, average_precision_score, roc_auc_score
import numpy as np
colors = cm.viridis(np.linspace(0, 1, 5))
# 绘制ROC曲线
# 绘制ROC曲线

mean_auc = np.mean(aucs) * 100
std_auc = np.std(aucs) * 100
mean_aupr = np.mean(auprs) * 100
std_aupr = np.std(auprs) * 100
        # return f"{name}: {mean:.2f} ± {std:.2f} (%)"
plt.figure(figsize=(10, 8))
for i in range(len(tprs)):
    plt.plot(mean_fpr, tprs[i], color=colors[i], linestyle='-', alpha=0.6, label=f'Fold {i+1} AUC = {aucs[i] * 100:.2f}(%)')

# 绘制平均AUC曲线
plt.plot(mean_fpr, np.mean(tprs, axis=0), color='b', linestyle='-', label=f'Mean AUC = {mean_auc:.2f} ± {std_auc:.2f} (%)')
# np.savetxt(f'D:\Project\MGF\data\data{flag_data}/fpr.txt', mean_fpr)
# np.savetxt(f'D:\Project\MGF\data\data{flag_data}/tpr.txt', np.mean(tprs, axis=0))
# plt.plot([0, 1], [0, 1], linestyle='--', color='navy')  # 绘制随机分类器的ROC曲线
plt.xlim(0, 0.40)
plt.ylim(0.75, 1)
# 显示曲线和AUC值
plt.title('Receiver Operating Characteristic (ROC)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)

# # 在右下角显示每一折的AUC值和平均AUC值
# roc_text = '\n'.join([f'Fold {i+1}: {aucs[i]:.4f}' for i in range(len(aucs))])
# roc_text += f'\nMean AUC: {mean_auc:.4f}'
#
# plt.text(0.95, 0.05, roc_text, ha='right', va='bottom', transform=plt.gca().transAxes,
#          fontsize=10, bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='round,pad=0.5'))
# plt.savefig(f'D:\Project\MGF\data\data{flag_data}\局部AUC.png', dpi=300)
plt.show()

# 绘制PR曲线
mean_recall = list(mean_recall)
mean_recall.append(1)
mean_recall = np.array(mean_recall)
plt.figure(figsize=(10, 8))
for i in range(len(precisions_curve)):
    precisions_curve[i] = list(precisions_curve[i])  # 转换成 list
    precisions_curve[i].append(0)  # 现在可以用 append 了
    precisions_curve[i] = np.array(precisions_curve[i])  # 转回 numpy 数组（如果后续代码需要）
    plt.plot(mean_recall, precisions_curve[i], color=colors[i], linestyle='-', alpha=0.6, label=f'Fold {i+1} AUPR = {auprs[i]*100:.2f}(%)')
# 绘制平均AUPR曲线
plt.plot(mean_recall, np.mean(precisions_curve, axis=0), color='b', linestyle='-', label=f'Mean AUPR =  {mean_aupr:.2f} ± {std_aupr:.2f} (%)')
# np.savetxt(f'D:\Project\MGF\data\data{flag_data}/recall.txt', mean_recall)
# np.savetxt(f'D:\Project\MGF\data\data{flag_data}/precision.txt', np.mean(precisions_curve, axis=0))
plt.xlim(0.75, 1)
plt.ylim(0.75, 1)
#
# 显示曲线和AUPR值
plt.title('Precision-Recall Curve (PRC)')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend(loc='lower left')
plt.grid(True)
# plt.savefig(f'D:\Project\MGF\data\data{flag_data}\局部AUPR.png', dpi=300)
# # # 在右下角显示每一折的AUPR值和平均AUPR值
# # prc_text = '\n'.join([f'Fold {i+1}: {auprs[i]:.4f}' for i in range(len(auprs))])
# # prc_text += f'\nMean AUPR: {mean_aupr:.4f}'
# #
# # plt.text(0.95, 0.05, prc_text, ha='right', va='bottom', transform=plt.gca().transAxes,
# #          fontsize=10, bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='round,pad=0.5'))
#
plt.show()

