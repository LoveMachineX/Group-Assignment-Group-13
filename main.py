import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import nltk
import os
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from matplotlib.font_manager import FontProperties

# ===================== 1. 固定随机种子，保证结果可复现 =====================
torch.manual_seed(42)
np.random.seed(42)

# ===================== 2. 路径设置 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 数据路径：自动定位到 archive/all-data.csv
DATA_PATH = os.path.join(BASE_DIR, "archive", "all-data.csv")
# 结果路径：自动在当前项目下创建 result/results
result_path = os.path.join(BASE_DIR, "result", "results")
os.makedirs(result_path, exist_ok=True)

# ===================== 3. 数据加载与预处理 =====================
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

df = pd.read_csv(DATA_PATH, encoding="latin-1", names=["sentiment", "text"])


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = ' '.join([w for w in text.split() if w not in stop_words])
    return text


df["cleaned_text"] = df["text"].apply(clean_text)

# 构建词汇表
vocab = set()
for text in df["cleaned_text"]:
    vocab.update(str(text).split())
vocab = list(vocab)
word2idx = {word: i + 1 for i, word in enumerate(vocab)}
vocab_size = len(word2idx) + 1
max_len = 150


def text_to_seq(text):
    seq = [word2idx[w] for w in text.split() if w in word2idx]
    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    return seq[:max_len]


X = np.array([text_to_seq(t) for t in df["cleaned_text"]])
y = df["sentiment"].map({"negative": 0, "neutral": 1, "positive": 2}).values
indices = np.arange(len(X))  # 生成原始行索引

X_train, X_test, y_train, y_test, idx_train, idx_test= train_test_split(
    X, y, indices, test_size=0.2, random_state=42, stratify=y
)


class FinancialDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.LongTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ===================== 4. 模型定义 =====================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128)
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64 * 2, 3)

    def forward(self, x):
        x = self.embedding(x)
        out, (h_n, c_n) = self.lstm(x)
        h_n = torch.cat((h_n[-2], h_n[-1]), dim=1)
        h_n = self.dropout(h_n)
        x = self.fc(h_n)
        return x


# ===================== 5. 通用训练函数 =====================
def train_model(criterion_name="CrossEntropy", lr=1e-3, batch_size=32, epochs=12):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据加载
    train_loader = DataLoader(FinancialDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(FinancialDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    # 模型
    model = LSTMModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 损失函数
    if criterion_name == "CrossEntropy":
        criterion = nn.CrossEntropyLoss()
    elif criterion_name == "FocalLoss":
        criterion = FocalLoss()

    train_losses = []
    train_accs = []
    test_accs = []

    for epoch in range(epochs):
        # 训练
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for text, label in train_loader:
            text, label = text.to(device), label.to(device)
            optimizer.zero_grad()
            output = model(text)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = torch.argmax(output, dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = correct / total

        # 测试
        model.eval()
        t_correct = 0
        t_total = 0
        with torch.no_grad():
            for text, label in test_loader:
                text, label = text.to(device), label.to(device)
                output = model(text)
                pred = torch.argmax(output, dim=1)
                t_correct += (pred == label).sum().item()
                t_total += label.size(0)

        test_acc = t_correct / t_total

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        print(
            f"[{criterion_name} | LR={lr} | BS={batch_size}] Epoch {epoch + 1:2d} | Loss:{train_loss:.4f} | Train Acc:{train_acc:.4f} | Test Acc:{test_acc:.4f}")

    return train_losses, train_accs, test_accs, model


# ===================== 6. FocalLoss（用于对比损失函数） =====================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ===================== 7. 开始训练所有对比模型 =====================
print("\n========== 训练 基础模型 (CrossEntropy) ==========")
loss_ce, acc_ce, test_acc_ce, model_ce = train_model("CrossEntropy", lr=1e-3, batch_size=32)

print("\n========== 训练 对比模型 (FocalLoss) ==========")
loss_fl, acc_fl, test_acc_fl, _ = train_model("FocalLoss", lr=1e-3, batch_size=32)

print("\n========== 训练 不同学习率 ==========")
loss_lr1, acc_lr1, test_lr1, _ = train_model("CrossEntropy", lr=0.1, batch_size=32)
loss_lr2, acc_lr2, test_lr2, _ = train_model("CrossEntropy", lr=0.01, batch_size=32)
loss_lr3, acc_lr3, test_lr3, _ = train_model("CrossEntropy", lr=0.001, batch_size=32)
loss_lr4, acc_lr4, test_lr4, _ = train_model("CrossEntropy", lr=0.0001, batch_size=32)

print("\n========== 训练 不同批次大小 ==========")
loss_bs8, acc_bs8, test_bs8, _ = train_model("CrossEntropy", lr=1e-3, batch_size=8)
loss_bs16, acc_bs16, test_bs16, _ = train_model("CrossEntropy", lr=1e-3, batch_size=16)
loss_bs32, acc_bs32, test_bs32, _ = train_model("CrossEntropy", lr=1e-3, batch_size=32)
loss_bs64, acc_bs64, test_bs64, _ = train_model("CrossEntropy", lr=1e-3, batch_size=64)
loss_bs128, acc_bs128, test_bs128, _ = train_model("CrossEntropy", lr=1e-3, batch_size=128)


# ===================== 8. 绘图函数 =====================
def plot_three_curve(train_loss, train_acc, test_acc, title, save_name):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss, label="Train Loss", linewidth=2)
    plt.title("Train Loss")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_acc, label="Train Acc", linewidth=2)
    plt.plot(test_acc, label="Test Acc", linewidth=2)
    plt.title("Train & Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(result_path, save_name), dpi=300)
    plt.close()


# ===================== 9. 生成 8 张图 =====================
# 图1：基础模型 CrossEntropy
plot_three_curve(loss_ce, acc_ce, test_acc_ce, "Base Model (CrossEntropy Loss)", "1_Base_CE.png")

# 图2：对比损失函数 FocalLoss
plot_three_curve(loss_fl, acc_fl, test_acc_fl, "Focal Loss (Comparison)", "2_FocalLoss.png")

# 图3：LR=0.1 vs 0.01
plt.figure(figsize=(10, 6))
plt.plot(acc_lr1, label="LR=0.1", linewidth=2)
plt.plot(acc_lr2, label="LR=0.01", linewidth=2)
plt.plot(test_lr1, linestyle='--', label="Test LR=0.1")
plt.plot(test_lr2, linestyle='--', label="Test LR=0.01")
plt.title("Learning Rate 0.1 vs 0.01")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(result_path, "3_LR_0.1_0.01.png"), dpi=300)
plt.close()

# 图4：LR=0.001 vs 0.0001
plt.figure(figsize=(10, 6))
plt.plot(acc_lr3, label="LR=0.001", linewidth=2)
plt.plot(acc_lr4, label="LR=0.0001", linewidth=2)
plt.plot(test_lr3, linestyle='--', label="Test LR=0.0001")
plt.plot(test_lr4, linestyle='--', label="Test LR=0.0001")
plt.title("Learning Rate 0.001 vs 0.0001")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(result_path, "4_LR_0.001_0.0001.png"), dpi=300)
plt.close()

# 图5：Batch Size 8 vs 16
plt.figure(figsize=(10, 6))
plt.plot(acc_bs8, label="BS=8", linewidth=2)
plt.plot(acc_bs16, label="BS=16", linewidth=2)
plt.plot(test_bs8, '--', label="Test BS=8")
plt.plot(test_bs16, '--', label="Test BS=16")
plt.title("Batch Size 8 vs 16")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(result_path, "5_BS_8_16.png"), dpi=300)
plt.close()

# 图6：Batch Size 32 vs 64
plt.figure(figsize=(10, 6))
plt.plot(acc_bs32, label="BS=32", linewidth=2)
plt.plot(acc_bs64, label="BS=64", linewidth=2)
plt.plot(test_bs32, '--', label="Test BS=32")
plt.plot(test_bs64, '--', label="Test BS=64")
plt.title("Batch Size 32 vs 64")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(result_path, "6_BS_32_64.png"), dpi=300)
plt.close()

# 图7：Batch Size 128
plot_three_curve(loss_bs128, acc_bs128, test_bs128, "Batch Size 128", "7_BS_128.png")


# ===================== 图8：测试集前100条 预测结果可视化 =====================
def visualize_100_samples(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    test_dataset = FinancialDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    texts = df["text"].iloc[idx_test[:100]].values  # 原文
    y_true = []
    y_pred = []

    with torch.no_grad():
        for i, (text, label) in enumerate(test_loader):
            if i >= 100: break
            text = text.to(device)
            output = model(text)
            pred = torch.argmax(output, dim=1).item()
            y_true.append(label.item())
            y_pred.append(pred)

    # 保存表格
    label_map = {0: "negative", 1: "neutral", 2: "positive"}
    df_out = pd.DataFrame({
        "No": list(range(1, 101)),
        "Text": texts,
        "True Label": [label_map[y] for y in y_true],
        "Pred Label": [label_map[y] for y in y_pred],
        "Correct": [T == P for T, P in zip(y_true, y_pred)]
    })
    df_out.to_excel(os.path.join(result_path, "8_Test_100_Prediction.xlsx"), index=False)
    print("前100条预测结果已保存为 Excel 表格")


visualize_100_samples(model_ce)

print("\n全部 8 张结果图已生成完成！路径：", result_path)