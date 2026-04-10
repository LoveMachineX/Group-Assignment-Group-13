import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
import os

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ===================== 路径（你电脑的真实路径）=====================
DATA_PATH = r"C:\Users\15868\Desktop\Lingnan\Pratical_App_of_Deep_Learning\GroupProject\archive\all-data.csv"
result_path = r"C:\Users\15868\Desktop\Lingnan\Pratical_App_of_Deep_Learning\GroupProject\result"
os.makedirs(result_path, exist_ok=True)

# ===================== 读取数据集 =====================
df = pd.read_csv(DATA_PATH, encoding="latin-1", names=["sentiment", "text"])

# ===================== 清洗文本 =====================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = ' '.join([w for w in text.split() if w not in stop_words])
    return text

df["cleaned_text"] = df["text"].apply(clean_text)

# ===================== 构建词汇表 =====================
vocab = set()
for text in df["cleaned_text"]:
    vocab.update(str(text).split())
vocab = list(vocab)
word2idx = {word: i+1 for i, word in enumerate(vocab)}
vocab_size = len(word2idx) + 1
max_len = 150

def text_to_seq(text):
    text = str(text)
    seq = [word2idx[w] for w in text.split() if w in word2idx]
    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    return seq[:max_len]

X = np.array([text_to_seq(t) for t in df["cleaned_text"]])
y = df["sentiment"].map({"negative":0,"neutral":1,"positive":2}).values

# ===================== 划分数据集 =====================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ===================== Dataset =====================
class FinancialDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.LongTensor(X)
        self.y = torch.LongTensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(FinancialDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(FinancialDataset(X_test, y_test), batch_size=32, shuffle=False)

# ===================== ✅ 稳定模型：双向LSTM + Dropout =====================
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128)
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)  # 解决震荡+过拟合
        self.fc = nn.Linear(64*2, 3)

    def forward(self, x):
        x = self.embedding(x)
        out, (h_n, c_n) = self.lstm(x)
        h_n = torch.cat((h_n[-2], h_n[-1]), dim=1)
        h_n = self.dropout(h_n)
        x = self.fc(h_n)
        return x

# ===================== 训练配置 =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
epochs = 15  # 不猛训，刚刚好

train_losses = []
train_accs = []
test_accs = []

# ===================== 开始训练 =====================
print("🔥 开始训练（稳定不掉线版）...\n")

for epoch in range(epochs):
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

    print(f"Epoch {epoch+1:2d} | Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

# ===================== 画图 =====================
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label="Train Loss")
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label="Train Acc")
plt.plot(test_accs, label="Test Acc")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(result_path, "training_curve.png"))
plt.close()

# ===================== 保存文件 =====================
torch.save(model.state_dict(), os.path.join(result_path, "model.pth"))
np.save(os.path.join(result_path, "X_test.npy"), X_test)
np.save(os.path.join(result_path, "y_test.npy"), y_test)

print("\n✅ 训练完成！所有文件在：" + result_path)