import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, BertConfig
from config import Config
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

config = Config()
BERT_TOKENIZER = BertTokenizer.from_pretrained(config.bert_path)
BERT_CONFIG = BertConfig.from_pretrained(config.bert_path)
BERT_MODEL = BertModel.from_pretrained(config.bert_path, config=BERT_CONFIG)
def load_row_data(file_path):
    results=[]
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                text,label=line.split("\t")
                results.append((text,int(label)))
    return  results
class MyDataset(Dataset):
    def __init__(self,data_list):
        super().__init__()
        self.data_list=data_list
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, index):
        text,label=self.data_list[index]
        return text, label
    def collate_fn(self, batch):
        texts, labels = zip(*batch)
        output=BERT_TOKENIZER(
            list(texts),
            padding=True,
            truncation=True,
            max_length=config.max_len,
            return_tensors="pt",
        )
        input_ids=output["input_ids"]
        attention_mask=output["attention_mask"]
        labels = torch.tensor(labels, dtype=torch.long)
        return input_ids, attention_mask, labels
def build_dataloader():
    train_data=load_row_data(config.train_path)
    dev_data=load_row_data(config.dev_path)
    test_data=load_row_data(config.test_path)
    train_dataset=MyDataset(train_data)
    dev_dataset=MyDataset(dev_data)
    test_dataset=MyDataset(test_data)
    train_dataloader=DataLoader(
        dataset=train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn
    )
    dev_dataloader=DataLoader(
        dataset=dev_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=dev_dataset.collate_fn
    )
    test_dataloader=DataLoader(
        dataset=test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=test_dataset.collate_fn
    )
    return train_dataloader, dev_dataloader, test_dataloader
class MyBertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert=BERT_MODEL
        self.linear1=nn.Linear(BERT_CONFIG.hidden_size, len(config.id2class))
    def forward(self,input_ids,attention_mask):
        output=self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooler_output=output.pooler_output
        logits=self.linear1(pooler_output)
        return logits
class MyStudentClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.student_config = BertConfig(
            vocab_size=BERT_CONFIG.vocab_size,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            intermediate_size=256 * 4,
            max_position_embeddings=config.max_len,
        )
        self.bert = BertModel(self.student_config)
        self.linear1=nn.Linear(self.student_config.hidden_size, len(config.id2class))
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooler_output=outputs.pooler_output
        logits=self.linear1(pooler_output)
        return logits

def train_one_epoch(
        train_dataloader,
        teacher_model,
        student_model,
        ce_loss_fn,
        kl_loss_fn,
        optimizer,
):
    student_model.train()
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    for batch in tqdm(train_dataloader,desc="训练中..."):
        input_ids, attention_mask, labels = [t.to(config.device) for t in batch]
        with torch.no_grad():
            teacher_logits = teacher_model(input_ids, attention_mask)
        student_logits = student_model(input_ids, attention_mask)
        ce_loss = ce_loss_fn(student_logits, labels)
        kl_loss = kl_loss_fn(F.log_softmax(student_logits/config.T, dim=-1), F.softmax(teacher_logits/config.T, dim=-1))
        loss = config.alpha * config.T**2 * kl_loss + (1-config.alpha) * ce_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
        y_pred_class = student_logits.argmax(dim=-1).to(device=torch.device('cpu')).tolist()
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.to(device=torch.device('cpu')).tolist())
    avg_loss = total_loss / total_samples
    acc = accuracy_score(total_labels, total_preds)
    f1_avg = f1_score(total_labels, total_preds, average='macro')
    return avg_loss, acc, f1_avg
@torch.no_grad()
def evaluate(
        dev_dataloader,
        teacher_model,
        student_model,
        ce_loss_fn,
        kl_loss_fn,
):
    student_model.eval()
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    for batch in tqdm(dev_dataloader,desc="验证中..."):
        input_ids, attention_mask, labels = [t.to(config.device) for t in batch]
        with torch.no_grad():
            teacher_logits = teacher_model(input_ids, attention_mask)
        student_logits = student_model(input_ids, attention_mask)
        ce_loss = ce_loss_fn(student_logits, labels)
        kl_loss = kl_loss_fn(F.log_softmax(student_logits / config.T, dim=-1),
                             F.softmax(teacher_logits / config.T, dim=-1))
        loss = config.alpha * config.T ** 2 * kl_loss + (1 - config.alpha) * ce_loss
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
        y_pred_class = student_logits.argmax(dim=-1).to(device=torch.device('cpu')).tolist()
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.to(device=torch.device('cpu')).tolist())
    avg_loss = total_loss / total_samples
    acc = accuracy_score(total_labels, total_preds)
    f1_avg = f1_score(total_labels, total_preds, average='macro')
    return avg_loss, acc, f1_avg
def train_student(train_dataloader, dev_dataloader):
    teacher_model = MyBertClassifier().to(config.device)
    teacher_model.load_state_dict(
        torch.load(
            config.bert_model_path,
            weights_only=True,
            map_location=config.device
        )
    )
    teacher_model.eval()
    student_model = MyStudentClassifier().to(config.device)
    ce_loss_fn = nn.CrossEntropyLoss()
    kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_f1 = 0.0
    train_losses = []
    train_accs = []
    train_f1s = []
    val_losses = []
    val_accs = []
    val_f1s = []
    for epoch in range(config.epochs):
        train_loss, train_acc, train_f1 = train_one_epoch(
            train_dataloader,
            teacher_model,
            student_model,
            ce_loss_fn,
            kl_loss_fn,
            optimizer,
        )
        val_loss, val_acc, val_f1 = evaluate(
            dev_dataloader,
            teacher_model,
            student_model,
            ce_loss_fn,
            kl_loss_fn,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(student_model.state_dict(), config.student_model_path)
            print(f"保存最优学生模型到文件: {config.student_model_path}, 验证F1分数: {best_f1:.4f}")
        print(f"epoch: {epoch+1}/{config.epochs} | "
              f"train_loss: {train_loss:.4f} | "
              f"train_acc: {train_acc:.4f} | "
              f"train_f1: {train_f1:.4f} | "
              f"val_loss: {val_loss:.4f} | "
              f"val_acc: {val_acc:.4f} | "
              f"val_f1: {val_f1:.4f}")
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        train_f1s.append(train_f1)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        val_f1s.append(val_f1)
    results = {
        "train_losses": train_losses,
        "train_accs": train_accs,
        "train_f1s": train_f1s,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "val_f1s": val_f1s
    }
    return results
def plot_history(history):
    epochs = range(1, len(history['train_losses'])+1)
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_losses'], label='train_loss')
    plt.plot(epochs, history['val_losses'], label='val_loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    plt.subplot(1, 3, 2)
    plt.plot(epochs, history['train_accs'], label='train_acc')
    plt.plot(epochs, history['val_accs'], label='val_acc')
    plt.title('Acc Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Acc')
    plt.grid(True)
    plt.legend()
    plt.subplot(1, 3, 3)
    plt.plot(epochs, history['train_f1s'], label='train_f1')
    plt.plot(epochs, history['val_f1s'], label='val_f1')
    plt.title('F1 Curve')
    plt.xlabel('Epoch')
    plt.ylabel('F1')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
if __name__ == '__main__':
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()

    print("开始知识蒸馏训练...")
    history = train_student(train_dataloader, dev_dataloader)
    plot_history(history)

    teacher_model = MyBertClassifier().to(config.device)
    teacher_model.load_state_dict(
        torch.load(
            config.bert_model_path,
            weights_only=True,
            map_location=config.device
        )
    )
    teacher_model.eval()

    student_model = MyStudentClassifier().to(config.device)
    student_model.load_state_dict(torch.load(
        config.student_model_path,
        weights_only=True,
        map_location=config.device,
    ))

    test_loss, test_acc, test_f1 = evaluate(
        test_dataloader,
        teacher_model,
        student_model,
        ce_loss_fn=nn.CrossEntropyLoss(),
        kl_loss_fn=nn.KLDivLoss(reduction='batchmean'),
    )
    print(f"测试集Loss: {test_loss:.4f} | "
          f"测试集Acc: {test_acc:.4f} | "
          f"测试集macro-F1: {test_f1:.4f}")







