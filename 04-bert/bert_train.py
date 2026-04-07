"""
演示
    基于预训练BERT模型进行下游文本分类微调的流程
NLP中神经网络训练的工作流：
    1.构建词表/加载分词器
        由bert_tokenizer自带的
    2.准备数据集
        拆分为训练集、验证集、测试集
        构造样本的输入输出, MyDataset类
        DataSet,collate_fn,DataLoader关系:
            Dataset 提供单个样本，collate_fn 将多个样本打包成标准等长批次，Dataloader自动按批次取数据。
        张量 -> 数据集对象 -> 数据加载器
    3.搭建神经网络模型
        预训练BERT，输出hidden_state(表示token语义),pooler_output(池化输出,整个句子的语义表示)
        pooler_output句子表示
        线性层nn.Linear
    4.模型训练 - 训练集 + 验证集
        1.前向传播
        2.计算损失
        3.梯度清零
        4.反向传播
        5.更新参数
    5.模型测试
        1.前向传播
        2.计算损失
        # 3.梯度清零
        # 4.反向传播
        # 5.更新参数
"""

# 导包
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tqdm import tqdm  # 可视化训练过程
import torch  # pytorch框架
import gc
gc.collect()
torch.cuda.empty_cache()  # 如果有GPU
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器模块，提供各种优化器，比如SGD,Adam,AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertTokenizer, BertConfig  # huggingface的transformers框架的具体模型方法
from config import Config  # 自定义的全局配置类
import time
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

# 计算 accuracy准确率 和 F1(精确率和召回率的调和平均)
from sklearn.metrics import accuracy_score, f1_score

import matplotlib.pyplot as plt  # 绘图

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 0.全局配置
# 创建配置对象
config = Config()
print(f"配置对象: {config.__dict__}")
# 创建BERT分词器对象，BERT配置对象
BERT_TOKENIZER = BertTokenizer.from_pretrained(config.bert_path)
BERT_CONFIG = BertConfig.from_pretrained(config.bert_path)


# 1.构建词表/加载分词器
# 由bert_tokenizer自带的
# print(f"BERT词表: {BERT_TOKENIZER.vocab}")
# 2.准备数据集
# 拆分为训练集、验证集、测试集
# 构造样本的输入输出, MyDataset类
# 张量 -> 数据集对象 -> 数据加载器
# 2.1 定义函数，加载数据，返回 (文本,标签索引) 的列表
def load_raw_data(file_path):
    """
    加载数据文件,返回(文本,标签索引)的列表
    :param file_path: 原始文件路径
    :return: 元组列表 [(文本,标签索引), ...]
    """
    # 1.初始化结果列表
    results = []
    # 2.加载原始文件
    with open(file_path, 'r', encoding='utf-8') as f:
        # 1.遍历行,获取每行
        for line in f:
            # 1.去除首尾空白
            line = line.strip()
            # 2.跳过空行
            if not line:
                continue
            # 3.分割文本和标签,分隔符为'\t'
            text, label = line.split('\t')
            # 4.添加元组(文本,标签索引)到结果列表中
            results.append((text, int(label)))
    # 3.返回结果列表
    return results


# 2.2 定于MyDataset类,构造某个样本的输入和输出, 集成torch.utils.data.Dataset
class MyDataset(Dataset):
    """
    自定义数据集类,构造某个样本的输入和输出, 基础torch.utils.data.Dataset
    __init__ :初始化方法, 接收原始数据列表
    __len__ :获取数据集大小, 返回数据集大小
    __getitem__ :获取某个索引的样本, 返回输入和输出
    """

    # 1.定义__init__方法,接收原始数据列表
    def __init__(self, data_list):
        super().__init__()
        # 1.初始化原始数据列表
        self.data_list = data_list

    # 2.定义__len__方法, 返回数据集大小
    def __len__(self):
        return len(self.data_list)

    # 3.定义__getitem__方法,根据索引获取样本
    def __getitem__(self, index):
        text, label = self.data_list[index]
        return text, label

    ...


# Dataset 提供单个样本，collate_fn 将多个样本打包成标准等长批次，Dataloader自动按批次取数据
# 2.3 定义collate_fn方法,负责将一个批次的样本整理为相同长度的样本
# 需要进行: 文本 -> 分词器分词 -> 填充到固定长度 -> 转换为张量
def collate_fn(batch):
    """
    collate函数: 负责将一个批次的样本整理为相同长度的样本
    需要进行: 文本 -> 分词器分词 -> 填充到固定长度 ->转换为张量
    实际流程: 文本 -> BERT分词器分词: input_ids, attention_mask, token_type_ids -> 转换为张量
    :param batch: 一个批次的样本,内容是个列表: [(文本,标签索引)]
    :return: 元组,代表输入张量和标签张量
            input_ids: token id张量,形状为(batch_size, seq_len),包含分词器编码后的输入ID
            attention_mask: attention掩码张量,形状为(batch_size, seq_len),包含attention掩码
            token_type_ids: token类型ID张量,形状为(batch_size, seq_len),包含token类型ID,区分上下句
            labels: 标签张量,形状为(batch_size,),包含标签索引
    """
    # 1.获取当前批次的文本和标签
    texts, labels = zip(*batch)
    # 2.BERT分词器进行编码
    output = BERT_TOKENIZER(
        list(texts),  # 文本列表
        padding=True,  # 填充到当前批次最大长度
        truncation=True,  # 截断到设置最大长度max_len
        max_length=config.max_len,  # 设置的最大长度
        return_tensors='pt'  # 返回张量,pytorch格式
    )
    # 3.获取张量input_ids,attention_mask,token_type_ids
    input_ids = output['input_ids']  # (batch_size, seq_len)
    attention_mask = output['attention_mask']
    token_type_ids = output['token_type_ids']
    # 4.获取标签张量 labels
    labels = torch.tensor(labels, dtype=torch.int64)
    # 5.返回输入张量和标签张量
    return input_ids, attention_mask, labels


# 2.4 构建数据加载器
def build_dataloader():
    # 1.加载数据集
    train_data = load_raw_data(config.train_path)
    dev_data = load_raw_data(config.dev_path)
    test_data = load_raw_data(config.test_path)
    # 2.创建数据集对象
    train_dataset = MyDataset(train_data)
    dev_dataset = MyDataset(dev_data)
    test_dataset = MyDataset(test_data)
    # 3.构建数据加载器对象
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,  # 批次处理方法,负责将一个批次的样本整理为相同长度的样本
    )
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,  # 批次处理方法,负责将一个批次的样本整理为相同长度的样本
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,  # 批次处理方法,负责将一个批次的样本整理为相同长度的样本
    )
    return train_dataloader, dev_dataloader, test_dataloader


# 3.搭建神经网络模型
# 预训练BERT，输出hidden_state(表示token语义),pooler_output(池化输出,整个句子的语义表示)
# pooler_output句子表示
# 线性层nn.Linear
class MyBertClassifier(nn.Module):
    """
    基于预训练BERT模型的下游分类模型
    输入:
        input_ids: 输入的token id张量, (batch_size, seq_len) seq_len是当前批次的最大长度
        attention_mask: 注意力掩码张量. (batch_size,seq_len)
    返回:
        logits: 预测分数, (batch_size,num_classes)
    """

    # 1.定义__init__方法, 初始化BERT模型和线性层
    def __init__(self):
        super().__init__()
        # 1.初始化预训练BERT模型
        self.bert = BertModel.from_pretrained(config.bert_path)
        # 2.初始化线性层,输出层,输入维度为768,输出维度为类别数量10
        self.linear1 = nn.Linear(BERT_CONFIG.hidden_size, len(config.id2class))


    # 2.定义forword方法
    def forward(self, input_ids, attention_mask):
        # input_ids: 输入的token id张量, (batch_size, seq_len) seq_len是当前批次的最大长度
        # attention_mask: 注意力掩码张量. (batch_size,seq_len)
        # 1.输入BERT模型,获取输出
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # output: last_hidden_state(batch_size,seq_len,d_model), pooler_output(batch_size,d_model)
        # 2.获取池化输出pooler_output,作为句子表示
        pooler_output = output['pooler_output']  # (batch_size, d_model)
        # 3.输入线性层,获取预测分数logits
        logits = self.linear1(pooler_output)  # (batch_size, num_classes)
        # 返回预测分数logits
        return logits
        ...


# 4.模型训练
# 4.1 训练一个轮次的函数
def train_one_epoch(
        model,
        train_dataloader,
        loss_fn,
        optimizer,
        scheduler=None,  # 添加 scheduler 参数
        epoch=None,  # 添加 epoch 用于日志
):
    """
    训练一个轮次的函数,返回训练损失,准确率,F1分数
    :param model: 模型对象
    :param train_dataloader: 训练数据加载器对象
    :param loss_fn: 损失函数对象
    :param optimizer: 优化器对象
    :return: 训练损失,准确率,F1分数
    """
    # 1.设置为训练模式
    model.train()
    # 2.初始化总损失,总样本数,预测结果列表,真实标签列表
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    # 3.遍历数据加载器,进行分批训练
    # 添加进度条显示学习率
    progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}" if epoch else "Training")

    for batch in progress_bar:
        input_ids, attention_mask, labels = [x.to(config.device) for x in batch]

        logits = model(input_ids, attention_mask)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 更新学习率调度器
        if scheduler is not None:
            scheduler.step()

        # 记录结果
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
        y_pred_class = logits.argmax(dim=-1).cpu().tolist()
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.cpu().tolist())

        # 更新进度条显示当前学习率
        if scheduler is not None:
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{current_lr:.2e}'
            })

    avg_loss = total_loss / total_samples
    acc = accuracy_score(total_labels, total_preds)
    f1_avg = f1_score(total_labels, total_preds, average='macro')

    return avg_loss, acc, f1_avg


# 4.2 模型评估
@torch.no_grad()  # 关闭梯度计算,节省内存
def evaluate(
        model,
        dev_dataloader,
        loss_fn,
):
    """
    模型评估,返回验证损失,准确率,F1分数
    :param model: 模型对象
    :param dev_dataloader: 验证数据加载器对象
    :param loss_fn: 损失函数对象
    :return: 验证损失,准确率,F1分数
    """
    # 1.设置为评估模式
    model.eval()
    # 2.初始化总损失,总样本数,预测结果列表,真实标签列表
    total_loss = 0.0
    total_samples = 0
    total_preds = []
    total_labels = []
    # 3.遍历数据加载器,进行分批验证
    for batch in tqdm(dev_dataloader, desc="Evaluating"):
        # batch: {input_ids, attention_mask, labels}, labels是真实标签索引
        # input_ids: (batch_size, seq_len), seq_len是当前批次的最大长度
        # attention_mask: (batch_size,seq_len)
        # labels: (batch_size,)
        # 0.迁移数据到设备
        input_ids, attention_mask, labels = [x.to(config.device) for x in batch]
        # 1.前向传播
        logits = model(input_ids, attention_mask)
        # 2.计算损失
        loss = loss_fn(logits, labels)
        # # 3.梯度清零
        # optimizer.zero_grad()
        # # 4.反向传播
        # loss.backward()
        # # 5.更新参数
        # optimizer.step()
        # 6.记录结果
        # loss是平均损失,item用于将其从列表中取出值,*input_ids.size(0)拿到当前批次的样本数,相乘得到这批样本的总损失
        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)
        y_pred_class = logits.argmax(dim=-1).to(
            device=torch.device("cpu")).tolist()  # 得到每个句子最大预测概率的类别(batch_size,)为了从张量转为list列表,迁移到cpu上
        total_preds.extend(y_pred_class)
        total_labels.extend(labels.to(device=torch.device("cpu")).tolist())
        ...
    # 4.计算 平均损失,准确率,f1分数
    avg_loss = total_loss / total_samples
    acc = accuracy_score(total_labels, total_preds)
    # macro-f1: 宏平均f1,计算所有类别的f1分数,然后求平均,结果为macro-f1
    f1_avg = f1_score(total_labels, total_preds, average='macro')
    return avg_loss, acc, f1_avg


# 4.3 训练主函数
def train():
    # 1.创建数据加载器对象
    train_dataloader, dev_dataloader, _ = build_dataloader()

    # 2.创建模型对象
    model = MyBertClassifier().to(config.device)

    # 3.定义损失函数和优化器
    loss_fn = nn.CrossEntropyLoss()

    # 使用 AdamW 优化器（比 Adam 更适合 Transformer）
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay
    )

    # ========== 4. 创建学习率调度器 ==========
    # 计算总训练步数
    total_steps = len(train_dataloader) * config.epochs
    warmup_steps = int(total_steps * config.warmup_ratio)

    print(f"总训练步数: {total_steps}")
    print(f"预热步数: {warmup_steps}")

    # 选择调度器类型
    if config.scheduler_type == 'linear':
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    elif config.scheduler_type == 'cosine':
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    else:
        scheduler = None

    # 5.初始化训练指标
    best_f1 = 0.0
    train_losses, train_accs, train_f1s = [], [], []
    val_losses, val_accs, val_f1s = [], [], []

    # 6.开始训练
    for epoch in range(config.epochs):
        # 训练一个轮次（传入 scheduler 和 epoch）
        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_dataloader,
            loss_fn,
            optimizer,
            scheduler=scheduler,  # 传入调度器
            epoch=epoch  # 传入当前轮次
        )

        # 评估当前模型
        val_loss, val_acc, val_f1 = evaluate(
            model,
            dev_dataloader,
            loss_fn,
        )

        # 保存最优模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), config.bert_model_path)
            print(f"保存最优模型到文件:{config.bert_model_path},验证f1分数{best_f1:.4f}")

        # 打印训练指标
        print(f"epoch:{epoch + 1}/{config.epochs} | "
              f"train_loss:{train_loss:.4f} | "
              f"train_acc:{train_acc:.4f} | "
              f"train_f1:{train_f1:.4f} | "
              f"val_loss:{val_loss:.4f} | "
              f"val_acc:{val_acc:.4f} | "
              f"val_f1:{val_f1:.4f} | "
              f"lr:{optimizer.param_groups[0]['lr']:.2e}")

        # 记录指标
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        train_f1s.append(train_f1)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        val_f1s.append(val_f1)

    # 返回结果
    result = {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'train_f1s': train_f1s,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'val_f1s': val_f1s,
    }
    return result


def plot_lr_schedule():
    """可视化学习率变化曲线"""
    # 模拟训练步数
    total_steps = 1000
    warmup_steps = int(total_steps * 0.1)

    # 创建虚拟优化器
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.randn(1))], lr=2e-5)

    # 线性调度
    scheduler_linear = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # 余弦调度
    scheduler_cosine = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    # 记录学习率
    lrs_linear, lrs_cosine = [], []
    for step in range(total_steps):
        scheduler_linear.step()
        scheduler_cosine.step()
        lrs_linear.append(optimizer.param_groups[0]['lr'])
        lrs_cosine.append(optimizer.param_groups[0]['lr'])

    # 绘图
    plt.figure(figsize=(10, 5))
    plt.plot(lrs_linear, label='Linear', linewidth=2)
    plt.plot(lrs_cosine, label='Cosine', linewidth=2)
    plt.axvline(x=warmup_steps, color='r', linestyle='--', label='Warmup End')
    plt.xlabel('Training Steps')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Scheduler Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()

# 4.4 绘制训练曲线
def plot_history(history):
    # 1.设置x轴刻度，epoch轮次
    epochs = range(1, len(history['train_losses']) + 1)
    # 2.设置画布大小
    plt.figure(figsize=(15, 10))
    # 3.绘制loss曲线
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history['train_losses'], label='train_losses')
    plt.plot(epochs, history['val_losses'], label='val_losses')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()
    # 4.绘制acc曲线
    plt.subplot(2, 2, 2)
    plt.plot(epochs, history['train_accs'], label='train_accs')
    plt.plot(epochs, history['val_accs'], label='val_accs')
    plt.title('Acc Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Acc')
    plt.grid(True)
    plt.legend()
    # 5.绘制f1曲线
    plt.subplot(2, 2, 3)
    plt.plot(epochs, history['train_f1s'], label='train_f1s')
    plt.plot(epochs, history['val_f1s'], label='val_f1s')
    plt.title('F1 Curve')
    plt.xlabel('Epoch')
    plt.ylabel('F1')
    plt.grid(True)
    plt.legend()

    # 优化布局并显示
    plt.tight_layout()
    plt.show()


# 测试
if __name__ == '__main__':
    # 1.加载数据集
    train_data = load_raw_data(config.train_path)
    dev_data = load_raw_data(config.dev_path)
    test_data = load_raw_data(config.test_path)
    # print(f"训练集大小: {len(train_data)}")
    # print(f"验证集大小: {len(dev_data)}")
    # print(f"测试集大小: {len(test_data)}")
    # # 2.创建数据集对象
    train_dataset = MyDataset(train_data)
    dev_dataset = MyDataset(dev_data)
    test_dataset = MyDataset(test_data)
    # print(f"训练集大小: {len(train_dataset)}")
    # print(f"验证集大小: {len(dev_dataset)}")
    # print(f"测试集大小: {len(test_dataset)}")
    # # 3.创建数据加载器对象
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    # print(f"训练集加载器大小: {len(train_dataloader)}")
    # print(f"验证集加载器大小: {len(dev_dataloader)}")
    # print(f"测试集加载器大小: {len(test_dataloader)}")
    # 4.创建模型对象
    model = MyBertClassifier().to(config.device)
    # print(model)
    # 5.模型训练
    results = train()
    plot_history(results)
    plot_lr_schedule()
    # 6.模型测试
    # 加载模型文件
    model.load_state_dict(torch.load(
        config.bert_model_path,  # 本地保存的预训练BERT下游分类模型文件路径
        weights_only=True,  # 只加载权重数据，不加载任何可执行对象，更安全，更适合模型部署
        map_location=config.device,  # 将模型加载到指定设备上,自动适配CPU或GPU,对于同一台机器可以,但是迁移到其他机器可能报错
    ))
    test_loss, test_acc, test_f1 = evaluate(model, test_dataloader, loss_fn=nn.CrossEntropyLoss())
    print(f"测试集损失: {test_loss:.4f}, 测试集准确率: {test_acc:.4f}, 测试集F1分数: {test_f1:.4f}")
