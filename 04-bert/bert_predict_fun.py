"""
演示
     基于预训练BERT模型的下游分类微调模型的模型预测
"""

# 导包
import time
import torch
from config import Config
from bert_train import MyBertClassifier
from transformers import BertTokenizer

# 1.创建配置对象
config = Config()
# 2.加载模型
model = MyBertClassifier().to(config.device)
# 加载模型文件
model.load_state_dict(torch.load(
    config.bert_model_path,  # 本地保存的预训练BERT下游分类模型文件路径
    weights_only=True,  # 只加载权重数据，不加载任何可执行对象，更安全，更适合模型部署
    map_location=config.device,  # 将模型加载到指定设备上,自动适配CPU或GPU,对于同一台机器可以,但是迁移到其他机器可能报错
))
# 3.初始化分词器
BERT_TOKENIZER = BertTokenizer.from_pretrained(config.bert_path)
# 4.模型预测函数
@torch.no_grad()
def predict_fun(data):
    """
    预测函数, 输入文本字典, 返回带有预测结果的字典{text}
    :param data: 文本字典{text:"文本内容"}
    :return: 带有预测结果的字典{text:"文本内容",pred_class:"预测类别名称"}
    """
    # 1.设为评估模式
    model.eval()
    # 2.获取输入文本
    text = data["text"]
    # 3.分词器编码,获取input_ids, attention_mask, token_type_ids(这里不用它,它是区分句子上下句的)
    output = BERT_TOKENIZER(
        [text], # 输入文本列表
        padding = True, # 填充到当前批次的最大长度
        truncation = True, # 截断到最大长度max_length
        max_length = config.max_len*4, # 最大长度
    )
    # 4.bert下游分类模型的预测
    logits = model(
        input_ids = torch.tensor(output["input_ids"]).to(config.device),
        attention_mask = torch.tensor(output["attention_mask"]).to(config.device)
    )   # (batch_size, num_labels)
    # 5.获取预测类别
    y_pred_class = torch.argmax(logits, dim=-1).item() # (B,)
    y_pred_class = config.id2class[y_pred_class]
    # 6.返回结果
    data["pred_class"] = y_pred_class
    return data

if __name__ == '__main__':
    # 1.测试文本
    data = {
        "text": "感觉不对劲,是生病了吗",
    }
    # 2.进行预测
    result = predict_fun(data)
    print(result)
    # 计算推理延迟
    start = time.time()
    for i in range(100):
        result = predict_fun(data)
    end = time.time()
    print(f"推理延迟:{(end-start)/100 * 1000:.5f}ms")
    ...












