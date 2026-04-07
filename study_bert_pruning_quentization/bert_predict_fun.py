import time
import torch
import torch.nn as nn
from config import Config
from bert_train import MyBertClassifier, BERT_MODEL, BERT_CONFIG
from transformers import BertTokenizer
import copy

config = Config()
BERT_TOKENIZER = BertTokenizer.from_pretrained(config.bert_path)

# 创建独立的剪枝模型实例
pruning_bert_model = copy.deepcopy(BERT_MODEL)
pruning_classifier = MyBertClassifier.__new__(MyBertClassifier)
nn.Module.__init__(pruning_classifier)
pruning_classifier.bert = pruning_bert_model
pruning_classifier.linear1 = nn.Linear(BERT_CONFIG.hidden_size, len(config.id2class))
pruning_classifier = pruning_classifier.to(config.device)
pruning_classifier.load_state_dict(torch.load(
    config.bert_pruning_path,
    weights_only=True,
    map_location=config.device,
))

# 创建独立的量化模型实例
quantization_bert_model = copy.deepcopy(BERT_MODEL)
quantization_classifier = MyBertClassifier.__new__(MyBertClassifier)
nn.Module.__init__(quantization_classifier)
quantization_classifier.bert = quantization_bert_model
quantization_classifier.linear1 = nn.Linear(BERT_CONFIG.hidden_size, len(config.id2class))
quantization_classifier.load_state_dict(torch.load(
    config.bert_model_path,
    weights_only=True,
    map_location=torch.device('cpu'),
))
quantization_classifier.eval()
quantization_classifier = torch.quantization.quantize_dynamic(
    quantization_classifier,
    {nn.Linear},
    dtype=torch.qint8
)

def predict_pruning(data):
    pruning_classifier.eval()
    with torch.no_grad():
        text = data["text"]
        output = BERT_TOKENIZER(
            [text],
            padding=True,
            truncation=True,
            max_length=config.max_len,
            return_tensors='pt',
        )
        input_ids = output['input_ids'].to(config.device)
        attention_mask = output['attention_mask'].to(config.device)
        logits = pruning_classifier(input_ids, attention_mask)
        y_pred_class = config.id2class[logits.argmax(dim=-1).item()]
        data["pred_class"] = y_pred_class
    return data

def predict_quantization(data):
    quantization_classifier.eval()
    with torch.no_grad():
        text = data["text"]
        output = BERT_TOKENIZER(
            [text],
            padding=True,
            truncation=True,
            max_length=config.max_len,
            return_tensors='pt',
        )
        input_ids = output['input_ids']
        attention_mask = output['attention_mask']
        logits = quantization_classifier(input_ids, attention_mask)
        y_pred_class = config.id2class[logits.argmax(dim=-1).item()]
        data["pred_class"] = y_pred_class
    return data

if __name__ == '__main__':
    data = {"text": "不知道为什么，今天香香不爱说话, 感觉有点不对劲，可能是生病了吧？"}
    
    result1 = predict_pruning(data.copy())
    print(f"剪枝模型结果: {result1}")
    start = time.time()
    for i in range(100):
        predict_pruning(data.copy())
    end = time.time()
    print(f"剪枝模型推理延迟：{(end - start) / 100*1000:.5f}ms")
    
    result2 = predict_quantization(data.copy())
    print(f"量化模型结果: {result2}")
    start = time.time()
    for i in range(100):
        predict_quantization(data.copy())
    end = time.time()
    print(f"量化模型推理延迟：{(end - start) / 100*1000:.5f}ms")