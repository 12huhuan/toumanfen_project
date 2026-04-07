import time
import torch
from config import Config
from bert_train import MyBertClassifier
from student_train import MyStudentClassifier
from transformers import BertTokenizer

config = Config()
bert_tokenizer = BertTokenizer.from_pretrained(config.bert_path)
teacher_model = MyBertClassifier().to(config.device)
teacher_model.load_state_dict(torch.load(
    config.bert_model_path,
    weights_only=True,
    map_location=config.device
))
student_model = MyStudentClassifier().to(config.device)
student_model.load_state_dict(torch.load(
    config.student_model_path,
    weights_only=True,
    map_location=config.device
))

def predict_fun1(data_dict):
    teacher_model.eval()
    with torch.no_grad():
        text = data_dict['text']
        output = bert_tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=config.max_len,
            return_tensors='pt',
        )
        input_ids = output['input_ids'].to(config.device)
        attention_mask = output['attention_mask'].to(config.device)
        logits = teacher_model(input_ids, attention_mask)
        y_pred_class = config.id2class[logits.argmax(dim=-1).item()]
        data_dict['pred_class'] = y_pred_class
    return data_dict

def predict_fun2(data_dict):
    student_model.eval()
    with torch.no_grad():
        text = data_dict['text']
        output = bert_tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=config.max_len,
            return_tensors='pt',
        )
        input_ids = output['input_ids'].to(config.device)
        attention_mask = output['attention_mask'].to(config.device)
        logits = student_model(input_ids, attention_mask)
        y_pred_class = config.id2class[logits.argmax(dim=-1).item()]
        data_dict['pred_class'] = y_pred_class
    return data_dict

if __name__ == '__main__':
    data_dict = {"text": "马上就要放假啦，我十分开心"}
    result = predict_fun1(data_dict)
    print(result)
    start = time.time()
    for i in range(100):
        predict_fun1(data_dict)
    end = time.time()
    print(f"推理延迟：{(end - start) / 100 *1000:.5f}ms")
    result = predict_fun2(data_dict)
    print(result)
    start = time.time()
    for i in range(100):
        predict_fun2(data_dict)
    end = time.time()
    print(f"推理延迟：{(end - start) / 100*1000:.5f}ms")