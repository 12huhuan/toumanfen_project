import time
import torch
from config import Config
from bert_train import MyBertClassifier
from transformers import BertTokenizer
config=Config()
BERT_TOKENIZER=BertTokenizer.from_pretrained(config.bert_path)
model=MyBertClassifier().to(config.device)
model.load_state_dict(torch.load(
    config.bert_model_path,
    weights_only=True,
    map_location=config.device,
     )
)
@torch.no_grad()
def predict_fun(data):
    model.eval()
    text=data["text"]
    output=BERT_TOKENIZER([text],
                        padding="max_length",
                        truncation=True,
                        max_length=config.max_len*4,
                        return_tensors="pt")
    logits=model(
        input_ids=output["input_ids"].to(config.device),
        attention_mask=output["attention_mask"].to(config.device),
    )
    y_pred_class=torch.argmax(logits,dim=-1).item()
    data["pred_class"]=config.id2class[y_pred_class]
    return data
if __name__ == '__main__':
    data = {
        "text": "不知道为什么，今天香香不爱说话, 感觉有点不对劲，可能是生病了吧？"
    }
    result = predict_fun(data)
    print(result)

