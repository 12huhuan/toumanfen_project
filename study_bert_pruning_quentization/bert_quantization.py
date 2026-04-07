import torch
from torch import nn
from config import Config
from bert_train import MyBertClassifier, evaluate, build_dataloader
print("当前量化引擎:", torch.backends.quantized.engine)
config = Config()
train_dataloader, dev_dataloader, test_dataloader = build_dataloader()

model = MyBertClassifier()
model = model.to(torch.device("cpu"))

model.load_state_dict(
    torch.load(
        config.bert_model_path,
        weights_only=True,
        map_location=torch.device("cpu")
    )
)
test_loss, test_acc, test_f1 = evaluate(
    model, test_dataloader,loss_fn=nn.CrossEntropyLoss()
)
print("原始模型性能:", test_loss, test_acc, test_f1)
model.eval()
quantized_model=torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)
test_loss, test_acc, test_f1 = evaluate(
    quantized_model, test_dataloader,loss_fn=nn.CrossEntropyLoss()
)
print("量化后模型性能:", test_loss, test_acc, test_f1)
torch.save(quantized_model.state_dict(), config.bert_quantization_path)
print("保存量化模型到：", config.bert_quantization_path)



