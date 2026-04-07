import fasttext
from config import Config
config = Config()
model=fasttext.train_supervised(
    input=config.char_train_path,
    dim=10,
    wordNgrams=1,
    epoch=5,
    lr=0.1
)
model.save_model(config.ft_model_path.replace(".bin", "_word_1.bin"))
result=model.test(config.char_test_path)
print(f"评估结果(样本数, 精确率P, 召回率R): {result}")
f1_score=2*result[1]*result[2]/(result[1]+result[2]) if (result[1]+result[2])>0 else 0
print(f"F1-score(micro): {f1_score:.4f}")
print(f"词向量: {model.get_word_vector('海')}")
print(f"类别标签: {model.get_labels()}")
print(f"词表里的词: {model.get_words(include_freq=True)}")
print(f"词表大小: {len(model.get_words())}")
