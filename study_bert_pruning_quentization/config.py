import os
import warnings
import torch

warnings.filterwarnings("ignore")

class Config():
    def __init__(self):
        self.root_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "study_source")
        self.train_path = os.path.join(self.root_path, "data", "train.txt")
        self.dev_path = os.path.join(self.root_path, "data", "dev.txt")
        self.test_path = os.path.join(self.root_path, "data", "test.txt")
        self.stopwords_path = os.path.join(self.root_path, "data", "stopwords.txt")
        self.class_path = os.path.join(self.root_path, "data", "class.txt")
        self.process_train_path = os.path.join(self.root_path, "data", "process_train.csv")
        self.process_dev_path = os.path.join(self.root_path, "data", "process_dev.csv")
        self.process_test_path = os.path.join(self.root_path, "data", "process_test.csv")
        self.char_train_path = os.path.join(self.root_path, "data", "char_train.txt")
        self.char_dev_path = os.path.join(self.root_path, "data", "char_dev.txt")
        self.char_test_path = os.path.join(self.root_path, "data", "char_test.txt")
        self.word_train_path = os.path.join(self.root_path, "data", "word_train.txt")
        self.word_dev_path = os.path.join(self.root_path, "data", "word_dev.txt")
        self.word_test_path = os.path.join(self.root_path, "data", "word_test.txt")
        os.makedirs(os.path.join(self.root_path, "save_model"), exist_ok=True)
        self.rf_model_path = os.path.join(self.root_path, "save_model", "rf_model.pkl")
        self.tfidf_model_path = os.path.join(self.root_path, "save_model", "tfidf_model.pkl")
        self.ft_model_path = os.path.join(self.root_path, "save_model", "ft_model.bin")
        os.makedirs(os.path.join(self.root_path, "result"), exist_ok=True)
        self.model_predict_result = os.path.join(self.root_path, "result", "model_predict_result.txt")
        self.api_host = "127.0.0.1"
        self.api_port = 5000
        with open(self.class_path, 'r', encoding='utf-8') as f:
            class_list = [line.strip() for line in f if line.strip()]
        self.id2class = {i: class_name for i, class_name in enumerate(class_list)}
        self.bert_path = os.path.join(self.root_path, "trained-model", "bert-base-chinese")
        self.bert_model_path = os.path.join(self.root_path, "save_model", "bert_model.pt")
        self.bert_quantization_path = os.path.join(self.root_path, "save_model", "bert_quantization.pt")
        self.student_model_path = os.path.join(self.root_path, "save_model", "student_model.pt")
        self.bert_pruning_path = os.path.join(self.root_path, "save_model", "bert_pruning.pt")
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )
        self.epochs = 5
        self.batch_size = 64
        self.lr = 2e-5
        self.max_len = 32
        self.weight_decay = 1e-2
        self.alpha = 0.7
        self.T = 4.0

if __name__ == "__main__":
    config = Config()
    print("根路径:", config.root_path)
    print("训练数据路径:", config.train_path)
    print("验证数据路径:", config.dev_path)
    print("测试数据路径:", config.test_path)
    print("停用词文件路径:", config.stopwords_path)
    print("类别文件路径:", config.class_path)
    print(f"处理后的训练数据路径: {config.process_train_path}")
    print(f"服务器地址: api_host: {config.api_host} | 端口号:{config.api_port}")
    print(f"类别索引-名称的映射字典: {config.id2class}")
