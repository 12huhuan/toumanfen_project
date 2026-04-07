import jieba
from config import Config
import pickle
import time
import warnings
warnings.filterwarnings("ignore")

config=Config()
with open(config.tfidf_model_path, 'rb') as f:
    tfidf_vectorizer = pickle.load(f)
with open(config.rf_model_path, 'rb') as f:
    rf_model = pickle.load(f)
def predict_fun(data):
    words=''.join(jieba.lcut(data["text"]))
    features = tfidf_vectorizer.transform([words])
    y_pred = rf_model.predict(features)[0]
    with open(config.class_path, 'r', encoding='utf-8') as f:
        class_list = [line.strip() for line in f if line.strip()]
        id2class = {i: class_name for i, class_name in enumerate(class_list)}
        pred_class = id2class[y_pred]
        data["pred_class"] = pred_class
        return data
if __name__ == '__main__':
    data = {"text": "胡佰不爱学习"}
    start_time=time.time()
    result = predict_fun(data)
    print(result)
    end_time=time.time()
    print(f"推理延迟为：{(end_time-start_time)/100*1000:.2f}ms")


