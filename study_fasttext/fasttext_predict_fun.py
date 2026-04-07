
import fasttext
import time
from config import Config

import warnings
warnings.filterwarnings("ignore")

config = Config()
model = fasttext.load_model(config.ft_model_path.replace(".bin", "_char_2.bin"))
def predict_fun(data):
    text = data["text"]
    split_text = " ".join(list(text))
    y_pred = model.predict(split_text)
    y_pred = y_pred[0][0].replace("__label__", "")
    data["pred_class"] = y_pred
    return data

if __name__ == '__main__':
    data = {"text": "恒指下午跌幅收窄 可留意牛64357熊65110"}
    result = predict_fun(data)
    print(result)
    start_time = time.time()
    for i in range(100):
        result = predict_fun(data)
    end_time = time.time()
    print(f"推理延迟为：{(end_time - start_time) / 100 * 1000:.2f}ms")