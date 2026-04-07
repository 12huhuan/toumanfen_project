import pandas as pd
import pickle
from config import Config
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
import warnings
warnings.filterwarnings("ignore")
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.max_columns', None)
config=Config()
with open(config.tfidf_model_path, 'rb') as f:
    tfidf_vectorizer = pickle.load(f)
with open(config.rf_model_path, 'rb') as f:
    rf_model = pickle.load(f)
test_data = pd.read_csv(config.process_test_path)
words=test_data['words']
labels=test_data['label']
features = tfidf_vectorizer.transform(words)
y_pred = rf_model.predict(features)
print(f"准确率为：{accuracy_score(labels, y_pred)}")
print(f"精确率macro为：{precision_score(labels, y_pred, average='macro')}")
print(f"精确率micro为：{precision_score(labels, y_pred, average='micro')}")
print(f"精确率weighted为：{precision_score(labels, y_pred, average='weighted')}")
print(f"召回率macro为：{recall_score(labels, y_pred, average='macro')}")
print(f"召回率micro为：{recall_score(labels, y_pred, average='micro')}")
print(f"召回率weighted为：{recall_score(labels, y_pred, average='weighted')}")
print(f"F1-score macro为：{f1_score(labels, y_pred, average='macro')}")
print(f"F1-score micro为：{f1_score(labels, y_pred, average='micro')}")
print(f"F1-score weighted为：{f1_score(labels, y_pred, average='weighted')}")
print(f"分类评估报告为：\n{classification_report(labels, y_pred)}")
print(f"混淆矩阵为：\n{confusion_matrix(labels, y_pred)}")


