import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from config import Config
from tqdm import tqdm

pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.max_columns', None)
config = Config()
train_data = pd.read_csv(config.process_train_path, encoding='utf-8')
train_words = train_data['words']
train_labels = train_data['label']

with open(config.stopwords_path, 'r', encoding='utf-8') as f:
    stopwords = [line.strip() for line in f if line.strip()]

tfidf_vectorizer = TfidfVectorizer(stop_words=stopwords)
train_features = tfidf_vectorizer.fit_transform(train_words)

x_train, y_train = train_features, train_labels

print("开始训练随机森林模型...")
rf_model = RandomForestClassifier(n_estimators=200)

with tqdm(total=1, desc="模型训练中") as pbar:
    rf_model.fit(x_train, y_train)
    pbar.update(1)


with open(config.tfidf_model_path, 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

with open(config.rf_model_path, 'wb') as f:
    pickle.dump(rf_model, f)

print("\n模型保存完成！")