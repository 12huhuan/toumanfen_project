import pandas as pd
import jieba
from config import Config
import matplotlib.pyplot as plt
config = Config()
def process_data(data_path, save_path):
    data=pd.read_csv(data_path,sep='\t',names=['text','label'])
    def cut_words(sentence):
        return " ".join(jieba.lcut(sentence))
    data['words']=data['text'].apply(cut_words)
    def get_seq_len(sentence):
        return len(jieba.lcut(sentence))
    data['seq_len']=data['text'].apply(get_seq_len)
    print(data.head())
    data['seq_len'].hist()
    plt.show()
    print(data['seq_len'].describe())
    data.to_csv(save_path,index=False)
process_data(config.train_path,config.process_train_path)
process_data(config.dev_path,config.process_dev_path)
process_data(config.test_path,config.process_test_path)