import fasttext
import jieba
from config import Config

config = Config()
def process_data(data_path, save_path, is_char=True):
    with open(data_path, 'r', encoding='utf-8') as f:
        with open(save_path, 'w', encoding='utf-8') as fw:
            for line in f:
                line=line.strip()
                text, label = line.split('\t')
                label_name = config.id2class[int(label)]
                if is_char:
                    split_text = " ".join(list(text))
                else:
                    split_text = " ".join(jieba.lcut(text))
                fasttext_line = f"__label__{label_name} {split_text}\n"
                fw.write(fasttext_line)
if __name__ == '__main__':
    process_data(config.train_path, config.char_train_path, is_char=True)
    process_data(config.train_path, config.word_train_path, is_char=False)
    process_data(config.dev_path, config.char_dev_path, is_char=True)
    process_data(config.dev_path, config.word_dev_path, is_char=False)
    process_data(config.test_path, config.char_test_path, is_char=True)
    process_data(config.test_path, config.word_test_path, is_char=False)

