from config import Config
config=Config()
# 在您的电脑上运行这段代码
# input_file = config.train_path  # 您的原始文件路径
# output_file = config.train_path
def data_process(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    with open(file_path, 'w', encoding='utf-8') as f:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split('_!_')
            if len(parts) == 5:
                text = parts[3].replace('\t', ' ')  # 文本内容
                label = parts[1]                   # 标签索引
                f.write(f"{text}\t{label}\n")

    print(f"处理完成！保存至: {file_path}")

if __name__ == '__main__':
    data_process(config.train_path)
    data_process(config.dev_path)
    data_process(config.test_path)