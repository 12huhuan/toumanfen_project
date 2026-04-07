# Please install OpenAI SDK first: `pip3 install openai`
import os
from openai import OpenAI   # 安装openai: pip install openai
# 0.加载环境变量，使用dotenv库: pip install dotenv
from dotenv import load_dotenv
load_dotenv()

# 定义函数，调用DeepSeek API获取回复
def call_deepseek_api(user_prompt, system_prompt="You are a helpful assistant"):
    # 1.创建OpenAI客户端，使用环境变量中的API Key
    client = OpenAI(
        api_key=os.environ.get('DEEPSEEK_API_KEY'),
        base_url="https://api.deepseek.com")

    # 2.调用聊天接口，发送消息并获取回复
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=False
    )

    return response.choices[0].message.content

# 测试
if __name__ == "__main__":
    result = call_deepseek_api("我是飞哥，是一名AI讲师，帮我写一首赞美自己的诗歌，注意我很帅")
    print(result)
    result = call_deepseek_api("你写的诗歌太好了，我看了睡不着，帮我写一首安眠曲，就像妈妈在身边讲故事")
    print(result)
    ...