"""
实现一个streamlit框架的web前端
需要安装streamlit库: pip install streamlit
"""

# 导包
import streamlit as st
import requests
import time
# from config import Config

# 0.创建配置对象
# config = Config()

# 设置页面配置
st.set_page_config(
    page_title="投满分项目 - LLM文本分类",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS样式
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .input-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    .result-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        margin-top: 1.5rem;
    }
    .model-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    .model-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.15);
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin-top: 1rem;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 5px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 主标题部分
st.markdown('<div class="main-header">', unsafe_allow_html=True)
st.title("投满分项目")
st.subheader("LLM文本分类预测系统")
st.markdown('</div>', unsafe_allow_html=True)

# 输入文本部分
st.markdown('<div class="input-section">', unsafe_allow_html=True)
st.markdown("## 输入文本")
text = st.text_area(
    "请输入需要分类的文本：",
    height=150,
    placeholder="例如：这是一个关于机器学习的文本..."
)
st.markdown('</div>', unsafe_allow_html=True)

# 模型预测部分
st.markdown("## 模型预测")
st.markdown('<div class="model-card">', unsafe_allow_html=True)
st.markdown("### DeepSeek LLM 模型")
st.markdown("基于大型语言模型的文本分类")
if st.button("开始预测 - DeepSeek", key="deepseek_model"):
    if text.strip():
        try:
            # 0.记录开始时间
            start_time = time.time()
            # 1.使用requests来发送请求体
            url = f"http://127.0.0.1:5000/predict"
            data = {"text": text}
            r = requests.post(url, json=data)
            # 2.打印结果
            print(f"预测结果：{r.json()}")
            total_time = (time.time() - start_time)*1000
            # 3.在前端界面显示预测结果
            st.markdown('<div class="success-message">', unsafe_allow_html=True)
            st.success(f"预测结果：{r.json()['pred_class']} | "
                       f"推理时长：{total_time:.2f}ms")
            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.markdown('<div class="error-message">', unsafe_allow_html=True)
            st.error(f"出问题了,请联系管理员!")
            print(f"出问题了,请联系管理员, {e}!")
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("请输入文本后再进行预测")
st.markdown('</div>', unsafe_allow_html=True)

# 模型信息部分
st.markdown("## 模型信息")
st.markdown('<div class="result-card">', unsafe_allow_html=True)
st.markdown("### DeepSeek LLM 模型特点")
st.markdown("- 基于大型语言模型，具有强大的语义理解能力")
st.markdown("- 能够处理复杂的文本分类任务")
st.markdown("- 推理速度相对较慢，但准确性较高")
st.markdown('</div>', unsafe_allow_html=True)

# 页脚信息
st.markdown("---")
st.markdown("### 关于系统")
st.markdown("本系统基于DeepSeek LLM模型实现文本分类。")
st.markdown("© 2026 投满分项目")
