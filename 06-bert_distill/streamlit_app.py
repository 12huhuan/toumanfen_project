"""
实现一个streamlit框架的web前端
安装streamlit： pip install streamlit
"""
# 导包
import streamlit as st
import requests
import time
from config import Config
config = Config()

# 设置页面配置
st.set_page_config(
    page_title="投满分项目 - 文本分类",
    page_icon="📝",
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
    .button-container {
        display: flex;
        gap: 1rem;
        justify-content: center;
        margin-top: 1.5rem;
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
st.subheader("文本分类预测系统")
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
col1, col2 = st.columns(2)

# 教师模型预测
with col1:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown("### BERT 教师模型")
    st.markdown("高精度文本分类模型")
    if st.button("开始预测 - 教师模型", key="teacher_model"):
        if text.strip():
            start = time.time()
            try:
                url1 = f"http://{config.api_host}:{config.api_port}/predict1"
                r = requests.post(url1, json={"text": text})
                total_time = (time.time() - start)*1000
                st.markdown('<div class="success-message">', unsafe_allow_html=True)
                st.success(f"预测结果：{r.json()['pred_class']}，耗时：{total_time:.2f}ms")
                st.markdown('</div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown('<div class="error-message">', unsafe_allow_html=True)
                st.error(f"出问题了,请联系管理员!")
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("请输入文本后再进行预测")
    st.markdown('</div>', unsafe_allow_html=True)

# 学生模型预测
with col2:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    st.markdown("### BERT 蒸馏学生模型")
    st.markdown("高效轻量级文本分类模型")
    if st.button("开始预测 - 学生模型", key="student_model"):
        if text.strip():
            start = time.time()
            try:
                url2 = f"http://{config.api_host}:{config.api_port}/predict2"
                r = requests.post(url2, json={"text": text})
                total_time = (time.time() - start)*1000
                st.markdown('<div class="success-message">', unsafe_allow_html=True)
                st.success(f"预测结果：{r.json()['pred_class']}，耗时：{total_time:.2f}ms")
                st.markdown('</div>', unsafe_allow_html=True)
            except Exception as e:
                st.markdown('<div class="error-message">', unsafe_allow_html=True)
                st.error(f"出问题了,请联系管理员!")
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("请输入文本后再进行预测")
    st.markdown('</div>', unsafe_allow_html=True)

# 模型对比部分
st.markdown("## 模型对比")
st.markdown('<div class="result-card">', unsafe_allow_html=True)
st.markdown("| 模型 | 特点 | 适用场景 |")
st.markdown("|------|------|----------|")
st.markdown("| BERT 教师模型 | 高精度，推理速度较慢 | 对精度要求高的场景 |")
st.markdown("| BERT 蒸馏学生模型 | 推理速度快，精度略低 | 对速度要求高的场景 |")
st.markdown('</div>', unsafe_allow_html=True)

# 页脚信息
st.markdown("---")
st.markdown("### 关于系统")
st.markdown("本系统基于BERT模型实现文本分类，支持教师模型和蒸馏学生模型的预测。")
st.markdown("© 2026 投满分项目")
