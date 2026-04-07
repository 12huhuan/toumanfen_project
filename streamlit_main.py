"""
投满分项目 - 总前端页面
实现一个streamlit框架的web前端，支持选择不同模型进行预测
安装streamlit： pip install streamlit
"""
# 导包
import streamlit as st
import requests
import time

# 设置页面配置
st.set_page_config(
    page_title="投满分项目 - 模型选择",
    page_icon="🏆",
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
    .model-selector {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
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
        margin-bottom: 1rem;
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
st.subheader("多模型文本分类系统")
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

# 模型选择部分
st.markdown('<div class="model-selector">', unsafe_allow_html=True)
st.markdown("## 选择模型")

# 模型选项
model_options = [
    "随机森林模型",
    "FastText模型",
    "BERT模型",
    "DeepSeek LLM模型",
    "BERT蒸馏模型",
    "BERT剪枝模型"
]

# 选择模型
selected_model = st.selectbox(
    "请选择要使用的模型：",
    model_options
)

# 模型配置
model_configs = {
    "随机森林模型": {
        "url": "http://127.0.0.1:5000/predict",
        "description": "基于集成学习的传统机器学习模型，速度快，适合结构化数据"
    },
    "FastText模型": {
        "url": "http://127.0.0.1:5000/predict",
        "description": "高效的词向量和文本分类模型，训练和推理速度极快"
    },
    "BERT模型": {
        "url": "http://127.0.0.1:5000/predict",
        "description": "基于Transformer架构的预训练语言模型，具有强大的上下文理解能力"
    },
    "DeepSeek LLM模型": {
        "url": "http://127.0.0.1:5000/predict",
        "description": "基于大型语言模型，具有强大的语义理解能力"
    },
    "BERT蒸馏模型": {
        "url1": "http://127.0.0.1:5000/predict1",  # 教师模型
        "url2": "http://127.0.0.1:5000/predict2",  # 学生模型
        "description": "通过知识蒸馏技术，在保持较高精度的同时提高推理速度"
    },
    "BERT剪枝模型": {
        "url": "http://127.0.0.1:5000/predict",
        "description": "通过模型剪枝技术减少参数量，提高推理速度"
    }
}

# 显示模型描述
st.markdown(f"### {selected_model}")
st.markdown(model_configs[selected_model]["description"])
st.markdown('</div>', unsafe_allow_html=True)

# 预测按钮
st.markdown("## 开始预测")

# 特殊处理BERT蒸馏模型
if selected_model == "BERT蒸馏模型":
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### 教师模型")
        if st.button("使用教师模型预测", key="teacher_model"):
            if text.strip():
                start = time.time()
                try:
                    url = model_configs[selected_model]["url1"]
                    r = requests.post(url, json={"text": text})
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
    
    with col2:
        st.markdown('<div class="model-card">', unsafe_allow_html=True)
        st.markdown("### 学生模型")
        if st.button("使用学生模型预测", key="student_model"):
            if text.strip():
                start = time.time()
                try:
                    url = model_configs[selected_model]["url2"]
                    r = requests.post(url, json={"text": text})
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
else:
    st.markdown('<div class="model-card">', unsafe_allow_html=True)
    if st.button(f"使用{selected_model}预测", key="predict"):
        if text.strip():
            start = time.time()
            try:
                url = model_configs[selected_model]["url"]
                r = requests.post(url, json={"text": text})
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
st.markdown("| 随机森林模型 | 速度快，抗过拟合 | 对速度要求高的场景 |")
st.markdown("| FastText模型 | 速度极快，内存占用小 | 大规模文本处理 |")
st.markdown("| BERT模型 | 高精度，上下文理解能力强 | 对精度要求高的场景 |")
st.markdown("| DeepSeek LLM模型 | 强大的语义理解能力 | 复杂文本分类任务 |")
st.markdown("| BERT蒸馏模型 | 平衡精度和速度 | 资源受限环境 |")
st.markdown("| BERT剪枝模型 | 轻量化，推理速度快 | 边缘设备部署 |")
st.markdown('</div>', unsafe_allow_html=True)

# 页脚信息
st.markdown("---")
st.markdown("### 关于系统")
st.markdown("本系统集成了多种文本分类模型，支持用户选择不同模型进行预测。")
st.markdown("© 2026 投满分项目")
