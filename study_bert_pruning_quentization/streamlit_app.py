import streamlit as st
import requests
from config import Config

st.set_page_config(page_title="BERT剪枝+量化系统", page_icon="✂️")

config = Config()

st.title("✂️ BERT剪枝+量化系统")
st.markdown("---")

text = st.text_input("请输入文本:")

col1, col2 = st.columns(2)

url_pruning = f"http://{config.api_host}:{config.api_port}/predict_pruning"
url_quantization = f"http://{config.api_host}:{config.api_port}/predict_quantization"

with col1:
    if st.button("剪枝模型预测"):
        if text:
            with st.spinner('推理中...'):
                try:
                    r = requests.post(url_pruning, json={"text": text}, timeout=10)
                    result = r.json()
                    st.success(f"预测结果: {result['pred_class']}")
                except Exception as e:
                    st.error(f"错误: {str(e)}")
        else:
            st.warning("请输入文本！")

with col2:
    if st.button("量化模型预测"):
        if text:
            with st.spinner('推理中...'):
                try:
                    r = requests.post(url_quantization, json={"text": text}, timeout=10)
                    result = r.json()
                    st.success(f"预测结果: {result['pred_class']}")
                except Exception as e:
                    st.error(f"错误: {str(e)}")
        else:
            st.warning("请输入文本！")
