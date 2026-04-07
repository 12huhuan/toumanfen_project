import streamlit as st
import requests
from config import Config

st.set_page_config(page_title="BERT知识蒸馏系统", page_icon="🚀")

config = Config()

st.title("🚀 BERT知识蒸馏系统")
st.markdown("---")

text = st.text_input("请输入文本:")

col1, col2 = st.columns(2)

url1 = f"http://{config.api_host}:{config.api_port}/predict1"
url2 = f"http://{config.api_host}:{config.api_port}/predict2"

with col1:
    if st.button("教师模型预测"):
        if text:
            with st.spinner('推理中...'):
                try:
                    r = requests.post(url1, json={"text": text}, timeout=10)
                    result = r.json()
                    st.success(f"预测结果: {result['pred_class']}")
                except Exception as e:
                    st.error(f"错误: {str(e)}")
        else:
            st.warning("请输入文本！")

with col2:
    if st.button("学生模型预测"):
        if text:
            with st.spinner('推理中...'):
                try:
                    r = requests.post(url2, json={"text": text}, timeout=10)
                    result = r.json()
                    st.success(f"预测结果: {result['pred_class']}")
                except Exception as e:
                    st.error(f"错误: {str(e)}")
        else:
            st.warning("请输入文本！")
