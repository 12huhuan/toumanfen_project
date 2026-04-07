import streamlit as st
import requests
from config import Config

st.set_page_config(page_title="FastText分类系统", page_icon="⚡")

config = Config()

st.title("⚡ FastText分类系统")
st.markdown("---")

text = st.text_input("请输入文本:")

url = f"http://{config.api_host}:{config.api_port}/predict"

if st.button("预测"):
    if text:
        with st.spinner('推理中...'):
            try:
                r = requests.post(url, json={"text": text}, timeout=10)
                result = r.json()
                st.success(f"预测结果: {result['pred_class']}")
            except Exception as e:
                st.error(f"错误: {str(e)}")
    else:
        st.warning("请输入文本！")
