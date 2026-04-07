import streamlit as st
import requests
from config import Config

st.set_page_config(page_title="bert分类系统", page_icon="🎯")

config = Config()

st.title("🎯 bert分类系统")
st.markdown("---")

text = st.text_input("请输入描述:")

url = f"http://{config.api_host}:{config.api_port}/predict"

if st.button("开始分析"):
    if text:
        with st.spinner('AI分析中...'):
            try:
                r = requests.post(url, json={"text": text}, timeout=10)
                result = r.json()
                st.success(f"爱好类别: {result['pred_class']}")
            except Exception as e:
                st.error(f"分析失败: {str(e)}")
    else:
        st.warning("请输入描述！")
