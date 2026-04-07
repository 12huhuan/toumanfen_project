import streamlit as st
from deepseek_predict_fun import predict_fun

st.set_page_config(page_title="DeepSeek LLM系统", page_icon="🤖")

st.title("🤖 DeepSeek LLM系统")
st.markdown("---")

text = st.text_input("请输入问题:")

if st.button("提问"):
    if text:
        with st.spinner('AI思考中...'):
            try:
                data = {"text": text}
                result = predict_fun(data)
                st.success(f"分类结果: {result['pred_class']}")
            except Exception as e:
                st.error(f"错误: {str(e)}")
    else:
        st.warning("请输入问题！")
