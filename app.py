import streamlit as st
from src.rag import get_retriever, build_vectorstore
from src.tools import get_all_tools
from src.agent import build_agent
import os

# ── 页面配置 ──
st.set_page_config(
    page_title="RAG 智能客服",
    page_icon="🤖",
    layout="centered"
)
st.title("🤖 RAG 智能客服")
st.caption("基于 LangGraph + RAG + 工具调用")

# ── 侧边栏：上传知识库 ──
with st.sidebar:
    st.header("📚 知识库管理")
    uploaded = st.file_uploader("上传 PDF 知识库", type="pdf")
    if uploaded:
        pdf_path = f"/tmp/{uploaded.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded.getbuffer())
        if st.button("🔄 构建知识库"):
            with st.spinner("向量化中..."):
                build_vectorstore(pdf_path)
            st.success("✅ 知识库构建完成！")
            st.cache_resource.clear()

    st.divider()
    st.markdown("**支持的功能：**")
    st.markdown("- 📖 知识库问答（RAG）")
    st.markdown("- 📦 订单查询")
    st.markdown("- 🔍 网络搜索")
    st.markdown("- 💬 普通对话")

# ── 初始化 Agent ──
@st.cache_resource
def init_agent():
    retriever = get_retriever()
    tools = get_all_tools()
    agent = build_agent(retriever, tools)
    return agent

try:
    agent = init_agent()
except Exception as e:
    st.warning(f"⚠️ 知识库未初始化，请先上传 PDF：{e}")
    agent = None

# ── 对话历史 ──
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── 展示历史 ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── 用户输入 ──
if prompt := st.chat_input("问我任何问题..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    if agent is None:
        answer = "请先在左侧上传 PDF 知识库并点击「构建知识库」。"
    else:
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                result = agent.invoke({
                    "user_input": prompt,
                    "intent": "",
                    "context": "",
                    "answer": "",
                    "quality_pass": False,
                    "retry_count": 0,
                })
                answer = result["answer"]
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})