import streamlit as st
import time
from src.rag import build_vectorstore, get_retriever, get_indexed_files, delete_file_from_index
from src.tools import get_all_tools
from src.agent import build_agent
from src.config import LLM_MODEL, EMBEDDING_MODEL
import os

st.set_page_config(page_title="RAG 智能客服", page_icon="🤖", layout="wide")

# ── 侧边栏 ──
with st.sidebar:
    st.header("📚 知识库管理")

    # 多文件上传
    uploaded_files = st.file_uploader(
        "上传 PDF 文件（支持多个）",
        type="pdf",
        accept_multiple_files=True,
    )

    if uploaded_files:
            if st.button("🔄 处理上传文件", type="primary"):
                for f in uploaded_files:
                    file_bytes = f.read()
                    with st.spinner(f"处理 {f.name}..."):
                        try:
                            _, is_new = build_vectorstore(file_bytes, f.name)
                            if is_new:
                                st.success(f"✅ {f.name} 向量化完成")
                            else:
                                st.info(f"⏭️ {f.name} 已存在，跳过")
                        except ValueError as e:
                            st.error(f"❌ {f.name} 解析失败：{e}")
                        except ConnectionError as e:
                            st.error(f"🌐 {f.name} 网络错误：{e}")
                            st.caption("请检查 .env 中的 API Key 和 BASE_URL 是否正确")
                            break  # API 有问题就停止后续处理
                        except Exception as e:
                            st.error(f"⚠️ {f.name} 处理时发生未知错误：{e}")
                st.cache_resource.clear()
                st.rerun()

    st.divider()

    # 已索引文件列表
    indexed = get_indexed_files()
    if indexed:
        st.markdown("**已索引文件：**")
        for filename, info in indexed.items():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"📄 {filename}")
                st.caption(f"{info['pages']}页 · {info['chunks']}块")
            with col2:
                if st.button("删除", key=f"del_{filename}"):
                    delete_file_from_index(filename)
                    st.cache_resource.clear()
                    st.rerun()
    else:
        st.caption("暂无知识库，请上传 PDF")

    st.divider()

    # 当前配置信息
    st.markdown("**当前配置：**")
    st.caption(f"LLM: `{LLM_MODEL}`")
    st.caption(f"Embedding: `{EMBEDDING_MODEL}`")

    st.divider()
    st.markdown("**对话管理：**")
    
    # 导出对话
    if st.session_state.get("messages"):
        # 生成 Markdown 内容
        export_lines = ["# 对话记录\n"]
        for msg in st.session_state.messages:
            role = "用户" if msg["role"] == "user" else "助手"
            export_lines.append(f"**{role}：** {msg['content']}\n")
        export_content = "\n".join(export_lines)
        
        st.download_button(
            label="📥 导出对话记录",
            data=export_content,
            file_name="chat_history.md",
            mime="text/markdown",
        )
    
    # 清空对话
    if st.button("🗑️ 清空对话"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("**支持功能：**")
    st.markdown("- 📖 知识库问答（RAG）")
    st.markdown("- 📦 订单查询")
    st.markdown("- 🔍 网络搜索")
    st.markdown("- 💬 普通对话")

# ── 主界面 ──
indexed = get_indexed_files()
if indexed:
    filenames = list(indexed.keys())
    title = f"🤖 {filenames[0].replace('.pdf', '')} 智能客服"
    caption = f"知识库：{len(indexed)} 个文件 · 共 {sum(v['chunks'] for v in indexed.values())} 个文本块"
else:
    title = "🤖 RAG 智能客服"
    caption = "请在左侧上传 PDF 知识库"

st.title(title)
st.caption(caption)

# ── 初始化 Agent ──
@st.cache_resource
def init_agent():
    retriever = get_retriever()
    tools = get_all_tools()
    return build_agent(retriever, tools)

if not indexed:
    st.info("👈 请先在左侧上传 PDF 文件并点击「处理上传文件」")
    st.stop()

try:
    agent = init_agent()
except Exception as e:
    st.error(f"Agent 初始化失败：{e}")
    st.stop()

# ── 对话 Session 管理 ──
if "sessions" not in st.session_state:
    st.session_state.sessions = {"默认对话": []}
if "current_session" not in st.session_state:
    st.session_state.current_session = "默认对话"

# 侧边栏里加对话管理（放在 st.divider() 后面）
with st.sidebar:
    # ... 你原来的知识库部分保持不变 ...
    
    st.divider()
    st.markdown("**对话管理：**")
    
    # 新建对话
    new_name = st.text_input("新对话名称", placeholder="例如：法律咨询")
    if st.button("➕ 新建对话") and new_name.strip():
        if new_name not in st.session_state.sessions:
            st.session_state.sessions[new_name] = []
            st.session_state.current_session = new_name
            st.rerun()
        else:
            st.warning("对话名称已存在")

    # 切换对话
    session_names = list(st.session_state.sessions.keys())
    selected = st.selectbox(
        "切换对话",
        session_names,
        index=session_names.index(st.session_state.current_session)
    )
    if selected != st.session_state.current_session:
        st.session_state.current_session = selected
        st.rerun()

    # 当前对话操作
    current_msgs = st.session_state.sessions[st.session_state.current_session]
    
    col1, col2 = st.columns(2)
    with col1:
            if current_msgs:
                lines = [f"# {st.session_state.current_session}\n"]
                # 直接从 session_state 读取最新数据
                for msg in st.session_state.sessions[st.session_state.current_session]:
                    role = "用户" if msg["role"] == "user" else "助手"
                    lines.append(f"**{role}：** {msg['content']}\n")
                export_content = "\n".join(lines)
                
                st.download_button(
                    label="📥 导出",
                    data=export_content,
                    file_name=f"{st.session_state.current_session}.md",
                    mime="text/markdown",
                    key=f"export_{st.session_state.current_session}_{len(current_msgs)}",
                )
    with col2:
        # 删除当前对话
        if st.button("🗑️ 清空"):
            st.session_state.sessions[st.session_state.current_session] = []
            st.rerun()
            
# 展示当前对话历史
current_msgs = st.session_state.sessions[st.session_state.current_session]
for msg in current_msgs:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 用户输入
if prompt := st.chat_input(f"[{st.session_state.current_session}] 问我任何问题..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    current_msgs.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("检索中..."):
            result = agent.invoke({
                "user_input": prompt,
                "intent": "",
                "context": "",
                "answer": "",
                "sources": "",
                "quality_pass": False,
                "retry_count": 0,
            })
            answer = result["answer"]
            sources = result.get("sources", "")

        import time
        def stream_answer():
            for char in answer:
                yield char
                time.sleep(0.02)
        st.write_stream(stream_answer())

        if sources and result.get("intent") == "rag":
            st.caption(f"📄 参考来源：{sources}")

    current_msgs.append({"role": "assistant", "content": answer})