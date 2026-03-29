import streamlit as st
import time
from src.rag import build_vectorstore, get_retriever, get_indexed_files, delete_file_from_index
from src.tools import get_all_tools
from src.agent import build_agent
from src.config import LLM_MODEL, EMBEDDING_MODEL, CHROMA_DB_DIR
from src.history import load_history, save_history, add_message, delete_session, new_session
from src.advisor import get_or_generate_profile
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(message)s',
    datefmt='%H:%M:%S'
)

st.set_page_config(
    page_title="RAG 智能客服",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 全局样式 ──
st.markdown("""
<style>
.stChatMessage { border-radius: 12px; }
.suggestion-btn { margin: 4px 0; }
[data-testid="stSidebar"] { min-width: 300px; }
</style>
""", unsafe_allow_html=True)

# ── 初始化 Session State ──
if "sessions" not in st.session_state:
    st.session_state.sessions = load_history() or {"默认对话": []}
if "current_session" not in st.session_state:
    st.session_state.current_session = list(st.session_state.sessions.keys())[0]
if "profile" not in st.session_state:
    st.session_state.profile = None

# ── 侧边栏 ──
with st.sidebar:
    # 知识库区域
    st.markdown("### 📚 知识库")
    uploaded_files = st.file_uploader(
        "上传 PDF（支持多个）",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        if st.button("⚡ 开始处理", type="primary", use_container_width=True):
            progress = st.progress(0)
            for i, f in enumerate(uploaded_files):
                file_bytes = f.read()
                with st.spinner(f"处理 {f.name}..."):
                    try:
                        _, is_new = build_vectorstore(file_bytes, f.name)
                        if is_new:
                            st.success(f"✅ {f.name}")
                        else:
                            st.info(f"⏭️ {f.name} 已存在")
                    except ValueError as e:
                        st.error(f"❌ {f.name}：{e}")
                    except ConnectionError as e:
                        st.error(f"🌐 网络错误：{e}")
                        break
                    except Exception as e:
                        st.error(f"⚠️ {f.name}：{e}")
                progress.progress((i + 1) / len(uploaded_files))

            # 清除缓存让 profile 重新生成
            if os.path.exists(os.path.join(CHROMA_DB_DIR, "assistant_profile.json")):
                os.remove(os.path.join(CHROMA_DB_DIR, "assistant_profile.json"))
            st.session_state.profile = None
            st.cache_resource.clear()
            st.rerun()

    # 已索引文件
    indexed = get_indexed_files()
    if indexed:
        st.markdown("**已加载文件：**")
        for filename, info in indexed.items():
            col1, col2 = st.columns([4, 1])
            with col1:
                st.caption(f"📄 {filename[:20]}{'...' if len(filename)>20 else ''}")
                st.caption(f"　{info['pages']}页 · {info['chunks']}块")
            with col2:
                if st.button("✕", key=f"del_{filename}", help=f"删除 {filename}"):
                    delete_file_from_index(filename)
                    if os.path.exists(os.path.join(CHROMA_DB_DIR, "assistant_profile.json")):
                        os.remove(os.path.join(CHROMA_DB_DIR, "assistant_profile.json"))
                    st.session_state.profile = None
                    st.cache_resource.clear()
                    st.rerun()

    st.divider()

    # 对话管理
    st.markdown("### 💬 对话列表")

    # 新建对话
    with st.expander("➕ 新建对话"):
        new_name = st.text_input("对话名称", placeholder="例如：法律咨询", label_visibility="collapsed")
        if st.button("创建", use_container_width=True) and new_name.strip():
            if new_name in st.session_state.sessions:
                st.warning("名称已存在")
            else:
                st.session_state.sessions = new_session(st.session_state.sessions, new_name)
                st.session_state.current_session = new_name
                st.rerun()

    # 对话列表
    for sname in list(st.session_state.sessions.keys()):
        msgs = st.session_state.sessions[sname]
        is_active = sname == st.session_state.current_session
        col1, col2, col3 = st.columns([4, 1, 1])
        with col1:
            label = f"**{sname}**" if is_active else sname
            count = f" ({len(msgs)//2}条)" if msgs else ""
            if st.button(f"{label}{count}", key=f"sess_{sname}", use_container_width=True):
                st.session_state.current_session = sname
                st.rerun()
        with col2:
            if msgs:
                lines = [f"# {sname}\n"]
                for msg in st.session_state.sessions[sname]:
                    role = "用户" if msg["role"] == "user" else "助手"
                    lines.append(f"**{role}：** {msg['content']}\n")
                st.download_button(
                    "导出",
                    data="\n".join(lines),
                    file_name=f"{sname}.md",
                    mime="text/markdown",
                    key=f"export_{sname}_{len(msgs)}",
                )
        with col3:
            if st.button("删除", key=f"clear_{sname}"):
                st.session_state.sessions = delete_session(
                    st.session_state.sessions, sname
                )
                if sname == st.session_state.current_session:
                    remaining = list(st.session_state.sessions.keys())
                    st.session_state.current_session = remaining[0] if remaining else "默认对话"
                    if not remaining:
                        st.session_state.sessions = new_session({}, "默认对话")
                st.rerun()

    st.divider()
    st.caption(f"LLM: `{LLM_MODEL.split('-')[0]}`")
    st.caption(f"Embedding: `{EMBEDDING_MODEL}`")

# ── 初始化 Agent ──
@st.cache_resource
def init_agent():
    retriever = get_retriever()
    tools = get_all_tools()
    return build_agent(retriever, tools), retriever

# ── 主界面 ──
indexed = get_indexed_files()

if not indexed:
    st.title("🤖 RAG 智能客服")
    st.info("👈 请先在左侧上传 PDF 文件，构建知识库后即可开始对话。")
    st.stop()

try:
    agent, retriever = init_agent()
except Exception as e:
    st.error(f"Agent 初始化失败：{e}")
    st.stop()

# 生成助手 profile
if st.session_state.profile is None:
    with st.spinner("分析知识库，生成助手配置..."):
        st.session_state.profile = get_or_generate_profile(retriever)

profile = st.session_state.profile

# 标题区
col_title, col_info = st.columns([3, 1])
with col_title:
    st.title(f"🤖 {profile['name']}")
    st.caption(profile['description'])
with col_info:
    st.metric("知识库文件", len(indexed))
    total_chunks = sum(v['chunks'] for v in indexed.values())
    st.metric("文本块总数", total_chunks)

st.divider()

# 当前对话
current_session = st.session_state.current_session
current_msgs = st.session_state.sessions.get(current_session, [])

# 展示对话历史
for msg in current_msgs:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📄 参考来源：{msg['sources']}")

# 推荐问题（只在对话为空时显示）
if not current_msgs and profile.get("suggestions"):
    st.markdown("**💡 你可以这样问：**")
    cols = st.columns(min(len(profile["suggestions"]), 3))
    for i, suggestion in enumerate(profile["suggestions"][:6]):
        with cols[i % 3]:
            if st.button(suggestion, key=f"sug_{i}", use_container_width=True):
                # 点击推荐问题直接提问
                st.session_state["auto_prompt"] = suggestion
                st.rerun()

# 处理自动触发的推荐问题
auto_prompt = st.session_state.pop("auto_prompt", None)

# 用户输入
prompt = st.chat_input(f"向 {profile['name']} 提问...") or auto_prompt

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.sessions = add_message(
        st.session_state.sessions, current_session, "user", prompt
    )

    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            result = agent.invoke({
                "user_input": prompt,
                "rewritten_input": "",
                "intent": "",
                "context": "",
                "answer": "",
                "sources": "",
                "quality_pass": False,
                "retry_count": 0,
                "chat_history": current_msgs,
            })
            answer = result["answer"]
            sources = result.get("sources", "")

        def stream_text():
            for char in answer:
                yield char
                time.sleep(0.015)

        st.write_stream(stream_text())

        if sources and result.get("intent") == "rag":
            st.caption(f"📄 参考来源：{sources}")

    # 保存带来源的消息
    msg_with_source = {"role": "assistant", "content": answer}
    if sources and result.get("intent") == "rag":
        msg_with_source["sources"] = sources

    st.session_state.sessions[current_session].append({"role": "user", "content": prompt})
    st.session_state.sessions[current_session].pop(-2)  # 移除刚才加的重复user消息
    st.session_state.sessions[current_session].append(msg_with_source)
    save_history(st.session_state.sessions)
    st.rerun()