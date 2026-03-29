import os, re, time
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from src.config import API_KEY, API_BASE_URL, LLM_MODEL

import logging
logger = logging.getLogger(__name__)



def parse_content(response) -> str:
    content = response.content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block["text"]
    return str(content)

def get_llm():
    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=API_KEY,
        base_url=API_BASE_URL,
    )

# ── 状态定义 ──
class AgentState(TypedDict):
    user_input: str
    rewritten_input: str 
    intent: str
    context: str
    answer: str
    sources: str
    quality_pass: bool
    retry_count: int
    chat_history: list

# ── 构建 Agent 图 ──
def build_agent(retriever, tools: list):
    llm = get_llm()
    tools_map = {t.name: t for t in tools}
    # 节点0：问题改写
    def rewrite_query_node(state: AgentState) -> AgentState:
        from src.query_rewriter import rewrite_query
        rewritten = rewrite_query(
            state["user_input"],
            state.get("chat_history", [])
        )
        return {"rewritten_input": rewritten}
    
    # 节点1：意图识别
    def classify_intent(state: AgentState) -> AgentState:
        text = state.get("rewritten_input") or state["user_input"]

        search_kw = ["最新", "今天", "现在", "几号", "实时", "新闻", "天气", "股价"]

        if any(k in text for k in search_kw):
            intent = "tool"
            logger.info(f"意图识别：tool（关键词命中）| 问题：{text[:30]}")
        else:
            try:
                # 获取知识库文件名作为上下文提示
                from src.rag import get_indexed_files
                indexed = get_indexed_files()
                file_names = "、".join(indexed.keys()) if indexed else "无"

                response = llm.invoke([
                    SystemMessage(content=f"""你是一个意图分类器。当前知识库包含以下文件：{file_names}

判断用户问题属于哪种意图，只返回以下其中一个词：
- rag：问题很可能在上述知识库文件中有答案（如询问文件内容、相关知识点等）
- tool：需要搜索网络获取实时或最新信息（知识库中不会有的内容）
- chat：纯粹的闲聊或问候，不需要查任何资料

只返回一个词，不要解释。"""),
                    HumanMessage(content=text),
                ])
                raw = parse_content(response).strip().lower()
                intent = "rag" if "rag" in raw else "tool" if "tool" in raw else "chat"
                logger.info(f"意图识别：{intent}（LLM判断，原始返回：{raw}）| 问题：{text[:30]}")
            except Exception as e:
                intent = "chat"
                logger.warning(f"意图识别失败，降级为chat：{e}")

        return {"intent": intent, "retry_count": 0}
    

    # 节点2：RAG 检索 + Rerank
    def rag_retrieve(state: AgentState) -> AgentState:
        from src.reranker import rerank_documents
        from src.config import RETRIEVER_K
        query = state.get("rewritten_input") or state["user_input"]  # ← 用改写后的问题
        # 先多召回一些候选（召回数 = top_k * 3）
        broad_retriever = retriever.vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVER_K * 3}
        )
        docs = broad_retriever.invoke(query)

        # Rerank 重排序，取 top_k
        reranked = rerank_documents(query, docs, top_k=RETRIEVER_K)

        context = "\n\n".join(doc.page_content for doc in reranked)

        # 收集来源
        sources = []
        for doc in reranked:
            source = doc.metadata.get("source", "未知")
            page = doc.metadata.get("page", 0) + 1
            entry = f"{source} 第{page}页"
            if entry not in sources:
                sources.append(entry)

        return {
            "context": context,
            "sources": ", ".join(sources),
        }

    # 节点3：工具调用
    def tool_call(state: AgentState) -> AgentState:
        query = state.get("rewritten_input") or state["user_input"]  # ← 用改写后的问题
        result = tools_map["duckduckgo_search"].invoke(query)
        return {"context": str(result)}

    # 节点4：生成回答
    def generate_answer(state: AgentState) -> AgentState:
        context = state.get("context", "")
        history = state.get("chat_history", [])

        # 构建系统提示
        system_content = "你是友好的中文智能客服，简洁准确地回答问题，能记住本次对话的上下文。"
        if context:
            system_content += f"\n\n参考信息：\n{context}"

        # 构建消息列表
        messages = [SystemMessage(content=system_content)]

        # 压缩历史消息（超过6轮自动摘要）
        from src.summarizer import compress_history
        compressed = compress_history(history, max_rounds=6)
        for msg in compressed:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))

        # 加入当前问题
        messages.append(HumanMessage(content=state["user_input"]))

        response = llm.invoke(messages)
        return {"answer": parse_content(response)}

    # 节点5：质量检查
    def quality_check(state: AgentState) -> AgentState:
        answer = state["answer"]
        passed = len(answer.strip()) > 20
        return {"quality_pass": passed}

    # 路由
    def route_intent(state: AgentState) -> str:
        return state["intent"]

    def route_quality(state: AgentState) -> str:
        if state["quality_pass"]:
            return "pass"
        elif state.get("retry_count", 0) < 2:
            return "retry"
        return "pass"

    # 构建图
    graph = StateGraph(AgentState)
    graph.add_node("rewrite",  rewrite_query_node)  # ← 补上这行
    graph.add_node("classify", classify_intent)
    graph.add_node("rag",      rag_retrieve)
    graph.add_node("tool",     tool_call)
    graph.add_node("generate", generate_answer)
    graph.add_node("quality",  quality_check)

    graph.set_entry_point("rewrite")          # ← 只保留这一个
    graph.add_edge("rewrite", "classify")
    graph.add_conditional_edges("classify", route_intent, {
        "rag":  "rag",
        "tool": "tool",
        "chat": "generate",
    })
    graph.add_edge("rag",      "generate")
    graph.add_edge("tool",     "generate")
    graph.add_edge("generate", "quality")
    graph.add_conditional_edges("quality", route_quality, {
        "pass":  END,
        "retry": "generate",
    })

    return graph.compile()