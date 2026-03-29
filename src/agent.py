import os, re, time
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from typing import TypedDict
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from src.config import API_KEY, API_BASE_URL, LLM_MODEL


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

    # 节点1：意图识别
    def classify_intent(state: AgentState) -> AgentState:
            text = state["user_input"]
            
            # 搜索意图关键词（这些是通用的，不依赖具体领域）
            search_kw = ["最新", "今天", "现在", "几号", "实时", "新闻", "天气", "股价"]
            
            if any(k in text for k in search_kw):
                # 明显需要实时信息，直接走搜索
                intent = "tool"
            else:
                # 其他情况交给 LLM 判断：
                # - rag：可以从知识库回答的问题
                # - tool：需要搜索网络获取实时信息
                # - chat：普通对话，不需要外部信息
                try:
                    response = llm.invoke([
                        SystemMessage(content="""判断用户意图，只返回以下其中一个词：
    - rag：问题可能在上传的文档知识库中找到答案
    - tool：需要搜索网络获取实时或最新信息
    - chat：普通对话，不需要查资料

    只返回一个词，不要解释。"""),
                        HumanMessage(content=text),
                    ])
                    raw = parse_content(response).strip().lower()
                    intent = "rag" if "rag" in raw else "tool" if "tool" in raw else "chat"
                except:
                    intent = "chat"
            
            return {"intent": intent, "retry_count": 0}
    

    # 节点2：RAG 检索
    def rag_retrieve(state: AgentState) -> AgentState:
        docs = retriever.invoke(state["user_input"])
        context = "\n\n".join(doc.page_content for doc in docs)
        # 收集来源信息
        sources = []
        for doc in docs:
            source = doc.metadata.get("source", "未知")
            page = doc.metadata.get("page", 0) + 1  # 转成从1开始
            entry = f"{source} 第{page}页"
            if entry not in sources:
                sources.append(entry)
        return {
            "context": context,
            "sources": ", ".join(sources),
        }

    # 节点3：工具调用
    def tool_call(state: AgentState) -> AgentState:
        result = tools_map["duckduckgo_search"].invoke(state["user_input"])
        return {"context": str(result)}

    # 节点4：生成回答
    def generate_answer(state: AgentState) -> AgentState:
        context = state.get("context", "")
        history = state.get("chat_history", [])

        # 构建系统提示
        system_content = "你是友好的中文智能客服，简洁准确地回答问题，能记住本次对话的上下文。"
        if context:
            system_content += f"\n\n参考信息：\n{context}"

        # 构建消息列表：系统提示 + 历史 + 当前问题
        messages = [SystemMessage(content=system_content)]
        
        # 加入历史消息（最多保留最近6条，避免 token 过多）
        for msg in history[-6:]:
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
    graph.add_node("classify", classify_intent)
    graph.add_node("rag",      rag_retrieve)
    graph.add_node("tool",     tool_call)
    graph.add_node("generate", generate_answer)
    graph.add_node("quality",  quality_check)

    graph.set_entry_point("classify")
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