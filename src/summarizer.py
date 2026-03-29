from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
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

def compress_history(messages: list, max_rounds: int = 6) -> list:
    """
    压缩对话历史：
    - 消息数 <= max_rounds*2 条：直接返回原始历史
    - 消息数 > max_rounds*2 条：摘要旧消息 + 保留最近 2 轮原文
    """
    if len(messages) <= max_rounds * 2:
        return messages

    # 分成「需要压缩的旧消息」和「保留的最近2轮」
    keep_recent = 4  # 保留最近2轮（每轮=user+assistant共2条）
    old_messages = messages[:-keep_recent]
    recent_messages = messages[-keep_recent:]

    # 把旧消息格式化成文本
    history_text = ""
    for msg in old_messages:
        role = "用户" if msg["role"] == "user" else "助手"
        history_text += f"{role}：{msg['content']}\n"

    # 用 LLM 压缩
    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=API_KEY,
            base_url=API_BASE_URL,
        )
        response = llm.invoke([
            SystemMessage(content="请将以下对话历史压缩成一段简洁的摘要，保留关键信息和用户提到的重要细节，100字以内。"),
            HumanMessage(content=history_text),
        ])
        summary = parse_content(response)
        logger.info(f"📝 对话已压缩：{len(old_messages)}条 → 摘要({len(summary)}字)")
    except:
        # 压缩失败就直接截断
        summary = f"[之前的对话已省略，共{len(old_messages)//2}轮]"

    # 返回：摘要消息 + 最近2轮原文
    compressed = [
        {"role": "assistant", "content": f"[对话摘要] {summary}"}
    ] + recent_messages

    return compressed