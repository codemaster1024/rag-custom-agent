import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import API_KEY, API_BASE_URL, LLM_MODEL

logger = logging.getLogger(__name__)

def parse_content(response) -> str:
    content = response.content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block["text"]
    return str(content)

def rewrite_query(user_input: str, chat_history: list) -> str:
    """
    根据对话历史把用户问题改写成完整独立的问题。
    
    例：
    历史：问了飞跃手册的学习方法
    用户：「那具体怎么执行？」
    改写：「飞跃手册中推荐的学习方法具体如何执行？」
    """
    # 没有历史记录，不需要改写
    if not chat_history:
        return user_input

    # 问题够完整，不需要改写（超过20字且不含指代词）
    vague_words = ["那", "这", "它", "他", "她", "上面", "刚才", "之前", "继续", "详细", "具体"]
    if len(user_input) > 20 and not any(w in user_input for w in vague_words):
        logger.info(f"问题无需改写：{user_input[:30]}")
        return user_input

    # 构建历史摘要（最近3轮）
    recent = chat_history[-6:]
    history_text = ""
    for msg in recent:
        role = "用户" if msg["role"] == "user" else "助手"
        history_text += f"{role}：{msg['content'][:100]}\n"

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            api_key=API_KEY,
            base_url=API_BASE_URL,
        )
        response = llm.invoke([
            SystemMessage(content="""你是一个问题改写助手。
根据对话历史，把用户的最新问题改写成一个完整、独立、无指代词的问题。
要求：
- 保留用户的原始意图
- 补充必要的上下文让问题独立成立
- 只返回改写后的问题，不要解释
- 如果问题已经完整清晰，原样返回"""),
            HumanMessage(content=f"对话历史：\n{history_text}\n\n用户最新问题：{user_input}\n\n改写后的问题："),
        ])
        rewritten = parse_content(response).strip()
        
        if rewritten and rewritten != user_input:
            logger.info(f"问题改写：「{user_input[:30]}」→「{rewritten[:30]}」")
        
        return rewritten if rewritten else user_input

    except Exception as e:
        logger.warning(f"问题改写失败，使用原始问题：{e}")
        return user_input