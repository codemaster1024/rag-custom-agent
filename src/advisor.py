from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from src.config import API_KEY, API_BASE_URL, LLM_MODEL
from src.rag import get_indexed_files
import json
import logging

logger = logging.getLogger(__name__)

def parse_content(response) -> str:
    content = response.content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                return block["text"]
    return str(content)

def generate_assistant_profile(sample_text: str) -> dict:
    """
    根据知识库内容自动生成：
    - 助手名称
    - 助手简介
    - 5个推荐问题
    """
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=API_KEY,
        base_url=API_BASE_URL,
    )

    response = llm.invoke([
        SystemMessage(content="""你是一个产品助手，根据文档内容生成智能客服的配置信息。
必须返回合法的 JSON，格式如下：
{
  "name": "助手名称（10字以内，体现领域）",
  "description": "一句话简介（30字以内）",
  "suggestions": [
    "推荐问题1",
    "推荐问题2", 
    "推荐问题3",
    "推荐问题4",
    "推荐问题5"
  ]
}
只返回 JSON，不要其他内容。"""),
        HumanMessage(content=f"根据以下文档内容生成配置：\n\n{sample_text[:1500]}"),
    ])

    raw = parse_content(response).strip()
    # 清理可能的 markdown 代码块
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(raw)
    except:
        return {
            "name": "智能客服助手",
            "description": "基于知识库的智能问答助手",
            "suggestions": [
                "请问有什么可以帮助您？",
                "这个文档主要讲什么？",
                "能给我一个简单介绍吗？",
                "有哪些重要内容？",
                "请帮我总结一下",
            ]
        }

def get_or_generate_profile(retriever) -> dict:
    """获取或生成助手配置，优先使用缓存"""
    import os, json
    from src.config import CHROMA_DB_DIR

    profile_file = os.path.join(CHROMA_DB_DIR, "assistant_profile.json")

    # 检查索引文件是否比 profile 新
    indexed = get_indexed_files()
    if not indexed:
        return {
            "name": "RAG 智能客服",
            "description": "请先上传知识库",
            "suggestions": []
        }

    # 如果 profile 已存在且知识库没变化，直接返回缓存
    if os.path.exists(profile_file):
        with open(profile_file, "r", encoding="utf-8") as f:
            return json.load(f)

    # 否则生成新的 profile
    docs = retriever.invoke("这份文档的主要内容是什么")
    sample_text = "\n".join(doc.page_content for doc in docs)
    profile = generate_assistant_profile(sample_text)

    # 保存缓存
    with open(profile_file, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    return profile