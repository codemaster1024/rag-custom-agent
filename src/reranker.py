from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document
import logging

logger = logging.getLogger(__name__)

# 全局单例，避免重复加载模型
_ranker = None

def get_ranker() -> Ranker:
    global _ranker
    if _ranker is None:
        logger.info("🔄 加载 Reranker 模型...")
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        logger.info("✅ Reranker 模型加载完成")
    return _ranker

def rerank_documents(query: str, docs: list[Document], top_k: int = 3) -> list[Document]:
    """
    对检索结果重新排序，返回最相关的 top_k 个文档。
    
    Args:
        query: 用户查询
        docs: 原始检索结果
        top_k: 返回数量
    
    Returns:
        重排后的文档列表
    """
    if not docs:
        return docs

    # 如果文档数量不超过 top_k，直接返回
    if len(docs) <= top_k:
        return docs

    ranker = get_ranker()

    # 构建 Rerank 请求
    passages = [
        {"id": i, "text": doc.page_content}
        for i, doc in enumerate(docs)
    ]
    request = RerankRequest(query=query, passages=passages)

    # 重新排序
    results = ranker.rerank(request)

    # 按分数排序取 top_k
    results.sort(key=lambda x: x["score"], reverse=True)
    top_results = results[:top_k]

    # 返回重排后的文档（保留原始 metadata）
    reranked_docs = []
    for r in top_results:
        doc = docs[r["id"]]
        logger.info(f"  📊 Rerank 分数: {r['score']:.4f} | {doc.page_content[:50]}...")
        reranked_docs.append(doc)

    return reranked_docs