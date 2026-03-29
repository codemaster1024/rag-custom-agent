import os, hashlib, json
import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from src.config import (
    API_KEY, API_BASE_URL, EMBEDDING_MODEL,
    CHROMA_DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, RETRIEVER_K
)
import logging

logger = logging.getLogger(__name__)

# 记录已处理文件的索引文件路径
INDEX_FILE = os.path.join(CHROMA_DB_DIR, "file_index.json")

def get_embeddings():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=API_KEY,
        base_url=API_BASE_URL,
    )

def _load_index() -> dict:
    """加载已处理文件的索引"""
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r") as f:
            return json.load(f)
    return {}

def _save_index(index: dict):
    """保存文件索引"""
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    with open(INDEX_FILE, "w") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

def _file_hash(file_bytes: bytes) -> str:
    """计算文件 MD5 哈希"""
    return hashlib.md5(file_bytes).hexdigest()

def is_file_indexed(file_bytes: bytes, filename: str) -> bool:
    """检查文件是否已经被向量化过"""
    index = _load_index()
    file_md5 = _file_hash(file_bytes)
    return index.get(filename, {}).get("md5") == file_md5

def get_indexed_files() -> dict:
    """获取所有已索引文件的信息"""
    return _load_index()

def build_vectorstore(file_bytes: bytes, filename: str) -> tuple[Chroma, bool]:
    """
    从 PDF 构建向量数据库。
    返回 (vectorstore, is_new) — is_new=False 表示文件已存在跳过处理
    """
    index = _load_index()
    file_md5 = _file_hash(file_bytes)

    # 检查是否已处理过
    if index.get(filename, {}).get("md5") == file_md5:
        logger.info(f"⏭️ {filename} 已存在，跳过向量化")
        return load_vectorstore(), False

    # 解析 PDF
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError(f"PDF 文件损坏或格式不支持：{e}")

    pages = []
    for i, page in enumerate(doc):
        try:
            text = page.get_text()
            if text.strip():
                pages.append(Document(
                    page_content=text,
                    metadata={"page": i, "source": filename}
                ))
        except Exception:
            continue  # 跳过解析失败的页

    if not pages:
        raise ValueError("PDF 中未能提取到任何文字，可能是扫描件或图片型 PDF")

    logger.info(f"✅ {filename}：加载 {len(pages)} 页")

    # 切割
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    logger.info(f"✅ 切割成 {len(chunks)} 个文本块")

    # 向量化（追加到现有库）
    try:
        embeddings = get_embeddings()
        if os.path.exists(CHROMA_DB_DIR) and os.listdir(CHROMA_DB_DIR):
            vectorstore = load_vectorstore()
            vectorstore.add_documents(chunks)
        else:
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=CHROMA_DB_DIR,
            )
        logger.info(f"✅ 向量化完成，已追加到知识库")
    except Exception as e:
        raise ConnectionError(f"向量化失败，请检查 API Key 和网络：{e}")

    # 更新索引
    index[filename] = {
        "md5": file_md5,
        "pages": len(pages),
        "chunks": len(chunks),
    }
    _save_index(index)

    return vectorstore, True

def load_vectorstore() -> Chroma:
    return Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=get_embeddings(),
    )

def get_retriever(k: int = RETRIEVER_K):
    return load_vectorstore().as_retriever(search_kwargs={"k": k})

def delete_file_from_index(filename: str) -> bool:
    """从索引中删除文件记录（向量数据无法按文件删除，只删索引）"""
    index = _load_index()
    if filename in index:
        del index[filename]
        _save_index(index)
        return True
    return False