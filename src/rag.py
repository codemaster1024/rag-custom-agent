import os
import fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

def get_embeddings():
    return OpenAIEmbeddings(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

def build_vectorstore(pdf_path: str, persist_dir: str = "./chroma_db") -> Chroma:
    """从 PDF 构建向量数据库"""
    # 加载 PDF
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append(Document(
                page_content=text,
                metadata={"page": i, "source": pdf_path}
            ))
    print(f"✅ PDF 加载完成，有效页数：{len(pages)}")

    # 切割
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(pages)
    print(f"✅ 切割完成，共 {len(chunks)} 个文本块")

    # 向量化存储
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=persist_dir,
    )
    print(f"✅ 向量数据库构建完成")
    return vectorstore

def load_vectorstore(persist_dir: str = "./chroma_db") -> Chroma:
    """加载已有向量数据库"""
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=get_embeddings(),
    )

def get_retriever(persist_dir: str = "./chroma_db", k: int = 3):
    """获取检索器"""
    vectorstore = load_vectorstore(persist_dir)
    return vectorstore.as_retriever(search_kwargs={"k": k})