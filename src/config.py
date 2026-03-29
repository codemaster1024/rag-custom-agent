import os
from dotenv import load_dotenv

load_dotenv()

# API 配置
API_KEY      = os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("OPENAI_BASE_URL")

# 模型配置
LLM_MODEL        = os.getenv("LLM_MODEL", "claude-3-5-sonnet-20241022")
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")

# 存储配置
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")

# RAG 配置
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
RETRIEVER_K   = int(os.getenv("RETRIEVER_K", "3"))