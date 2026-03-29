# 🤖 RAG 智能客服 Agent

基于 LangGraph + RAG + 工具调用构建的通用智能客服系统。上传任意 PDF 知识库，自动生成专属助手名称、简介和推荐问题，支持多轮对话、来源溯源、对话持久化。

## ✨ 功能特性

- **通用知识库** — 上传任意 PDF，自动向量化，支持多文件、去重存储
- **智能适配** — 根据知识库内容自动生成助手名称、简介和推荐问题
- **LangGraph 流程编排** — 意图识别 → RAG检索/工具调用 → 生成回答 → 质量检查
- **多轮对话记忆** — 记住上下文，支持连续追问
- **来源溯源** — 回答后显示参考的文件名和页码
- **对话持久化** — 对话历史本地存储，重启不丢失
- **多对话管理** — 新建、切换、导出、删除独立对话
- **流式输出** — 打字机效果逐字显示回答
- **工具调用** — DuckDuckGo 网络搜索

## 🏗️ 技术架构
```
用户提问
  ↓
LangGraph 意图识别（关键词 + LLM）
  ├─ 知识库问题 → RAG 检索（ChromaDB）→ 生成回答
  └─ 网络搜索  → 工具调用 → 生成回答
                    ↓
              质量检查（不合格自动重试）
                    ↓
              流式输出 + 来源溯源
```

## 🗂️ 项目结构
```
rag-customer-service/
├── app.py                 # Streamlit 主界面
├── src/
│   ├── agent.py           # LangGraph Agent 核心逻辑
│   ├── rag.py             # RAG 知识库模块（含去重）
│   ├── tools.py           # 工具定义（搜索）
│   ├── advisor.py         # 智能助手配置生成
│   ├── history.py         # 对话历史持久化
│   └── config.py          # 统一配置管理
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 快速开始

**1. 克隆项目**
```bash
git clone https://github.com/codemaster1024/rag-custom-agent.git
cd rag-custom-agent
```

**2. 创建虚拟环境并安装依赖**
```bash
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. 配置环境变量**
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

**4. 启动应用**
```bash
streamlit run app.py
```

**5. 开始使用**
- 左侧上传 PDF 文件，点击「开始处理」
- 等待知识库构建完成
- 在对话框输入问题即可

## ⚙️ 环境变量说明

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | API 密钥 | 必填 |
| `OPENAI_BASE_URL` | API 地址（支持中转站） | 必填 |
| `LLM_MODEL` | 对话模型名称 | claude-3-5-sonnet-20241022 |
| `EMBEDDING_MODEL` | 向量化模型名称 | text-embedding-ada-002 |
| `CHROMA_DB_DIR` | 向量库存储路径 | ./chroma_db |
| `CHUNK_SIZE` | 文本切割大小 | 500 |
| `CHUNK_OVERLAP` | 切割重叠长度 | 50 |
| `RETRIEVER_K` | 检索返回数量 | 3 |

## 🛠️ 技术栈

| 技术 | 用途 |
|------|------|
| LangGraph | Agent 流程编排 |
| LangChain | LLM 调用、RAG 链路 |
| ChromaDB | 向量数据库 |
| OpenAI Embeddings | 文本向量化 |
| PyMuPDF | PDF 解析 |
| DuckDuckGo Search | 网络搜索工具 |
| Streamlit | Web 界面 |