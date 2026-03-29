# 🤖 RAG 智能客服 Agent

基于 LangGraph + RAG + 工具调用构建的通用智能客服系统。上传任意 PDF 知识库，自动生成专属助手名称、简介和推荐问题，支持多轮对话、来源溯源、对话持久化。

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55-red)
![License](https://img.shields.io/badge/License-MIT-green)

## ✨ 功能特性

- **通用知识库** — 上传任意 PDF，自动向量化，支持多文件、去重存储
- **智能适配** — 根据知识库内容自动生成助手名称、简介和推荐问题
- **LangGraph 流程编排** — 意图识别 → RAG检索/工具调用 → 生成回答 → 质量检查
- **Rerank 重排序** — 召回多个候选后重新评分，提升检索准确率
- **对话摘要压缩** — 超过 6 轮自动压缩历史，避免 token 超限
- **多轮对话记忆** — 记住上下文，支持连续追问
- **来源溯源** — 回答后显示参考的文件名和页码
- **对话持久化** — 对话历史本地存储，重启不丢失
- **多对话管理** — 新建、切换、导出、删除独立对话
- **流式输出** — 打字机效果逐字显示回答
- **工具调用** — 支持 DuckDuckGo 实时网络搜索

## 🏗️ 技术架构
```
用户提问
  ↓
LangGraph 意图识别（知识库文件名上下文 + LLM）
  ├─ 知识库问题 → 向量检索（ChromaDB）→ Rerank 重排序 → 生成回答
  └─ 网络搜索  → DuckDuckGo 工具调用 → 生成回答
                    ↓
              质量检查（不合格自动重试）
                    ↓
         对话摘要压缩（超过6轮自动压缩）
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
│   ├── tools.py           # 工具定义（网络搜索）
│   ├── advisor.py         # 智能助手配置生成
│   ├── history.py         # 对话历史持久化
│   ├── reranker.py        # Rerank 重排序
│   ├── summarizer.py      # 对话摘要压缩
│   └── config.py          # 统一配置管理
├── Dockerfile             # Docker 镜像构建
├── docker-compose.yml     # 一键启动配置
├── requirements.txt       # 依赖列表
├── .env.example           # 环境变量示例
└── README.md
```

## 🚀 快速开始

### 方式一：本地运行

**1. 克隆项目**
```bash
git clone https://github.com/codemaster1024/rag-custom-agent.git
cd rag-custom-agent
```

**2. 创建虚拟环境**
```bash
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. 配置环境变量**
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key 和 Base URL
```

**4. 启动应用**
```bash
streamlit run app.py
```

**5. 开始使用**
- 左侧上传 PDF 文件，点击「开始处理」
- 等待知识库构建完成，助手名称和推荐问题自动生成
- 在对话框输入问题即可

### 方式二：Docker 部署
```bash
# 1. 配置环境变量
cp .env.example .env
# 编辑 .env 填入你的 API Key

# 2. 一键启动
docker compose up -d

# 3. 查看日志
docker compose logs -f

# 4. 停止
docker compose down
```

访问 `http://localhost:8501` 即可使用。

> 修改代码后需重新构建：`docker compose up -d --build`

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

| 技术 | 版本 | 用途 |
|------|------|------|
| LangGraph | 1.1 | Agent 流程编排 |
| LangChain | 最新 | LLM 调用、RAG 链路 |
| ChromaDB | 1.5 | 向量数据库 |
| OpenAI Embeddings | - | 文本向量化 |
| FlashRank | - | Rerank 重排序 |
| PyMuPDF | - | PDF 解析 |
| DuckDuckGo Search | - | 实时网络搜索 |
| Streamlit | 1.55 | Web 界面 |
| Docker | - | 容器化部署 |

## 📖 使用场景

上传不同领域的 PDF，系统自动适配成对应的专属助手：

| 上传文档 | 自动生成 |
|---------|---------|
| 产品说明书 | 产品客服助手 |
| 法律法规文件 | 法律咨询助手 |
| 公司内部手册 | 企业知识助手 |
| 学术论文集 | 研究问答助手 |

## 🤝 贡献

欢迎提 Issue 和 PR！

## 📄 License

MIT