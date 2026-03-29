
# 🤖 RAG 智能客服 Agent

基于 LangGraph + RAG + 工具调用的智能客服系统。

## 项目架构

```
用户提问
  ↓
意图识别（关键词 + LLM）
  ├─ 知识库问题 → RAG 检索 → 生成回答
  ├─ 订单查询  → 工具调用 → 生成回答  
  └─ 网络搜索  → 工具调用 → 生成回答
                    ↓
              质量检查（不合格自动重试）
```

## 技术栈

- **LangGraph** — Agent 流程编排（条件分支 + 循环重试）
- **RAG** — PDF 知识库向量检索（ChromaDB + OpenAI Embeddings）
- **工具调用** — 订单查询 + DuckDuckGo 网络搜索
- **Streamlit** — 网页交互界面

## 快速开始

**1. 安装依赖**
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. 配置 API Key**
```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key 和 Base URL
```

**3. 启动应用**
```bash
python3.11 -m streamlit run app.py
```

**4. 使用方式**
- 左侧上传 PDF 文件并点击「构建知识库」
- 在对话框输入问题即可

## 项目结构

```
rag-customer-service/
├── app.py              # Streamlit 入口
├── src/
│   ├── agent.py        # LangGraph Agent 核心逻辑
│   ├── rag.py          # RAG 知识库模块
│   └── tools.py        # 工具定义（订单查询、网络搜索）
├── requirements.txt    # 依赖列表
├── .env.example        # 环境变量示例
└── README.md
```

## 功能演示

| 问题类型 | 示例 | 处理路径 |
|---------|------|---------|
| 知识库问答 | 手册里对GPA的看法 | RAG 检索 |
| 订单查询 | ORD001 到哪里了 | 工具调用 |
| 网络搜索 | Python 最新版本 | 工具调用 |
| 普通对话 | 你好 | 直接回答 |
```
