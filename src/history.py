import json, os
from src.config import CHROMA_DB_DIR

HISTORY_FILE = os.path.join(CHROMA_DB_DIR, "chat_history.json")

def load_history() -> dict:
    """加载所有对话历史"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_history(sessions: dict):
    """保存所有对话历史"""
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)

def add_message(sessions: dict, session_name: str, role: str, content: str) -> dict:
    """向指定对话添加一条消息并保存"""
    if session_name not in sessions:
        sessions[session_name] = []
    sessions[session_name].append({"role": role, "content": content})
    save_history(sessions)
    return sessions

def delete_session(sessions: dict, session_name: str) -> dict:
    """删除指定对话"""
    if session_name in sessions:
        del sessions[session_name]
        save_history(sessions)
    return sessions

def new_session(sessions: dict, session_name: str) -> dict:
    """新建对话"""
    if session_name not in sessions:
        sessions[session_name] = []
        save_history(sessions)
    return sessions