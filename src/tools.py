from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

# ── 模拟订单数据库 ──
ORDER_DB = {
    "ORD001": {"商品": "Python编程书", "状态": "已发货", "预计到达": "明天"},
    "ORD002": {"商品": "机械键盘", "状态": "处理中", "预计到达": "3天后"},
    "ORD003": {"商品": "显示器", "状态": "已完成", "预计到达": "已送达"},
}

@tool
def check_order(order_id: str) -> str:
    """查询订单状态，输入订单号例如 ORD001"""
    order = ORDER_DB.get(order_id.upper())
    if order:
        return f"订单{order_id}：商品={order['商品']}，状态={order['状态']}，{order['预计到达']}"
    return f"未找到订单 {order_id}，请确认订单号是否正确"

def get_search_tool():
    return DuckDuckGoSearchRun()

def get_all_tools():
    return [get_search_tool(), check_order]