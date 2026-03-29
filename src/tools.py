from langchain_community.tools import DuckDuckGoSearchRun

def get_search_tool():
    return DuckDuckGoSearchRun()

def get_all_tools():
    return [get_search_tool()]