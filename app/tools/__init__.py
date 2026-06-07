from app.tools.calculate import calculate
from app.tools.search import search_documents
from app.tools.summarize import summarize

ALL_TOOLS = [search_documents, summarize, calculate]

__all__ = ["search_documents", "summarize", "calculate", "ALL_TOOLS"]
