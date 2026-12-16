"""Abas principais da aplicação Streamlit."""

from src.ui.tabs.analyze import tab_analyze_photo
from src.ui.tabs.dashboard import tab_dashboard
from src.ui.tabs.map_view import tab_map_view
from src.ui.tabs.review_queue import tab_macvi_review_queue

__all__ = [
    "tab_analyze_photo",
    "tab_map_view",
    "tab_macvi_review_queue",
    "tab_dashboard",
]
