"""
STW-TA: Spatio-temporal Weighted Thought Architecture

原创AI架构，不依赖外部模型
"""

from .original_llm import STWTAConversationSystem, STWTALLM, get_system
from .original_engine import STWTAConversationEngine

__version__ = "0.1.0"
__all__ = [
    "STWTAConversationSystem",
    "STWTALLM",
    "get_system",
    "STWTAConversationEngine",
]
