"""
STW-TA 2.0 仿生认知架构
多模态时空权重思维架构 2.0
"""

from .layer1_base import STWTABaseLayer, HardwareAbstraction, StorageAbstraction, MCPRegistry, MCPToolInterface
from .layer2_memory import HierarchicalMemoryStore, MemoryItem, MemoryTier, SemanticIndex
from .layer3_mini_thoughts import (
    MiniThought, LanguageSemanticThought, ASVGVisualThought,
    LS3DGaussianThought, SpatiotemporalMemoryThought, ToolCallThought,
    MiniThoughtFactory,
)
from .layer4_scheduler import BionicScheduler, STWTPMessage, TaskQueue, ResultQueue
from .layer5_main_thought import MainThought, UnifiedSemanticSpace, SurvivalEvolutionDriver

__all__ = [
    "STWTABaseLayer", "HardwareAbstraction", "StorageAbstraction", "MCPRegistry", "MCPToolInterface",
    "HierarchicalMemoryStore", "MemoryItem", "MemoryTier", "SemanticIndex",
    "MiniThought", "LanguageSemanticThought", "ASVGVisualThought",
    "LS3DGaussianThought", "SpatiotemporalMemoryThought", "ToolCallThought",
    "MiniThoughtFactory",
    "BionicScheduler", "STWTPMessage", "TaskQueue", "ResultQueue",
    "MainThought", "UnifiedSemanticSpace", "SurvivalEvolutionDriver",
]
