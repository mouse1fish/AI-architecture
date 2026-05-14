"""
STW-TA Python wrapper module
"""

try:
    from .stw_ta_python import STWTA, ProcessingResult, LS3DScene, LS3DPrimitive, SystemStats
except ImportError:
    import ctypes
    import os
    
    _lib_path = os.path.join(os.path.dirname(__file__), "..", "target", "release", "stw_ta_python.dll")
    if os.path.exists(_lib_path):
        _lib = ctypes.CDLL(_lib_path)
    
    class STWTA:
        def __init__(self):
            raise ImportError(
                "Native module not found. Please build the Rust library first:\n"
                "  cd stw-ta-python && maturin develop --release"
            )
    
    class ProcessingResult:
        pass
    
    class LS3DScene:
        pass
    
    class LS3DPrimitive:
        pass
    
    class SystemStats:
        pass

__all__ = ["STWTA", "ProcessingResult", "LS3DScene", "LS3DPrimitive", "SystemStats"]
