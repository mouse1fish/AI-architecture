import sys
import os

sys.frozen = True
sys.executable = r"F:\trae--aidamoxing\dist\STW-TA-3DGS.exe"

app_dir = os.path.dirname(sys.executable)
os.chdir(app_dir)
sys.path.insert(0, app_dir)

print(f"app_dir: {app_dir}")
print(f"sys.path[:3]: {sys.path[:3]}")

try:
    import importlib
    mod = importlib.import_module("stw_llm_server")
    print(f"import stw_llm_server OK")
    print(f"LLMHandler: {hasattr(mod, 'LLMHandler')}")
    print(f"engine: {hasattr(mod, 'engine')}")
except Exception as e:
    print(f"import stw_llm_server FAILED: {e}")
    import traceback
    traceback.print_exc()
