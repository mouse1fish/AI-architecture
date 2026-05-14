# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from PyInstaller.utils.hooks import collect_submodules

block_cipher = None

base_dir = os.path.abspath('.')

datas = [
    (os.path.join(base_dir, '3d_viewer.html'), '.'),
    (os.path.join(base_dir, 'chat_v2.html'), '.'),
    (os.path.join(base_dir, 'status.html'), '.'),
    (os.path.join(base_dir, 'stw_llm_server.py'), '.'),
    (os.path.join(base_dir, 'stw_ta_v2'), 'stw_ta_v2'),
    (os.path.join(base_dir, 'ls3d_mcp'), 'ls3d_mcp'),
    (os.path.join(base_dir, 'config'), 'config'),
]

for d in datas:
    src = d[0]
    if not os.path.exists(src):
        print(f"WARNING: {src} not found, skipping")

datas = [d for d in datas if os.path.exists(d[0])]

hiddenimports = [
    'stw_ta_v2',
    'stw_ta_v2.layer1_base',
    'stw_ta_v2.layer2_memory',
    'stw_ta_v2.layer3_mini_thoughts',
    'stw_ta_v2.layer4_scheduler',
    'stw_ta_v2.layer5_main_thought',
    'ls3d_mcp',
    'ls3d_mcp.ls3d_tools',
    'stw_llm_server',
    'llama_cpp',
]

try:
    llama_subs = collect_submodules('llama_cpp')
    hiddenimports.extend(llama_subs)
except Exception:
    pass

excludes = [
    'torch',
    'torchvision',
    'torchaudio',
    'transformers',
    'safetensors',
    'accelerate',
    'bitsandbytes',
    'pyautogui',
    'PIL',
    'Pillow',
    'matplotlib',
    'scipy',
    'pandas',
    'tkinter',
    'unittest',
    'test',
    'tests',
    'setuptools',
    'pip',
    'wheel',
    'IPython',
    'jupyter',
    'notebook',
]

llama_binaries = []
try:
    import llama_cpp
    llama_dir = os.path.dirname(llama_cpp.__file__)
    llama_lib_dir = os.path.join(llama_dir, 'lib')
    if os.path.isdir(llama_lib_dir):
        for f in os.listdir(llama_lib_dir):
            if f.endswith(('.dll', '.so', '.dylib')):
                src = os.path.join(llama_lib_dir, f)
                llama_binaries.append((src, 'llama_cpp/lib'))
    for f in os.listdir(llama_dir):
        if f.endswith('.pyd'):
            src = os.path.join(llama_dir, f)
            llama_binaries.append((src, 'llama_cpp'))
    import logging
    logging.warning(f"[SPEC] Will include {len(llama_binaries)} llama_cpp binaries")
    for b in llama_binaries:
        logging.warning(f"  {b[0]} -> {b[1]}")
except Exception as e:
    import logging
    logging.warning(f"[SPEC] Warning: Could not collect llama_cpp binaries: {e}")

a = Analysis(
    ['launcher.py'],
    pathex=[base_dir],
    binaries=llama_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='STW-TA-3DGS',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
