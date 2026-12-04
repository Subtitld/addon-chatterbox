# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the Subtitld Chatterbox add-on.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Produces `dist/chatterbox-addon/` (launcher + `_internal/`): ONNX Runtime, numpy,
num2words, the add-on and its preset voice clips. The models are not in it; each
downloads on its first line. The release step copies the folder to `bin/` inside the
archive, next to manifest.json.

Run from the add-on root:

    pyinstaller pyinstaller.spec --noconfirm
    dist/chatterbox-addon/chatterbox-addon --self-test
"""

# ruff: noqa: F821  # PyInstaller injects Analysis/PYZ/EXE/COLLECT at runtime.

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SPEC_ROOT = Path(SPECPATH).resolve()
PACKAGE = SPEC_ROOT / 'chatterbox_addon'

# Fail the build, loudly, if the pins or a preset are missing. Otherwise the
# frozen add-on would answer the handshake and then fail the first line.
_presets = PACKAGE / 'presets'
_MISSING = [str(p) for p in (PACKAGE / 'pins.json', _presets / 'presets.json', _presets / 'README.md')
            if not p.is_file()]
if not _MISSING:
    import json
    _index = json.loads((_presets / 'presets.json').read_text(encoding='utf-8'))
    _MISSING = [str(_presets / p['clip']) for p in _index['presets'] if not (_presets / p['clip']).is_file()]
if _MISSING:
    raise SystemExit(f'FATAL: missing {", ".join(_MISSING)}.')

datas = [
    (str(PACKAGE / 'pins.json'), 'chatterbox_addon'),
    (str(_presets), 'chatterbox_addon/presets'),
]


# ---------------------------------------------------------------------------
# libexpat sanity check (from addon-whispercpp).
#
# PyInstaller bundles whatever expat it resolved on the build host, for
# CPython's pyexpat. If that host has an OLD expat shadowing the distro one
# (for example a hand-built 2.5.0 in /usr/local/lib), the frozen binary dies
# before reaching Python:
#     Failed to load libpython3.x.so: undefined symbol: XML_SetReparseDeferralEnabled
# So verify the bundled copy exports the symbol libpython needs, and substitute
# a known-good system copy if it does not.
# ---------------------------------------------------------------------------
_EXPAT_SYMBOL = 'XML_SetReparseDeferralEnabled'


def _exports_symbol(path: str, symbol: str) -> bool:
    try:
        out = subprocess.run(['nm', '-D', '--defined-only', path],
                             capture_output=True, text=True, timeout=30)
        return symbol in out.stdout
    except Exception:
        return True  # no nm (macOS/Windows): assume fine rather than break the build


def _fix_libexpat(entries):
    if not sys.platform.startswith('linux'):
        return entries
    out = []
    for entry in entries:
        name = entry[0] if entry else ''
        src = entry[1] if len(entry) > 1 else ''
        if not os.path.basename(name).startswith('libexpat.so') or _exports_symbol(src, _EXPAT_SYMBOL):
            out.append(entry)
            continue
        for cand in ('/usr/lib/x86_64-linux-gnu/libexpat.so.1', '/usr/lib64/libexpat.so.1',
                     '/lib/x86_64-linux-gnu/libexpat.so.1'):
            if os.path.exists(cand) and _exports_symbol(cand, _EXPAT_SYMBOL):
                print(f'WARNING: {src} lacks {_EXPAT_SYMBOL}; substituting {cand}')
                out.append((name, cand) + tuple(entry[2:]))
                break
        else:
            print(f'ERROR: bundled libexpat lacks {_EXPAT_SYMBOL}; the frozen binary will not start.')
            out.append(entry)
    return out


a = Analysis(
    [str(PACKAGE / '__main__.py')],
    pathex=[str(SPEC_ROOT)],
    binaries=[],
    datas=datas,
    # Imported inside functions, so the handshake does not wait for numpy.
    hiddenimports=['chatterbox_addon.engine', 'chatterbox_addon.dsp', 'chatterbox_addon.text',
                   'chatterbox_addon.onnxdata', 'chatterbox_addon.numbers', 'num2words'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # num2words is LGPL-2.1: its modules stay readable, replaceable .py files
    # in _internal/num2words/ instead of entering the archive.
    module_collection_mode={'num2words': 'py'},
    excludes=[
        # ONNX Runtime's optional parts: training, the converters and tools,
        # and what only they import. Inference needs none of it.
        'onnxruntime.training', 'onnxruntime.tools', 'onnxruntime.transformers',
        'onnxruntime.quantization', 'onnx', 'sympy', 'coloredlogs', 'humanfriendly',
        'torch', 'scipy', 'matplotlib', 'pandas', 'IPython',
        'PySide6', 'PyQt6', 'PyQt5', 'tkinter', 'Tkinter', '_tkinter',
        'pytest', '_pytest', 'pluggy', 'iniconfig', 'setuptools', 'pkg_resources',
        'unittest', 'pydoc_data',
        # Standard modules the add-on never calls, reached only through
        # optional imports. Each would bring a native library, and with it a
        # licence to ship. ssl and hashlib stay: the model downloads over
        # HTTPS and is checked by sha256. decimal stays: num2words reads
        # numbers with it.
        'bz2', '_bz2', 'lzma', '_lzma', 'compression', '_zstd',
        # GPL (readline) and ncurses: for interactive terminals, which the
        # add-on never has.
        'readline', 'curses', '_curses', '_curses_panel',
    ],
    noarchive=False,
)

a.binaries = _fix_libexpat(a.binaries)
a.binaries = [entry for entry in a.binaries if not os.path.basename(entry[0]).startswith('libmvec.so')]

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='chatterbox-addon',
    debug=False,
    bootloader_ignore_signals=False,
    # strip=False: stripping the native libraries saves little and breaks
    # macOS code signatures.
    strip=False,
    upx=False,
    console=True,  # stdio is the protocol channel
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='chatterbox-addon',
)
