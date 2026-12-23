"""Chatterbox add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Offline voice-cloning text-to-speech with Resemble AI's Chatterbox (MIT), at
24 kHz: Chatterbox Multilingual (0.5B) in 20 languages, or Chatterbox Turbo
(350M) in English. Serves `tts.synthesize`. ONNX Runtime runs the models' ONNX
exports on the CPU (engine.py); a model downloads on its first line
(download.py), and after that nothing leaves the machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:chatterbox]` and surfaces.

Options (the host sets them from Configure as CHATTERBOX_<KEY>)
----------------------------------------------------------------
model: multilingual or turbo (English only; other languages fall back to
Multilingual); threads: CPU threads, 0 for automatic; expressiveness:
Multilingual's exaggeration; voice_ref_audio: a clip the speaker's own voice
falls back on when the host sends none.

Limits
------
One line at a time, and one model in memory at a time. A cancel stops the line
between model steps, or stops the download (which resumes on the next
request).
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from chatterbox_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from chatterbox_addon import audio, download, tls, voices

ADDON_VERSION = __version__

ERR_MODEL_MISSING = 'model_missing'
ERR_UNSUPPORTED_LANGUAGE = 'unsupported_language'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'
ERR_OOM = 'out_of_memory'

# No space left on the device, or over the user's disk quota.
_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, 'EDQUOT', 122)}
# Beside a package module: frozen, this script itself runs from _internal/.
_PINS_FILE = Path(download.__file__).resolve().parent / 'pins.json'

log = logging.getLogger('chatterbox_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`, so nothing else can write a
    stray line into the protocol. Falls back to the Python-level swap if the
    fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _env_number(name: str, default: float, low: float, high: float) -> float:
    raw = _env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        log.warning('%s=%r is not a number; using %s', name, raw, default)
        value = default
    return max(low, min(high, value))


def _options() -> dict:
    model = _env('CHATTERBOX_MODEL').lower() or 'multilingual'
    if model not in ('multilingual', 'turbo'):
        log.warning('CHATTERBOX_MODEL=%r is not a model; using multilingual', model)
        model = 'multilingual'
    return {
        'model': model,
        'threads': int(_env_number('CHATTERBOX_THREADS', 0, 0, 256)),
        'expressiveness': _env_number('CHATTERBOX_EXPRESSIVENESS', 0.5, 0.25, 2.0),
        'voice_ref_audio': _env('CHATTERBOX_VOICE_REF_AUDIO'),
    }


def _resolve_language(raw, model: str) -> tuple[str, str]:
    """(language, the model that speaks it): Turbo's lines in another
    language go to Multilingual."""
    primary = voices.primary_language(raw)
    if primary in voices.LANGUAGES:
        if model == 'turbo' and primary not in voices.TURBO_LANGUAGES:
            log.info('Turbo speaks English only; Multilingual speaks the %s line', primary)
            return primary, 'multilingual'
        return primary, model
    spoken = ', '.join(voices.LANGUAGE_NAMES[code] for code in voices.LANGUAGES)
    if not primary:
        raise _AddonError(ERR_UNSUPPORTED_LANGUAGE,
                          f"Set the project's language first: Chatterbox speaks {spoken}.")
    raise _AddonError(ERR_UNSUPPORTED_LANGUAGE,
                      f'Chatterbox does not speak {raw!r}. It speaks {spoken}; '
                      f'pick another voice engine for other languages.')


def _seed(params: dict) -> int:
    try:
        return int(params.get('seed', 42)) & 0xFFFFFFFF or 1
    except (TypeError, ValueError):
        return 42


# ---------------------------------------------------------------------------
# ffmpeg, for references that are not PCM WAV
# ---------------------------------------------------------------------------
def _find_ffmpeg() -> str | None:
    for candidate in (_env('SUBTITLD_FFMPEG_EXECUTABLE'), _env('FFMPEG_EXECUTABLE')):
        if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
            return candidate
    return shutil.which('ffmpeg')


def _no_window_startupinfo():
    """Keep ffmpeg from flashing a console window on Windows GUI hosts."""
    if sys.platform != 'win32':
        return None
    si = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
    si.wShowWindow = subprocess.SW_HIDE  # type: ignore[attr-defined]
    return si


def _child_env() -> dict | None:
    """Environment for ffmpeg, or None to inherit ours unchanged.

    The frozen Linux bootloader prepends the bundle's `_internal/` to
    LD_LIBRARY_PATH, and a system ffmpeg that inherits it loads the bundle's
    libraries instead of its own. PyInstaller saves the host value in
    LD_LIBRARY_PATH_ORIG, so restore it for the child.
    """
    if not (getattr(sys, 'frozen', False) and sys.platform.startswith('linux')):
        return None
    env = dict(os.environ)
    original = env.get('LD_LIBRARY_PATH_ORIG')
    if original is not None:
        env['LD_LIBRARY_PATH'] = original
    else:
        env.pop('LD_LIBRARY_PATH', None)
    return env


def _read_reference(path: str) -> tuple:
    """(samples, rate): `path` itself if it is PCM WAV, else via ffmpeg."""
    try:
        return audio.read_wav(path)
    except audio.UnreadableAudio:
        pass
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        raise _AddonError(ERR_BAD_PARAMS,
                          f'The reference {Path(path).name} is not PCM WAV, and no ffmpeg was '
                          f'found to convert it. Use a WAV file.')
    scratch = Path(tempfile.mkdtemp(prefix='chatterbox-', dir=_env('SUBTITLD_TEMP_DIR') or None))
    try:
        out = scratch / 'reference.wav'
        cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-i', path,
               '-vn', '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le', str(out)]
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, env=_child_env(),
                              startupinfo=_no_window_startupinfo())
        if done.returncode != 0 or not out.is_file():
            tail = ' / '.join(done.stderr.decode('utf-8', 'replace').strip().splitlines()[-3:])
            raise _AddonError(ERR_BAD_PARAMS, f'Could not read the reference {Path(path).name}: {tail}')
        try:
            return audio.read_wav(out)
        except audio.UnreadableAudio as exc:
            raise _AddonError(ERR_BAD_PARAMS, f'Could not read the reference {Path(path).name}: {exc}') from exc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------------------
# The model: downloaded and loaded on first use, shared by every request
# ---------------------------------------------------------------------------
_pins: dict | None = None
_loaded = None              # engine.Multilingual or engine.Turbo
_loaded_key = None          # (model, threads)
_references: dict = {}      # (model, path, size, mtime) -> engine.Reference, a few kept
_model_lock = threading.Lock()

DISPLAY = {'multilingual': 'Chatterbox Multilingual', 'turbo': 'Chatterbox Turbo'}


def _pin_index() -> dict:
    global _pins
    if _pins is None:
        _pins = json.loads(_PINS_FILE.read_text(encoding='utf-8'))
    return _pins


def pins(model: str | None = None) -> list[dict]:
    """The pinned files a model reads (every model's, without one), each with
    its repository key, repository and revision."""
    from chatterbox_addon.engine import FILES

    index = _pin_index()
    wanted = set(FILES[model]) if model else {e for files in FILES.values() for e in files}
    return [{**pin, 'key': key, 'repo': index[key]['repo'], 'revision': index[key]['revision']}
            for key in index for pin in index[key]['files'] if (key, pin['path']) in wanted]


def model_files(model: str) -> dict:
    """{role: local path} of each graph and tokenizer a model reads."""
    from chatterbox_addon import engine

    by_entry = {(pin['key'], pin['path']): pin for pin in pins(model)}
    return engine.graph_files(model, lambda key, path: download.local_path(by_entry[(key, path)]))


def _megabytes(count: int) -> str:
    return f'{count / 1e6:,.0f} MB'


def _load(state: '_Request', options: dict, model: str):
    """Download (once) and load. The caller holds _model_lock."""
    global _loaded, _loaded_key
    from chatterbox_addon import engine  # numpy and onnxruntime: only once a line comes

    threads = options['threads'] or engine.default_threads()
    if _loaded is not None and _loaded_key == (model, threads):
        return _loaded
    todo = download.missing(pins(model))
    if todo:
        total = sum(pin['size'] for pin in todo)
        message = f'Downloading {DISPLAY[model]} ({_megabytes(total)})...'
        _emit_progress(state.req_id, 0.0, message)
        last = [0.0]

        def progress(done: int, total_bytes: int) -> None:
            now = time.monotonic()
            if now - last[0] >= 0.25 or done >= total_bytes:
                last[0] = now
                _emit_progress(state.req_id, 0.3 * done / max(1, total_bytes), message)

        started = time.monotonic()
        download.ensure(pins(model), progress, state.cancel.is_set)
        log.info('downloaded %s in %.1fs', _megabytes(total), time.monotonic() - started)
    _emit_progress(state.req_id, 0.3, f'Loading {DISPLAY[model]}...')
    started = time.monotonic()
    _loaded = _loaded_key = None   # one model in memory at a time
    _references.clear()
    _loaded = engine.load(model, model_files(model), threads)
    _loaded_key = (model, threads)
    log.info('loaded %s with %d threads in %.1fs', model, threads, time.monotonic() - started)
    return _loaded


def _reference(model, path: str):
    """The prepared reference for a clip, cached by path, size and mtime."""
    from chatterbox_addon import dsp, engine

    stat = os.stat(path)
    key = (model.name, os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    if key in _references:
        return _references[key]
    samples, rate = _read_reference(path)
    if len(samples) < rate * dsp.SHORTEST_SECONDS:
        raise _AddonError(ERR_BAD_PARAMS, f'The reference clip is only {len(samples) / rate:.2f} seconds long; '
                                          f'Chatterbox needs at least {dsp.SHORTEST_SECONDS:g} seconds of speech, '
                                          'and 5 to 20 seconds give the closest voice.')
    prepared = model.prepare_reference(dsp.resample(samples, rate, engine.SAMPLE_RATE))
    while len(_references) >= 16:
        _references.pop(next(iter(_references)))
    _references[key] = prepared
    return prepared


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _handle_synthesize(state: _Request, params: dict) -> None:
    req_id = state.req_id
    text = ' '.join(str(params.get('text') or '').split())
    output_path = params.get('output_path')
    if not text:
        _emit_error(req_id, ERR_BAD_PARAMS, 'text is empty')
        return
    if not isinstance(output_path, str) or not output_path.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'output_path is required')
        return
    options = _options()
    try:
        language, model_name = _resolve_language(params.get('language'), options['model'])
    except _AddonError as exc:
        _emit_error(req_id, exc.code, exc.message)
        return
    voice_id = str(params.get('voice') or '') or voices.CLONE
    voice = voices.by_id(voice_id)
    if voice is None:
        _emit_error(req_id, ERR_UNSUPPORTED_VOICE, f'unknown voice {voice_id!r}')
        return
    seed = _seed(params)

    if voice.id == voices.CLONE:
        reference = str(params.get('voice_ref_audio') or '') or options['voice_ref_audio']
        if not reference:
            _emit_error(req_id, ERR_BAD_PARAMS,
                        "The speaker's own voice needs a clip of it, and none came with the request. "
                        'Pick a reference clip in Configure, or a preset voice.')
            return
        if not os.path.isfile(reference):
            _emit_error(req_id, ERR_BAD_PARAMS, f'The reference clip is missing: {reference}')
            return
    else:
        reference = str(voices.clip_path(voice))

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        from chatterbox_addon import engine
        if state.cancel.is_set():
            raise engine.Cancelled()
        with _model_lock:
            model = _load(state, options, model_name)
            if hasattr(model, 'exaggeration'):
                model.exaggeration = options['expressiveness']
            if state.cancel.is_set():
                raise engine.Cancelled()
            prepared = _reference(model, reference)
            _emit_progress(req_id, 0.35, 'Speaking...')

            def progress(fraction: float) -> None:
                _emit_progress(req_id, 0.35 + 0.6 * fraction, 'Speaking...')

            log.info('synthesize %s: model=%s voice=%s language=%s seed=%d chars=%d',
                     req_id, model_name, voice.id, language, seed, len(text))
            started = time.monotonic()
            wav = model.synthesize(text, prepared, language=language, seed=seed,
                                   progress=progress, cancelled=state.cancel.is_set)
            took = time.monotonic() - started
        if state.cancel.is_set():
            raise engine.Cancelled()
        audio.write_wav(Path(output_path), wav, engine.SAMPLE_RATE)
        duration = len(wav) / engine.SAMPLE_RATE
        log.info('synthesize %s: %.2fs of audio in %.2fs', req_id, duration, took)
        outcome = ('result', {
            'path': output_path,
            'duration_sec': round(duration, 3),
            'sample_rate': engine.SAMPLE_RATE,
            'channels': 1,
            'voice': voice.id,
        })
    except (download.Cancelled, _cancelled_type()):
        log.info('synthesize %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except download.DownloadError as exc:
        log.warning('synthesize %s: download failed: %s', req_id, exc)
        outcome = ('error', ERR_NETWORK, f'Could not download the model: {exc}', True)
    except _AddonError as exc:
        log.warning('synthesize %s failed: [%s] %s', req_id, exc.code, exc.message)
        outcome = ('error', exc.code, exc.message, exc.retryable)
    except MemoryError:
        outcome = ('error', ERR_OOM, 'Out of memory. Chatterbox needs about 2 GB free '
                                     '(Turbo about 1.2 GB).', False)
    except OSError as exc:
        log.exception('synthesize %s failed', req_id)
        if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
            outcome = ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('synthesize %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _cancelled_type():
    from chatterbox_addon import engine
    return engine.Cancelled


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'chatterbox-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'tts.synthesize',
            'languages': list(voices.LANGUAGES),
            'voices': voices.manifest_voices(),
            'voice_clone': True,
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'tts.synthesize':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('tts.synthesize without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_synthesize, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Check what the frozen bundle needs, without the network or the model.

    ONNX Runtime must load and run a graph, the presets and pins must be
    there, the Unicode database the tokenizers need, and the TLS and hashing
    modules the downloads use.
    """
    import ssl

    import numpy as np
    import onnxruntime as ort

    from chatterbox_addon import dsp, text as chatterbox_text

    # A one-node graph built in memory: Add(x, x).
    from onnxruntime import InferenceSession
    model = _tiny_graph()
    session = InferenceSession(model, providers=['CPUExecutionProvider'])
    doubled = session.run(None, {'x': np.ones(3, dtype=np.float32)})[0]
    missing = [v.id for v in voices.presets() if not voices.clip_path(v).is_file()]
    tone = np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000).astype(np.float32) * 0.1
    level = dsp.loudness(tone, 24000)
    # The GPT-2 pattern is built from the Unicode database the bundle carries.
    words = chatterbox_text._gpt2_pattern().findall("It's 3 o'clock [laugh]")
    # num2words and decimal are in the bundle.
    spelled = chatterbox_text.normalize_numbers('46', 'pt')
    ok = (bool(np.allclose(doubled, 2)) and not missing and -24 < level < -22 and len(words) == 9
          and spelled == 'quarenta e seis')
    report = {
        'ok': ok,
        'version': ADDON_VERSION,
        'onnxruntime': ort.__version__,
        'numpy': np.__version__,
        'presets': len(voices.presets()),
        'missing_presets': missing,
        'pins': len(pins()),
        'prepared': chatterbox_text.prepare_multilingual('Żółć, olá', 'pl'),
        'numbers': spelled,
        'loudness_440hz': round(level, 2),
        'openssl': ssl.OPENSSL_VERSION,
        'sha256': hashlib.sha256(b'').hexdigest()[:8],
        'ca_bundle': os.environ.get('SSL_CERT_FILE', ''),
    }
    # ASCII: a Windows console encodes cp1252, which has no combining accents.
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0 if ok else 1


def _tiny_graph() -> bytes:
    """A serialized ONNX model computing x + x, written without the onnx package."""
    def varint(n: int) -> bytes:
        out = b''
        while True:
            byte, n = n & 0x7F, n >> 7
            out += bytes([byte | (0x80 if n else 0)])
            if not n:
                return out

    def field(number: int, payload: bytes) -> bytes:  # length-delimited
        return varint(number << 3 | 2) + varint(len(payload)) + payload

    def number(field_no: int, value: int) -> bytes:   # varint
        return varint(field_no << 3) + varint(value)

    node = field(1, b'x') + field(1, b'x') + field(2, b'y') + field(4, b'Add')
    dim = field(1, number(1, 3))                                  # TensorShapeProto.Dimension
    tensor = number(1, 1) + field(2, dim)                         # elem_type FLOAT, shape
    value_type = field(1, tensor)                                 # TypeProto.tensor_type

    def value_info(name: bytes) -> bytes:
        return field(1, name) + field(2, value_type)

    graph = field(1, node) + field(2, b'g') + field(11, value_info(b'x')) + field(12, value_info(b'y'))
    opset = field(1, b'') + number(2, 13)
    return number(1, 8) + field(7, graph) + field(8, opset)


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'chatterbox-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('CHATTERBOX_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('chatterbox-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        _stop_workers()
    return rc


if __name__ == '__main__':
    sys.exit(main())
