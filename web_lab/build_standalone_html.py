"""Build and synchronize the 100% offline standalone web_lab/index.html.

Injects:
  1. web_lab/weights_bundle.json -> <script id="weights-bundle" type="application/json">...</script>
  2. web_lab/tan_lab_engine.js   -> <script id="tan-lab-engine">...</script> (byte-for-byte exact)

Usage (from repo root or web_lab/):
    python web_lab/build_standalone_html.py
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path


WEB_LAB_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = WEB_LAB_DIR / "weights_bundle.json"
ENGINE_PATH = WEB_LAB_DIR / "tan_lab_engine.js"
INDEX_PATH = WEB_LAB_DIR / "index.html"

BUNDLE_START_MARKER = "<!-- TAN_WEIGHTS_BUNDLE_START -->"
BUNDLE_END_MARKER = "<!-- TAN_WEIGHTS_BUNDLE_END -->"
ENGINE_START_MARKER = "<!-- TAN_LAB_ENGINE_START -->"
ENGINE_END_MARKER = "<!-- TAN_LAB_ENGINE_END -->"


class _ParityCheckParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.scripts = []
        self._in_script = False
        self._cur = None
        self._chunks = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() == "script":
            self._in_script = True
            self._cur = {k.lower(): (v if v is not None else "") for k, v in attrs}
            self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._chunks.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._in_script:
            self._chunks.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._in_script:
            self._chunks.append(f"&#{name};")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self._cur["text"] = "".join(self._chunks)
            self.scripts.append(self._cur)
            self._in_script = False
            self._cur = None
            self._chunks = []


def _replace_between_markers(
    text: str,
    start_marker: str,
    end_marker: str,
    inner_replacement: str,
) -> str:
    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise RuntimeError(
            f"Could not locate marker pair {start_marker!r} ... {end_marker!r} in {INDEX_PATH.name}"
        )
    prefix = text[: start_idx + len(start_marker)]
    suffix = text[end_idx:]
    return prefix + inner_replacement + suffix


def build_standalone_html() -> None:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Missing weights bundle: {WEIGHTS_PATH}")
    if not ENGINE_PATH.is_file():
        raise FileNotFoundError(f"Missing engine JS: {ENGINE_PATH}")
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"Missing HTML template: {INDEX_PATH}")

    weights_raw = WEIGHTS_PATH.read_text(encoding="utf-8")
    weights_obj = json.loads(weights_raw)
    weights_text = weights_raw.strip()

    engine_text = ENGINE_PATH.read_text(encoding="utf-8")

    if "</script" in weights_text.lower():
        raise ValueError("weights_bundle.json contains literal '</script', unsafe for inline script")
    if "</script" in engine_text.lower():
        raise ValueError("tan_lab_engine.js contains literal '</script', unsafe for inline script")

    html_text = INDEX_PATH.read_text(encoding="utf-8")

    bundle_tag = f'<script id="weights-bundle" type="application/json">{weights_text}</script>'
    engine_tag = f'<script id="tan-lab-engine">{engine_text}</script>'

    html_text = _replace_between_markers(html_text, BUNDLE_START_MARKER, BUNDLE_END_MARKER, bundle_tag)
    html_text = _replace_between_markers(html_text, ENGINE_START_MARKER, ENGINE_END_MARKER, engine_tag)

    # Audit offline/portability constraints before writing
    if re.search(r"https?://", html_text, re.I):
        raise ValueError("Offline check failed: http:// or https:// found in built index.html")
    if re.search(r'<script[^>]*type\s*=\s*["\']module["\']', html_text, re.I):
        raise ValueError("Offline check failed: <script type='module'> found in built index.html")
    if re.search(r"(?:[A-Za-z]:\\Users\\|[A-Za-z]:/Users/|/mnt/[a-z]/Users/)", html_text, re.I):
        raise ValueError("Portability check failed: absolute user path found in built index.html")

    with INDEX_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(html_text)

    # Round-trip parity verification via HTMLParser
    written_html = INDEX_PATH.read_text(encoding="utf-8")
    parser = _ParityCheckParser()
    parser.feed(written_html)
    parser.close()

    bundle_scripts = [s for s in parser.scripts if s.get("id") == "weights-bundle"]
    engine_scripts = [s for s in parser.scripts if s.get("id") == "tan-lab-engine"]
    if len(bundle_scripts) != 1 or len(engine_scripts) != 1:
        raise RuntimeError("Expected exactly one weights-bundle and one tan-lab-engine script tag")

    if json.loads(bundle_scripts[0]["text"]) != weights_obj:
        raise RuntimeError("Round-trip weights-bundle JSON mismatch")
    if engine_scripts[0]["text"] != engine_text:
        raise RuntimeError("Round-trip tan-lab-engine byte-for-byte mismatch")

    print(
        f"[OK] Built standalone {INDEX_PATH.name} "
        f"({len(written_html):,} chars; weights={len(weights_text):,} chars; "
        f"engine={len(engine_text):,} chars exact match)"
    )


if __name__ == "__main__":
    build_standalone_html()
