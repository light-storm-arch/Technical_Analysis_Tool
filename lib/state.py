"""Session state, plus the small JSON files that outlive a session.

Live chart configuration lives in ``st.session_state``.  Named layouts and the
watchlist are persisted to two JSON files next to the app -- for a single user
that is the whole persistence story, and it keeps the files hand-editable.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from lib.registry import DEFINITIONS, PALETTE, new_spec

DATA_DIR = Path(os.environ.get("TA_DATA_DIR", Path(__file__).resolve().parent.parent))
LAYOUTS_FILE = DATA_DIR / "layouts.json"
WATCHLIST_FILE = DATA_DIR / "watchlist.json"

DEFAULT_WATCHLIST = ["SPY", "QQQ", "IWM", "VUG/VTV", "TLT"]

# A sane opening chart: trend context, the volume pane, and two oscillators.
DEFAULT_SPECS = [
    ("sma", {"length": 50}),
    ("sma", {"length": 200}),
    ("volume", {}),
    ("rsi", {}),
    ("macd", {}),
]

# Streamlit refuses writes to a key once its widget has been instantiated, so a
# layout chosen mid-run is parked here and applied at the top of the next run.
PENDING_LAYOUT = "_pending_layout"

# Per-spec widget keys, purged when a layout is applied so that restored specs
# pick up the saved parameters instead of the previous chart's widget state.
SPEC_WIDGET_PREFIXES = ("p_", "c_", "v_", "rm_")

LAYOUT_KEYS = (
    "symbol_input", "timeframe", "lookback", "price_style",
    "specs", "show_signals", "enabled_signals", "theme", "unified_hover",
    "ma_fast_id", "ma_slow_id",
)


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------

def _read_json(path: Path, fallback: Any) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return fallback
    except (json.JSONDecodeError, OSError) as exc:
        # A corrupt file should not brick the app; say so and carry on.
        st.warning(f"Could not read {path.name} ({exc}); using defaults.")
        return fallback


def _write_json(path: Path, payload: Any) -> None:
    """Write atomically so an interrupted save cannot truncate the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except Exception:
        Path(tmp).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------
# watchlist
# --------------------------------------------------------------------------

def load_watchlist() -> list[str]:
    items = _read_json(WATCHLIST_FILE, list(DEFAULT_WATCHLIST))
    return [str(x).upper() for x in items] if isinstance(items, list) else list(DEFAULT_WATCHLIST)


def save_watchlist(items: list[str]) -> None:
    _write_json(WATCHLIST_FILE, sorted({str(i).upper() for i in items}))


# --------------------------------------------------------------------------
# layouts
# --------------------------------------------------------------------------

def load_layouts() -> dict[str, dict]:
    data = _read_json(LAYOUTS_FILE, {})
    return data if isinstance(data, dict) else {}


def save_layout(name: str, layout: dict) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Layout needs a name.")
    layouts = load_layouts()
    layouts[name] = layout
    _write_json(LAYOUTS_FILE, layouts)


def delete_layout(name: str) -> None:
    layouts = load_layouts()
    layouts.pop(name, None)
    _write_json(LAYOUTS_FILE, layouts)


# --------------------------------------------------------------------------
# session state
# --------------------------------------------------------------------------

def default_specs() -> list[dict]:
    return [new_spec(key, i, params) for i, (key, params) in enumerate(DEFAULT_SPECS)]


def _discard(key: str) -> None:
    if key in st.session_state:
        del st.session_state[key]


def queue_layout(layout: dict) -> None:
    """Ask for ``layout`` to be applied at the start of the next script run."""
    st.session_state[PENDING_LAYOUT] = layout


def init_session() -> None:
    """Populate ``st.session_state`` on first run.  Idempotent.

    Must be called before any widget is created: it is also where a queued
    layout gets applied, and that write is only legal pre-widget.
    """
    ss = st.session_state
    ss.setdefault("symbol_input", "SPY")
    ss.setdefault("timeframe", "Daily")
    ss.setdefault("lookback", "2y")
    ss.setdefault("price_style", "Candles")
    ss.setdefault("theme", "Dark")
    ss.setdefault("unified_hover", True)
    ss.setdefault("show_signals", True)
    ss.setdefault("enabled_signals", None)     # None = every applicable type
    ss.setdefault("specs", default_specs())
    ss.setdefault("spec_counter", len(DEFAULT_SPECS))
    ss.setdefault("ma_fast_id", None)
    ss.setdefault("ma_slow_id", None)
    ss.setdefault("watchlist", load_watchlist())

    pending = ss.get(PENDING_LAYOUT)
    if pending is not None:
        _discard(PENDING_LAYOUT)
        apply_layout(pending)


def add_spec(key: str, params: dict | None = None) -> dict:
    """Append a new instance of ``key`` with its documented defaults."""
    ss = st.session_state
    index = ss["spec_counter"]
    ss["spec_counter"] = index + 1
    spec = new_spec(key, index, params)
    # Give each instance of the same indicator a distinct colour so a 5/50/200
    # stack is readable without the user touching the colour pickers.
    used = {s["color"] for s in ss["specs"]}
    for candidate in PALETTE:
        if candidate not in used:
            spec["color"] = candidate
            break
    ss["specs"].append(spec)
    return spec


def remove_spec(spec_id: str) -> None:
    ss = st.session_state
    ss["specs"] = [s for s in ss["specs"] if s["id"] != spec_id]
    for slot in ("ma_fast_id", "ma_slow_id"):
        if ss.get(slot) == spec_id:
            ss[slot] = None


def current_layout() -> dict:
    """Serialisable snapshot of everything that defines the current chart."""
    ss = st.session_state
    return {k: ss.get(k) for k in LAYOUT_KEYS}


def apply_layout(layout: dict) -> None:
    """Restore a saved layout, dropping anything the catalogue no longer knows.

    Only safe before widgets are instantiated -- go through :func:`queue_layout`
    from inside a callback or button handler.
    """
    ss = st.session_state
    for key in [k for k in list(ss) if k.startswith(SPEC_WIDGET_PREFIXES)]:
        _discard(key)
    # Let the signal multiselect re-seed itself from the restored enabled set.
    _discard("signal_pick")

    for key in LAYOUT_KEYS:
        if key not in layout:
            continue
        if key == "specs":
            specs = []
            for raw in layout["specs"] or []:
                if not isinstance(raw, dict) or raw.get("key") not in DEFINITIONS:
                    continue
                spec = new_spec(raw["key"], len(specs), raw.get("params") or {})
                spec["id"] = raw.get("id") or spec["id"]
                spec["color"] = raw.get("color") or spec["color"]
                spec["visible"] = bool(raw.get("visible", True))
                specs.append(spec)
            ss["specs"] = specs
            ss["spec_counter"] = max(ss.get("spec_counter", 0), len(specs) + 1)
        else:
            ss[key] = layout[key]
