"""Shared playback state helpers for step-by-step visualisations.

The helpers here contain no model logic.  They only keep track of a step
index, a play/pause flag, a fractional time accumulator and the playback
speed.  Pages render their own frames from real model outputs and use a
timed ``st.fragment`` to call :func:`tick_playback` while playing, so an
animation never blocks the Streamlit script or keeps polling after pause.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import streamlit as st


def init_playback(prefix: str, total: int, *, step: int = 0, speed: float = 4.0,
                  playing: bool = False) -> None:
    """Initialise the session keys for one independent player."""
    total = max(0, int(total))
    st.session_state[f"{prefix}_total"] = total
    if f"{prefix}_step" not in st.session_state:
        st.session_state[f"{prefix}_step"] = int(np.clip(step, 0, total))
    else:
        st.session_state[f"{prefix}_step"] = int(
            np.clip(int(st.session_state[f"{prefix}_step"]), 0, total)
        )
    st.session_state.setdefault(f"{prefix}_playing", bool(playing))
    st.session_state.setdefault(f"{prefix}_accum", 0.0)
    st.session_state.setdefault(f"{prefix}_speed", float(speed))


def reset_playback(prefix: str, total: int, *, step: int = 0) -> None:
    """Reset a player when its underlying data/sample changes."""
    st.session_state[f"{prefix}_total"] = max(0, int(total))
    st.session_state[f"{prefix}_step"] = int(np.clip(step, 0, int(total)))
    st.session_state[f"{prefix}_playing"] = False
    st.session_state[f"{prefix}_accum"] = 0.0


def step_value(prefix: str, total: int | None = None) -> int:
    tot = int(st.session_state.get(f"{prefix}_total", 0) if total is None else total)
    return int(np.clip(int(st.session_state.get(f"{prefix}_step", 0)), 0, max(0, tot)))


def is_playing(prefix: str) -> bool:
    return bool(st.session_state.get(f"{prefix}_playing", False))


def tick_playback(prefix: str, dt: float) -> bool:
    """Advance the player by ``speed * dt`` steps.

    Returns ``True`` when the player has just reached the final step (and has
    therefore switched ``playing`` off).  Fractional progress is kept in the
    accumulator so a speed of 1 step/s advances once per second, not once per
    UI tick.
    """
    if not is_playing(prefix):
        return False
    total = max(0, int(st.session_state.get(f"{prefix}_total", 0)))
    step = step_value(prefix, total)
    if step >= total:
        st.session_state[f"{prefix}_playing"] = False
        st.session_state[f"{prefix}_accum"] = 0.0
        return True
    speed = max(0.1, float(st.session_state.get(f"{prefix}_speed", 4.0)))
    accum = float(st.session_state.get(f"{prefix}_accum", 0.0)) + speed * max(0.0, float(dt))
    advance = int(np.floor(accum + 1e-9))
    if advance < 1:
        st.session_state[f"{prefix}_accum"] = accum
        return False
    accum -= advance
    new_step = min(total, step + advance)
    st.session_state[f"{prefix}_step"] = new_step
    if new_step >= total:
        st.session_state[f"{prefix}_accum"] = 0.0
        st.session_state[f"{prefix}_playing"] = False
        return True
    st.session_state[f"{prefix}_accum"] = max(0.0, accum)
    return False


def render_playback_controls(prefix: str, *, label: str = "Playback speed (steps / second)",
                             default_speed: float = 4.0, speed_min: int = 1,
                             speed_max: int = 20, key_prefix: str | None = None) -> int:
    """Render Start/Pause, step, back, replay and speed controls.

    Call this outside the timed fragment.  Button clicks then cause a normal
    rerun which starts or stops the timed fragment cleanly.
    """
    total = max(0, int(st.session_state.get(f"{prefix}_total", 0)))
    step = step_value(prefix, total)
    playing = is_playing(prefix)
    st.session_state.setdefault(f"{prefix}_speed", float(default_speed))
    speed_val = float(np.clip(float(st.session_state.get(f"{prefix}_speed", default_speed)),
                              speed_min, speed_max))
    kp = key_prefix or prefix

    c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.0, 0.8, 0.9, 1.0, 1.5])
    with c1:
        if playing:
            play_label = "Pause"
        elif step >= total:
            play_label = "Replay"
        elif step == 0:
            play_label = "Start"
        else:
            play_label = "Resume"
        if st.button(play_label, key=f"{kp}_play", width="stretch", type="primary"):
            if playing:
                st.session_state[f"{prefix}_playing"] = False
            else:
                if step >= total:
                    st.session_state[f"{prefix}_step"] = 0
                    step = 0
                st.session_state[f"{prefix}_playing"] = True
                st.session_state[f"{prefix}_accum"] = 0.0
            playing = not playing
    with c2:
        if st.button("Step forward", key=f"{kp}_step_fwd", width="stretch"):
            st.session_state[f"{prefix}_playing"] = False
            st.session_state[f"{prefix}_step"] = int(np.clip(step + 1, 0, total))
            st.session_state[f"{prefix}_accum"] = 0.0
            playing = False
    with c3:
        if st.button("Back", key=f"{kp}_step_back", width="stretch"):
            st.session_state[f"{prefix}_playing"] = False
            st.session_state[f"{prefix}_step"] = int(np.clip(step - 1, 0, total))
            st.session_state[f"{prefix}_accum"] = 0.0
            playing = False
    with c4:
        if st.button("Restart", key=f"{kp}_restart", width="stretch"):
            st.session_state[f"{prefix}_playing"] = False
            st.session_state[f"{prefix}_step"] = 0
            st.session_state[f"{prefix}_accum"] = 0.0
            playing = False
    with c5:
        if st.button("Jump to end", key=f"{kp}_end", width="stretch"):
            st.session_state[f"{prefix}_playing"] = False
            st.session_state[f"{prefix}_step"] = total
            st.session_state[f"{prefix}_accum"] = 0.0
            playing = False
    with c6:
        st.session_state[f"{prefix}_speed"] = st.slider(
            label, int(speed_min), int(speed_max), int(round(speed_val)), step=1,
            key=f"_widget_{kp}_speed", help="Animation steps per second. The underlying model "
            "state is already computed, so higher speed only shows more frames per second.",
        )
    return step


def playback_status_text(prefix: str) -> str:
    total = int(st.session_state.get(f"{prefix}_total", 0))
    step = step_value(prefix, total)
    if is_playing(prefix):
        return f"Playing at {st.session_state.get(f'{prefix}_speed', 4)} step(s)/s - frame {step} of {total}."
    if step >= total:
        return f"Finished at frame {step} of {total}. Press Replay to run it again."
    return f"Paused at frame {step} of {total}."
