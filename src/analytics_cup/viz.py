"""Plot tracking frames on a pitch, and step through them in a notebook.

    from analytics_cup.viz import plot_frame, frame_viewer
    plot_frame(agents, corners, frame=1000, match_id=1886347)
    frame_viewer(agents, corners, match_id=1886347)   # slider + play button

`agents` is the long table (one row per agent per frame, ball has player_id == -1)
with columns frame, period, timestamp, player_id, x, y, is_detected (z and
possession.player_id are used if present). `corners` has one row per frame with the
image_corners_projection.* columns.
"""

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from mplsoccer import Pitch

from analytics_cup.data import match_path

BALL_ID = -1
HOME, AWAY = "#2b6cc4", "#e07a5f"
TEXT, MUTED, LINES = "#222222", "#7b7f8a", "#c8cce0"
CORNER_ORDER = ["top_left", "bottom_left", "bottom_right", "top_right"]  # walks the polygon edge


@dataclass
class MatchInfo:
    pitch_length: float
    pitch_width: float
    home_name: str
    away_name: str
    team: dict[int, str]  # player_id -> "home" / "away"
    number: dict[int, int]  # player_id -> shirt number
    name: dict[int, str]  # player_id -> short name


def match_info(match_id: int) -> MatchInfo:
    with open(match_path(match_id, "match.json")) as f:
        m = json.load(f)
    home_id = m["home_team"]["id"]
    players = m["players"]
    return MatchInfo(
        pitch_length=m["pitch_length"],
        pitch_width=m["pitch_width"],
        home_name=m["home_team"]["short_name"],
        away_name=m["away_team"]["short_name"],
        team={p["id"]: "home" if p["team_id"] == home_id else "away" for p in players},
        number={p["id"]: p["number"] for p in players},
        name={p["id"]: p["short_name"] for p in players},
    )


def _clock(ts) -> str:
    """Match clock as mm:ss.s, whether timestamp is a string or (via pd.read_json) a datetime."""
    if isinstance(ts, str):
        return ts
    ts = pd.Timestamp(ts)
    minutes = ts.hour * 60 + ts.minute
    return f"{minutes:02d}:{ts.second:02d}.{ts.microsecond // 100_000}"


def plot_frame(
    agents: pd.DataFrame,
    corners: pd.DataFrame | None,
    frame: int,
    match_id: int | None = None,
    info: MatchInfo | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Draw one frame. Filled markers = detected, hollow = extrapolated."""
    info = info or match_info(match_id)
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 7))
    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=info.pitch_length,
        pitch_width=info.pitch_width,
        pitch_color="white",
        line_color=LINES,
        linewidth=1.2,
        line_zorder=2,  # lines above the camera polygon
    )
    pitch.draw(ax=ax)

    # camera view: what the broadcast could see in this frame
    if corners is not None:
        row = corners.loc[corners["frame"] == frame]
        if len(row):
            r = row.iloc[0]
            pts = [
                (r[f"image_corners_projection.x_{c}"], r[f"image_corners_projection.y_{c}"]) for c in CORNER_ORDER
            ]
            if not np.isnan(np.asarray(pts, dtype=float)).any():
                ax.add_patch(Polygon(pts, closed=True, facecolor="#eef1f8", edgecolor=LINES, ls="--", zorder=1))

    f = agents.loc[agents["frame"] == frame]
    players = f[f["player_id"] != BALL_ID]
    ball = f[f["player_id"] == BALL_ID]
    carrier = f["possession.player_id"].iloc[0] if "possession.player_id" in f and len(f) else None

    for side, colour in (("home", HOME), ("away", AWAY)):
        team = players[players["player_id"].map(info.team) == side]
        for detected, face in ((True, colour), (False, "white")):
            sel = team[team["is_detected"] == detected]
            ax.scatter(sel["x"], sel["y"], s=260, c=face, edgecolors=colour, linewidths=2, zorder=3)
            for _, p in sel.iterrows():
                ax.text(
                    p["x"], p["y"], info.number.get(p["player_id"], ""),
                    color="white" if detected else colour,
                    fontsize=8, fontweight="bold", ha="center", va="center", zorder=4,
                )

    if carrier is not None and not pd.isna(carrier):
        c = players[players["player_id"] == carrier]
        ax.scatter(c["x"], c["y"], s=520, facecolors="none", edgecolors=TEXT, linewidths=1.2, zorder=2)

    ball_z = ""
    for _, b in ball.iterrows():
        detected = bool(b["is_detected"])
        ax.scatter(b["x"], b["y"], s=70, c=TEXT if detected else "white", edgecolors=TEXT, linewidths=1.5, zorder=5)
        if "z" in b and not pd.isna(b["z"]):
            ball_z = f"  ·  ball z {b['z']:.2f} m"

    n_det = int(players["is_detected"].sum())
    meta = f.iloc[0] if len(f) else None
    when = f"P{int(meta['period'])} · {_clock(meta['timestamp'])}" if meta is not None else "no data"
    ax.set_title(
        f"Frame {frame}  ·  {when}  ·  {n_det}/{len(players)} players detected{ball_z}",
        loc="left", fontsize=11, color=TEXT,
    )
    ax.text(
        0.0, -0.03,
        f"● {info.home_name} (blue)   ● {info.away_name} (salmon)   filled = detected, hollow = extrapolated, "
        "ring = in possession, shaded = camera view",
        transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top",
    )
    return ax


def frame_viewer(agents: pd.DataFrame, corners: pd.DataFrame | None, match_id: int, start: int | None = None):
    """Notebook widget: slider, prev/next buttons and play over every frame that has players."""
    import ipywidgets as widgets
    from IPython.display import display

    info = match_info(match_id)
    frames = np.sort(agents["frame"].unique())
    pos = int(np.searchsorted(frames, start)) if start is not None else 0

    slider = widgets.IntSlider(value=pos, min=0, max=len(frames) - 1, description="index", continuous_update=False,
                               layout=widgets.Layout(width="60%"))
    play = widgets.Play(value=pos, min=0, max=len(frames) - 1, interval=100, description="play")  # 100 ms = real time at 10 fps
    widgets.jslink((play, "value"), (slider, "value"))
    prev_btn, next_btn = widgets.Button(description="◀ prev"), widgets.Button(description="next ▶")
    jump = widgets.BoundedIntText(value=int(frames[pos]), min=int(frames[0]), max=int(frames[-1]),
                                  description="frame", layout=widgets.Layout(width="180px"))
    note = widgets.HTML()
    out = widgets.Output()

    def draw(i: int) -> None:
        frame = int(frames[i])
        gap = i > 0 and frame - int(frames[i - 1]) > 1
        note.value = (
            f"<span style='color:{AWAY}'>gap: {frame - int(frames[i - 1]) - 1} frames without players "
            f"before this one (replay or cutaway)</span>" if gap else ""
        )
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(10, 7))
            plot_frame(agents, corners, frame, info=info, ax=ax)
            plt.show()
            plt.close(fig)

    slider.observe(lambda c: draw(c["new"]), names="value")
    prev_btn.on_click(lambda _: setattr(slider, "value", max(slider.value - 1, 0)))
    next_btn.on_click(lambda _: setattr(slider, "value", min(slider.value + 1, slider.max)))
    jump.observe(lambda c: setattr(slider, "value", int(np.searchsorted(frames, c["new"]))), names="value")

    display(widgets.VBox([widgets.HBox([prev_btn, next_btn, play, slider]), widgets.HBox([jump, note]), out]))
    draw(pos)
