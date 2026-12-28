"""Rebuild the Run 7 feature table from SkillCorner tracking files, one match at a time."""

import json

import numpy as np
import pandas as pd

from analytics_cup.data import (
    PROCESSED_DIR,
    TRACKING_FILE,
    download,
    match_ids,
    match_path,
)

K = 23
stale_cap = 50
feats = ["x_in", "y_in", "z_in", "stale_in", "been_seen_this_period"]
bins = {
    "player": {"width": 0.05, "n": 31},  # 31 x 31 at 0.05 m
    "ball": {"width": 0.10, "n": 51},  # 51 x 51 at 0.1 m
    "ball_z": {"width": 0.05, "n": 41},
}  # 41 at 0.05 m


def to_bin(d, width, n_bins):
    h = n_bins // 2  # 31 -> 15, so offsets -15..15
    k = np.rint(d / width)  # nearest bin centre: 0.07 -> 1, 0.02 -> 0
    return (np.clip(k, -h, h) + h).astype(np.int64)  # shift to 0..n_bins-1


def prepare_match(match_id):
    with match_path(match_id, "match.json").open() as f:
        match = json.load(f)
    # Match the notebook's float parsing exactly at displacement bin boundaries.
    records = pd.read_json(match_path(match_id, TRACKING_FILE), lines=True).to_dict(
        "records"
    )
    players = pd.json_normalize(
        records, record_path="player_data", meta=["frame", "period"]
    )
    ball = pd.DataFrame(
        [
            dict(r["ball_data"], frame=r["frame"], period=r["period"], player_id=-1)
            for r in records
            if r["player_data"]
        ]
    )
    del records
    agents = pd.concat([ball, players], ignore_index=True).sort_values(
        ["frame", "player_id"]
    )
    agents["match_id"] = match_id
    agents["split"] = (
        "test" if match_id in [2013725, 2015213, 2016236, 2017461] else "train"
    )
    if match_id in [2010085, 2011166]:
        agents["split"] = "val"
    roster = pd.json_normalize(match["players"]).rename(columns={"id": "player_id"})
    roster["is_home"] = roster.team_id == match["home_team"]["id"]
    stage = agents.merge(
        roster[["player_id", "team_id", "player_role.acronym", "is_home"]],
        how="left",
        on="player_id",
    )
    reverse = match["home_team_side"][0] == "right_to_left"
    flip = stage.period.map({1: reverse, 2: not reverse}).astype(bool)
    stage.loc[flip, ["x", "y"]] *= -1
    del agents, players, ball
    # ensure all attacks go one way
    # calculate targets
    # filter out breaks
    # include frames since detected, forward fill last detected position

    stage = stage.sort_values(["match_id", "player_id", "frame"])
    keys = ["match_id", "player_id", "period"]  # don't carry positions across half-time

    cols = ["x", "y", "z"]  # z only matters for the ball (NaN for players anyway)
    stage[[c + "_ff" for c in cols]] = (
        stage[cols]
        .where(stage["is_detected"])  # undetected -> NaN
        .groupby([stage[k] for k in keys])
        .ffill()
    )

    last_seen = (
        stage["frame"]
        .where(stage["is_detected"])
        .groupby([stage[k] for k in keys])
        .ffill()
    )
    stage["frames_since_detected"] = stage["frame"] - last_seen

    targets = stage.groupby(["match_id", "player_id", "period"])[
        ["x_ff", "y_ff", "z_ff"]
    ].shift(-1)

    stage = stage.join(targets.add_suffix("_next"))

    stage[["x_rel", "y_rel", "z_rel"]] = (
        stage[["x_ff_next", "y_ff_next", "z_ff_next"]].to_numpy()
        - stage[["x_ff", "y_ff", "z_ff"]].to_numpy()
    )
    d = stage[["x_rel", "y_rel", "z_rel"]].fillna(
        0.0
    )  # invalid/NaN rows -> centre bin (masked anyway)
    ball = stage["player_id"] == -1

    pb, bb, zb = bins["player"], bins["ball"], bins["ball_z"]

    px = to_bin(d["x_rel"], pb["width"], pb["n"])
    py = to_bin(d["y_rel"], pb["width"], pb["n"])
    bx = to_bin(d["x_rel"], bb["width"], bb["n"])
    by = to_bin(d["y_rel"], bb["width"], bb["n"])
    bz = to_bin(d["z_rel"], zb["width"], zb["n"])

    # class = x_bin * n + y_bin; decode with divmod(c, n), then (bin - n // 2) * width
    stage["y_xy"] = np.where(
        ball, bx * bb["n"] + by, px * pb["n"] + py
    )  # one class index per agent
    stage["y_z"] = np.where(ball, bz, 0)  # only used for the ball
    frames = (
        stage.groupby(["match_id", "period", "frame"])["is_detected"]
        .sum()
        .reset_index(name="n_det")
    )

    frames["has_next_frame"] = (
        frames.groupby(["match_id", "period"])["frame"].diff(-1) == -1
    )
    frames["is_valid"] = frames["n_det"] > 0

    stage = pd.merge(stage, frames, how="left", on=["match_id", "period", "frame"])

    g = stage.groupby(["match_id", "player_id", "period"])
    stage["det_next"] = g["is_detected"].shift(-1, fill_value=False).astype(bool)
    stage["player_has_next"] = g["frame"].diff(-1) == -1

    stage["is_valid_for_loss"] = (
        stage["is_detected"].astype(bool)  # seen at t      (implies frame t is valid)
        & stage["det_next"]  # seen at t+1    (implies frame t+1 is valid)
        & stage["player_has_next"]  # t+1 really is the next frame for this agent
        & stage["has_next_frame"]  # redundant with player_has_next, harmless to keep
    )

    stage.loc[~stage["is_valid_for_loss"], ["y_xy", "y_z"]] = -100
    stage.loc[stage["player_id"] != -1, "y_z"] = -100

    # keep only what the model needs
    keep_cols = [
        "match_id",
        "split",
        "period",
        "frame",
        "player_id",
        "x_ff",
        "y_ff",
        "z_ff",
        "frames_since_detected",
        "is_detected",
        "team_id",
        "is_home",
        "player_role.acronym",
        "y_xy",
        "y_z",
        "is_valid_for_loss",
        "is_valid",
        "has_next_frame",
    ]
    stage = stage[keep_cols].copy()

    stage["period"] = stage["period"].astype(int)
    stage["is_detected"] = stage["is_detected"].astype(bool)
    stage["is_valid"] = stage["is_valid"].astype(bool)
    stage["has_next_frame"] = stage["has_next_frame"].astype(bool)

    is_ball = stage["player_id"] == -1

    # team index: 0 = ball, 1 = home, 2 = away
    stage["team_idx"] = np.where(stage["is_home"].eq(True), 1, 2)
    stage.loc[is_ball, "team_idx"] = 0

    # model inputs: no NaN, roughly between -1 and 1

    stage["x_in"] = stage["x_ff"] / 52.5
    stage["y_in"] = stage["y_ff"] / 34
    stage["z_in"] = np.where(is_ball, stage["z_ff"] / 3, 0)  # players have no z
    stage["stale_in"] = stage["frames_since_detected"].clip(upper=stale_cap) / stale_cap
    stage["been_seen_this_period"] = (
        stage["x_ff"].notna().astype(float)
    )  # 0 before an agent's first detection

    # rows before an agent's first detection have no position yet
    stage["x_in"] = stage["x_in"].fillna(0)
    stage["y_in"] = stage["y_in"].fillna(0)
    stage["z_in"] = stage["z_in"].fillna(0)
    stage["stale_in"] = stage["stale_in"].fillna(1)

    # no det_in: detected is exactly stale_in == 0

    stage[feats] = stage[feats].astype("float32")

    # segments: runs of consecutive valid frames. windows must sit inside one segment
    seg_frames = stage[["match_id", "period", "frame", "is_valid"]].drop_duplicates(
        ["match_id", "frame"]
    )
    seg_frames = seg_frames.sort_values(["match_id", "frame"]).reset_index(drop=True)

    g = seg_frames.groupby(["match_id", "period"])
    seg_frames["prev_is_consecutive"] = g["frame"].diff() == 1
    seg_frames["prev_is_valid"] = g["is_valid"].shift(1, fill_value=False)

    # a segment starts at a valid frame whose previous frame is missing or invalid
    continues = seg_frames["prev_is_consecutive"] & seg_frames["prev_is_valid"]
    seg_frames["seg_start"] = seg_frames["is_valid"] & ~continues
    seg_frames["seg_id"] = seg_frames["seg_start"].cumsum()
    seg_frames.loc[~seg_frames["is_valid"], "seg_id"] = -1  # -1 = not in any segment

    # frames_left = how many more frames the segment has after this one
    # a window of T frames can start here if frames_left >= T
    valid_frames = seg_frames[seg_frames["is_valid"]]
    seg_frames["frames_left"] = valid_frames.groupby("seg_id").cumcount(ascending=False)
    seg_frames["frames_left"] = seg_frames["frames_left"].fillna(-1).astype(int)

    stage = pd.merge(
        stage,
        seg_frames[["match_id", "frame", "seg_id", "frames_left"]],
        how="left",
        on=["match_id", "frame"],
    )

    # fixed slot order inside each frame: ball, then home, then away (each sorted by player_id)
    stage = stage.sort_values(
        ["match_id", "frame", "team_idx", "player_id"]
    ).reset_index(drop=True)
    stage["slot"] = stage.groupby(["match_id", "frame"]).cumcount()
    if not stage.groupby("frame").size().eq(K).all():
        raise ValueError(f"Expected {K} agents per frame in match {match_id}")
    return stage[
        [
            "match_id",
            "split",
            "period",
            "frame",
            "slot",
            "seg_id",
            "frames_left",
            *feats,
            "player_id",
            "player_role.acronym",
            "team_idx",
            "y_xy",
            "y_z",
            "is_valid_for_loss",
        ]
    ]


def prepare():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    offset = 0
    ids = sorted(match_ids())
    for number, mid in enumerate(ids, 1):
        print(f"Preparing match {number}/{len(ids)} ({mid})", flush=True)
        for kind in ("match.json", TRACKING_FILE):
            download(f"data/matches/{mid}/{mid}_{kind}", lfs=kind == TRACKING_FILE)
        part = prepare_match(mid)
        part.loc[part.seg_id >= 0, "seg_id"] += offset
        offset = part.seg_id.max()
        parts.append(part)
    stage = pd.concat(parts, ignore_index=True)
    del parts
    is_ball = stage.player_id == -1
    # player index: 0 = unknown, 1 = ball, 2+ = players seen in train
    train_players = stage[(stage["split"] == "train") & ~is_ball]["player_id"].unique()
    train_players = sorted(train_players)

    pid2idx = {-1: 1}
    for i, player_id in enumerate(train_players):
        pid2idx[int(player_id)] = i + 2

    stage["pidx"] = stage["player_id"].map(pid2idx).fillna(0).astype(int)

    # role index: 0 = unknown, 1+ = roles seen in train (the ball gets its own role)
    stage.loc[is_ball, "player_role.acronym"] = "BALL"

    train_roles = (
        stage[stage["split"] == "train"]["player_role.acronym"].dropna().unique()
    )
    train_roles = sorted(train_roles)

    role2idx = {}
    for i, role in enumerate(train_roles):
        role2idx[role] = i + 1

    stage["role_idx"] = stage["player_role.acronym"].map(role2idx).fillna(0).astype(int)

    # final DL-ready table
    dl_cols = [
        "match_id",
        "split",
        "period",
        "frame",
        "slot",
        "seg_id",
        "frames_left",
        "x_in",
        "y_in",
        "z_in",
        "stale_in",
        "been_seen_this_period",
        "pidx",
        "team_idx",
        "role_idx",
        "y_xy",
        "y_z",
        "is_valid_for_loss",
    ]
    stage = stage[dl_cols]

    # sanity checks
    is_ball = stage["team_idx"] == 0
    valid = stage["is_valid_for_loss"]

    assert stage[feats].notna().all().all()
    assert (stage[~valid]["y_xy"] == -100).all()
    assert (stage[~valid]["y_z"] == -100).all()
    assert (stage[~is_ball]["y_z"] == -100).all()
    assert (
        stage[valid & ~is_ball]["y_xy"].between(0, bins["player"]["n"] ** 2 - 1).all()
    )
    assert stage[valid & is_ball]["y_xy"].between(0, bins["ball"]["n"] ** 2 - 1).all()
    assert stage[valid & is_ball]["y_z"].between(0, bins["ball_z"]["n"] - 1).all()
    assert (stage[valid]["seg_id"] >= 0).all()  # every scored row sits inside a segment

    print("players valid for loss:", valid[~is_ball].mean().round(3))
    print("ball valid for loss:", valid[is_ball].mean().round(3))
    team2idx = {"ball": 0, "home": 1, "away": 2}  # matches team_idx above
    vocab = {
        "pid2idx": pid2idx,
        "role2idx": role2idx,
        "team2idx": team2idx,
        "feats": feats,
        "K": K,
        "stale_cap": stale_cap,
        "scale": {"x": 52.5, "y": 34, "z": 3},
        "bins": bins,
        "n_xy_player": bins["player"]["n"] ** 2,  # 961
        "n_xy_ball": bins["ball"]["n"] ** 2,  # 2601
        "n_z_ball": bins["ball_z"]["n"],
    }  # 41

    stage.to_parquet(PROCESSED_DIR / "stage.parquet", index=False)
    (PROCESSED_DIR / "vocab.json").write_text(json.dumps(vocab, indent=1))
    print(f"Prepared {len(stage):,} rows in {PROCESSED_DIR}")


if __name__ == "__main__":
    prepare()
