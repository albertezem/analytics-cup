"""Score a FootyDex or FootyVec checkpoint on the validation matches.

    uv run python -m analytics_cup.evaluate footydex
    uv run python -m analytics_cup.evaluate footyvec      # movement only

1. Movement: roll the model forward 3 s and compare with physics (repeat the last step).
2. Player guessing (FootyDex only): hide all 22 IDs and see how often it finds the right player,
   against a baseline that only knows each player's average spot in the team.

Never uses the test matches.
"""

import argparse
import torch
from analytics_cup.data import get_split, load_stage, load_vocab
from analytics_cup.sample import generate, load, to_metres
from analytics_cup.train3 import pick_device, run7_vocab

GROUPS = {
    'GK': 'GK',
    'CB': 'CB', 'LCB': 'CB', 'RCB': 'CB',
    'LB': 'FB', 'RB': 'FB', 'LWB': 'FB', 'RWB': 'FB',
    'DM': 'CM', 'LDM': 'CM', 'RDM': 'CM', 'AM': 'CM',
    'LM': 'wide', 'RM': 'wide', 'LW': 'wide', 'RW': 'wide',
    'CF': 'FW', 'LF': 'FW', 'RF': 'FW',
}

def windows(data, starts, n):
    """n consecutive frames from each start: every tensor becomes [B, n, ...]."""
    ix = starts[:, None] + torch.arange(n)
    return {k: data[k][ix] for k in ('X', 'player', 'team', 'role')}

# --- movement ---

@torch.no_grad()
def movement_errors(model, val, vocab, device, n_clips=1024, seconds=(0.1, 0.5, 1, 2, 3)):
    """Mean distance to the true position. Only agents detected for the last 0.5 s and at the scored frame."""
    T, n_steps = model.config.T, int(max(seconds) * 10)
    starts = torch.nonzero(val['frames_left'] >= T + n_steps).squeeze(1)
    starts = starts[torch.randperm(len(starts))[:n_clips]]

    clip = windows(val, starts, T + n_steps)
    pos = to_metres(clip['X'], vocab)[..., :2]                         # [B, T + n_steps, K, 2]
    detected = clip['X'][..., 3] == 0
    unchanged = (clip['player'] == clip['player'][:, T-1:T]).all(dim=1)  # no substitution in the clip
    recent = detected[:, T-6:T].all(dim=1) & unchanged

    generated = []
    for i in range(0, len(starts), 64):
        past = {k: v[i:i+64, :T].to(device) for k, v in clip.items()}
        generated.append(generate(model, past, vocab, n_steps, greedy=True).cpu())
    model_pos = to_metres(torch.cat(generated), vocab)[..., :2]

    now = pos[:, T-1]
    last_step = now - pos[:, T-2]

    for name, slots in (('players', slice(1, None)), ('ball', slice(0, 1))):
        print(f'\n{name}: average error in metres\n  ahead   physics   model')
        for s in seconds:
            h = int(s * 10)
            ok = (recent & detected[:, T-1+h])[:, slots]
            error = lambda p: (p - pos[:, T-1+h]).norm(dim=-1)[:, slots][ok].mean().item()
            print(f'  {s:>3} s   {error(now + h * last_step):7.3f}   {error(model_pos[:, h-1]):.3f}')

# --- player guessing ---

def spot_in_team(X, team, vocab):
    """Where each player stands compared with the middle of their own team, in metres [..., 22, 2].

    The away team is turned around, so every player attacks the same way. Relative positions
    say more about who someone is than absolute ones: the whole team shifts with the ball.
    """
    pos = to_metres(X, vocab)[..., 1:, :2]
    pos = torch.where(team[..., 1:, None] == 2, -pos, pos)
    home, away = pos[..., :11, :], pos[..., 11:, :]
    return torch.cat([home - home.mean(-2, keepdim=True), away - away.mean(-2, keepdim=True)], dim=-2)

def average_spots(df, vocab, every=10):
    """Each player's average spot in the train matches [n_player, 2], from every 10th frame. inf = not in train."""
    K = vocab['K']
    train = df[df['split'] == 'train']
    X = torch.tensor(train[vocab['feats']].to_numpy()).view(-1, K, len(vocab['feats']))[::every]
    team = torch.tensor(train['team_idx'].to_numpy()).view(-1, K)[::every]
    player = torch.tensor(train['pidx'].to_numpy()).view(-1, K)[::every]

    spot, pid = spot_in_team(X, team, vocab), player[:, 1:]
    seen = X[:, 1:, 3] == 0
    n = max(vocab['pid2idx'].values()) + 1
    total = torch.zeros(n, 2).index_add_(0, pid[seen], spot[seen])
    count = torch.bincount(pid[seen], minlength=n)[:, None]
    return torch.where(count > 0, total / count.clamp(min=1), float('inf'))

def position_groups(df, vocab):
    """(match_id, pidx) -> position group. Only used for scoring, the model never sees it."""
    names = {i: r for r, i in vocab['role2idx'].items()}
    rows = df[df['team_idx'] != 0].drop_duplicates(['match_id', 'pidx'])
    return {(m, p): GROUPS.get(names.get(r)) for m, p, r in zip(rows['match_id'], rows['pidx'], rows['role_idx'])}

def true_rank(scores, target):
    """1 = the true player got the best score. scores [n, C], target [n]. Ties count against us."""
    return (scores >= scores.gather(1, target[:, None])).sum(dim=1)

@torch.no_grad()
def player_guessing(model, val, df, vocab, device, n_windows=2048):
    avg = average_spots(df, vocab)
    val_df = df[df['split'] == 'val']
    groups = position_groups(val_df, vocab)
    match_ids = val_df['match_id'].drop_duplicates().tolist()
    val_rows = val_df[val_df['team_idx'] != 0].drop_duplicates(['match_id', 'pidx'])
    team_of = {(m, p): t for m, p, t in zip(val_rows['match_id'], val_rows['pidx'], val_rows['team_idx'])}
    n_matches = df[(df['split'] == 'train') & (df['team_idx'] != 0)].groupby('pidx')['match_id'].nunique()

    league = torch.arange(2, len(avg))                                 # 0 = unknown, 1 = ball
    starts = val['starts'][torch.randperm(len(val['starts']))[:n_windows]]
    rows = {k: [] for k in ('pid', 'model', 'base', 'model_group', 'base_group', 'n_group', 'model_team', 'base_team', 'n_team', 'n', 'model_league', 'base_league')}

    for i in range(0, len(starts), 64):
        b = starts[i:i+64]
        w = windows(val, b, model.config.T)
        match = val['match'][b]
        cands = val['cands'][match]                                    # [B, C]
        on_device = {k: v.to(device) for k, v in w.items()}

        # Score the whole league once, then restrict the candidate set below.
        on_device['cands'] = league.expand(len(b), -1).to(device)
        model_scores = model(on_device, hide_frac=1.0)['mpp'][0].cpu()
        pid = w['player'][:, -1, 1:]

        # baseline: the player's average spot in this window -> whose average spot is nearest
        spot = spot_in_team(w['X'], w['team'], vocab)                    # [B, T, 22, 2]
        seen = ((w['X'][:, :, 1:, 3] == 0) & (w['player'][:, :, 1:] == pid[:, None]))[..., None]
        fair = seen.squeeze(-1).any(dim=1) & (pid != 0)
        where = (spot * seen).sum(dim=1) / seen.sum(dim=1).clamp(min=1)                   # [B, 22, 2]
        base_scores = -(where[:, :, None] - avg[league]).norm(dim=-1)                       # [B, 22, league]

        # who may be picked: [B, 22, league]
        in_match = (league[None, :, None] == cands[:, None]).any(-1)                     # [B, league]
        group_of = [[groups.get((match_ids[m], p)) for p in league.tolist()] for m in match.tolist()]
        same_group = torch.tensor([[[g is not None and g == row[p - 2] for g in row] for p in ps]
                                   for row, ps in zip(group_of, pid.clamp(min=2).tolist())])

        # the same, but only the player's own team. Fairer to the baseline, which can't tell the teams apart
        teams = torch.tensor([[team_of.get((match_ids[m], p), 0) for p in league.tolist()] for m in match.tolist()])
        own_team = teams[:, None] == w['team'][:, -1, 1:, None]                           # [B, 22, league]

        picks = in_match[:, None].expand(-1, 22, -1)[fair]
        same_group = same_group[fair] & picks
        own_team = own_team[fair] & picks
        target = pid[fair] - 2
        rows['pid'].append(pid[fair])
        rows['n'].append(picks.sum(1))
        rows['n_group'].append(same_group.sum(1))
        rows['n_team'].append(own_team.sum(1))
        for name, scores in (('model', model_scores[fair]), ('base', base_scores[fair])):
            rows[name].append(true_rank(scores.masked_fill(~picks, float('-inf')), target))
            rows[f'{name}_group'].append(true_rank(scores.masked_fill(~same_group, float('-inf')), target))
            rows[f'{name}_team'].append(true_rank(scores.masked_fill(~own_team, float('-inf')), target))
            rows[f'{name}_league'].append(true_rank(scores, target))

    r = {k: torch.cat(v) for k, v in rows.items()}
    top1 = lambda rank: f'{(rank == 1).float().mean():6.1%}'
    chance = lambda n: f'{(1 / n.float()).mean():6.1%}'
    many = torch.tensor([n_matches.get(p, 0) > 1 for p in r['pid'].tolist()])
    real_choice = r['n_group'] > 1                                     # skip groups with nobody else in them

    print(f"\nplayer guessing: {len(r['pid']):,} hidden players, {r['pid'].unique().numel()} different ones")
    print('                                chance  avg position  model')
    print(f"  everyone in the match         {chance(r['n'])}  {top1(r['base'])}        {top1(r['model'])}")
    print(f"  own team only                 {chance(r['n_team'])}  {top1(r['base_team'])}        {top1(r['model_team'])}")
    print(f"  same position group           {chance(r['n_group'][real_choice])}  {top1(r['base_group'][real_choice])}        {top1(r['model_group'][real_choice])}")
    for name, m in (('1 training match ', ~many), ('2+ training matches', many)):
        if m.any():
            print(f"  in match, {name:<19} {chance(r['n'][m])}  {top1(r['base'][m])}        {top1(r['model'][m])}")
    print(f"  whole league ({len(league)}), top-1   {1 / len(league):6.1%}  {top1(r['base_league'])}        {top1(r['model_league'])}")
    print(f"  whole league, median rank     {len(league) // 2:>6}  {r['base_league'].median().item():>6}        {r['model_league'].median().item():>6}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', choices=['footydex', 'footyvec'])
    parser.add_argument('--checkpoint', help='Override the default model checkpoint path')
    parser.add_argument('--clips', type=int, default=1024)
    parser.add_argument('--windows', type=int, default=2048)
    args = parser.parse_args()

    device = pick_device()
    vocab = run7_vocab() if args.model == 'footydex' else load_vocab()
    model = load(args.model, device, args.checkpoint)
    df = load_stage(['train', 'val'] if args.model == 'footydex' else ['val'])
    val_df = df[df['split'] == 'val']
    val = get_split(val_df, vocab, model.config)
    val['frames_left'] = torch.tensor(val_df['frames_left'].to_numpy()).view(-1, model.config.K)[:, 0]

    torch.manual_seed(0)                                               # same clips for every model
    movement_errors(model, val, vocab, device, n_clips=args.clips)
    if args.model == 'footydex':
        torch.manual_seed(0)
        player_guessing(model, val, df, vocab, device, n_windows=args.windows)
