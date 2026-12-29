import torch
from pathlib import Path
from analytics_cup.model import ModelConfig, Baller2Vec, FootyVec, FootyDex
from analytics_cup.data import displacement_tables

ROOT = Path(__file__).resolve().parents[2]
device = 'mps' if torch.backends.mps.is_available() else 'cpu'

models = {
    'footydex': (FootyDex, ROOT / 'checkpoints' / 'run7' / 'best.pt'),
    'footyvec': (FootyVec, ROOT / 'weights' / 'footyvec_run3e.pt'),
    'baller2vec': (Baller2Vec, ROOT / 'checkpoints' / 'best.pt'),
}
# ------------

def pick(logits: torch.Tensor, greedy: bool = False, top_p= None): #logits: either B,22,O or B,O for ball
    if greedy:
        return logits.argmax(dim=-1) # argmax over the logits
    
    else:
        lead = logits.shape[:-1] # preparing to view output this way after sampling the displacement
        n_classes = logits.shape[-1]
        probs = logits.softmax(dim=-1).reshape(-1, n_classes) # now BK,O

        if top_p is not None:
            sorted_p, idx = probs.sort(dim=-1, descending=True)
            drop = sorted_p.cumsum(dim=-1) - sorted_p > top_p
            sorted_p[drop] = 0
            probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)


        return torch.multinomial(probs, 1).view(lead)

@torch.no_grad()
def decode(out, tables, greedy=False, top_p=None):
    """Baller2Vec.forward output -> displacement of every agent at the last frame, metres [B, K, 3]."""
    player = pick(out["player"][0][:, -1], greedy, top_p)
    ball_xy = pick(out["ball_xy"][0][:, -1], greedy, top_p)
    ball_z = pick(out["ball_z"][0][:, -1], greedy, top_p)

    B, n_players = player.shape
    disp = torch.zeros(B, n_players + 1, 3, device=player.device)
    disp[:, 0, :2] = tables["ball"][ball_xy]
    disp[:, 0, 2] = tables["ball_z"][ball_z]
    disp[:, 1:, :2] = tables["player"][player]

    return disp

def step(X_last, disp, vocab):
    s = vocab["scale"]
    X_next = X_last.clone()
    X_next[:, :, 0] = X_last[:, :, 0] + disp[:, :, 0] / s["x"]
    X_next[:, :, 1] = X_last[:, :, 1] + disp[:, :, 1] / s["y"]
    X_next[:, :, 2] = X_last[:, :, 2] + disp[:, :, 2] / s["z"]
    X_next[:, :, 3] = 0.0
    X_next[:, :, 4] = 1.0
    if X_last.shape[-1] == 9:           # models with last_step: the move we just predicted is the new last step
        X_next[:, :, 5:8] = disp        # already in metres
        X_next[:, :, 8] = 1.0           # is_real
    return X_next

@torch.no_grad()
def generate(model, window, vocab, n_steps, greedy=False, top_p=None):
    """Roll the model forward n_steps frames from a real window -> generated frames [B, n_steps, K, n_feats]."""

    model.eval()
    T = model.config.T
    tables = displacement_tables(vocab, device=window["X"].device)

    X = window["X"]
    player = window["player"][:, -1:, :]
    team = window["team"][:, -1:, :]
    role = window["role"][:, -1:, :]

    for _ in range(n_steps):
        context = X[:, -T:, :, :]
        Tc = context.shape[1]
        data = {
            "X": context,
            "player": player.expand(-1, Tc, -1),
            "team": team.expand(-1, Tc, -1),
            "role": role.expand(-1, Tc, -1),
        }
        out = model(data)
        disp = decode(out, tables, greedy, top_p)
        X_next = step(X[:, -1, :, :], disp, vocab)
        X = torch.cat([X, X_next.unsqueeze(1)], dim=1)

    return X[:, -n_steps:, :, :]

def to_metres(X, vocab):
    s = vocab["scale"]
    return X[..., :3] * torch.tensor([s["x"], s["y"], s["z"]], device=X.device)

def load(model_name, device, checkpoint=None):
    model_class, ckpt_path = models[model_name]
    ckpt = torch.load(checkpoint or ckpt_path, map_location='cpu', weights_only=True)
    model = model_class(ModelConfig(**ckpt['model_config']))
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()
    return model

def pick_windows(val_df, val, T, K, n_steps, B):
    frames_left = torch.tensor(val_df["frames_left"].to_numpy()).view(-1, K)[:, 0]
    all_seen = val["X"][:, :, 4].min(dim=1).values == 1
    ok = (frames_left >= T + n_steps) & all_seen
    candidates = torch.nonzero(ok).squeeze(1)
    return candidates[torch.randint(len(candidates), (B,))]

