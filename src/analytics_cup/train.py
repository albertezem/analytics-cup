import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass, asdict
from pathlib import Path
from analytics_cup.model import Baller2Vec, ModelConfig
import pandas as pd
import json
from analytics_cup.data import get_batch, get_split, load_stage, load_vocab

#-----------
@dataclass
class TrainConfig:
    B: int = 16
    lr: float = 3e-4
    max_iters: int = 1000000
    eval_interval: int = 500   # steps between estimate_loss calls
    eval_iters: int = 100  
    device: str = 'mps'
    seed: int = 1337
    out_dir: str = 'checkpoints'
    resume: bool = False
#-----------
def fmt(l):
    return f"{l['total']:.3f} (ball {l['ball_xy']:.2f}, z {l['ball_z']:.2f}, player {l['player']:.2f})"

@torch.no_grad()
def estimate_loss(model, splits, mconfig, tconfig):
    """Average each head's loss over eval_iters random batches, per split."""
    model.eval()                                    # ID dropout off
    out = {}
    for name, data in splits.items():               # {'train': train, 'val': val}
        totals = {}
        for _ in range(tconfig.eval_iters):
            batch = get_batch(mconfig, tconfig, data)
            for head, (_, loss) in model(batch).items():
                totals[head] = totals.get(head, 0.0) + loss.item()
        out[name] = {head: s / tconfig.eval_iters for head, s in totals.items()}
        out[name]['total'] = sum(out[name].values())
    model.train()                                   # back to training mode
    return out

def save_checkpoint(path, model, optimizer, mconfig, tconfig, step, val_loss):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model': model.state_dict(),            # all weights + buffers
        'optimizer': optimizer.state_dict(),    # AdamW moments, so you can resume
        'model_config': asdict(mconfig),        # plain dict: how to rebuild the model
        'train_config': asdict(tconfig),        # record of how it was trained
        'step': step,
        'val_loss': val_loss,
    }, path)

def load_model(path, device='mps'):
    ckpt = torch.load(path, map_location=device)
    config = ModelConfig(**ckpt['model_config'])
    model = Baller2Vec(config).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, config, ckpt

if __name__ == '__main__':
    tconfig = TrainConfig()
    torch.manual_seed(tconfig.seed)
    device = tconfig.device

    df = load_stage()
    vocab = load_vocab()
    last_path = Path(tconfig.out_dir) / 'last.pt'
    best_path = Path(tconfig.out_dir) / 'best.pt'

    if tconfig.resume and last_path.exists():
        model, mconfig, ckpt = load_model(last_path, device)
        model.train()     

        optimizer = torch.optim.AdamW(model.parameters(), lr=tconfig.lr)   
        optimizer.load_state_dict(ckpt['optimizer'])

        start_step = ckpt['step'] + 1
        best_val = ckpt['val_loss']
        print(f'resuming from step {start_step}, best val {best_val:.3f}')    
    else:
        mconfig = ModelConfig(
            n_feats=len(vocab['feats']),
            n_player=max(vocab['pid2idx'].values()) + 1,
            n_team=max(vocab['team2idx'].values()) + 1,
            n_role=max(vocab['role2idx'].values()) + 1,
            K=vocab['K'],
            n_xy_player=vocab['n_xy_player'],
            n_xy_ball=vocab['n_xy_ball'],
            n_z_ball=vocab['n_z_ball'],
        )
        model = Baller2Vec(mconfig).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=tconfig.lr)

        start_step = 0
        best_val = float('inf')

    train = {k: v.to(device) for k, v in get_split(df[df.split == 'train'], vocab, mconfig).items()}
    val   = {k: v.to(device) for k, v in get_split(df[df.split == 'val'],   vocab, mconfig).items()}
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters')

    for step in range(start_step, tconfig.max_iters):
        if step % tconfig.eval_interval == 0:
            losses = estimate_loss(model, {'train': train, 'val': val}, mconfig, tconfig)
            print(f"step {step}: train {fmt(losses['train'])} | val {fmt(losses['val'])}")
            if losses['val']['total'] < best_val:
                best_val = losses['val']['total']
                save_checkpoint(best_path, model, optimizer, mconfig, tconfig, step, best_val)
            save_checkpoint(last_path, model, optimizer, mconfig, tconfig, step, best_val)

        batch = get_batch(mconfig, tconfig, train)
        out = model(batch)
        loss = sum(l for _, l in out.values())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
