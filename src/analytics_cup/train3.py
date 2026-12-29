"""Train FootyDex or continue Run 7 from its saved optimizer state.

    uv run python -m analytics_cup.train3 --resume-until 300000

The stop step is independent of the original 100k learning-rate schedule.
"""

import argparse
import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from analytics_cup.data import (
    PROCESSED_DIR,
    get_batch,
    get_split,
    load_stage,
    load_vocab,
    swap_sides,
)
from analytics_cup.model import FootyDex, ModelConfig
from analytics_cup.train2 import fmt, get_lr, make_optimizer, save_checkpoint


#-----------
def run7_vocab():
    """Prepare missing data and check player ordering against the released weights."""
    if not all((PROCESSED_DIR / name).exists() for name in ('stage.parquet', 'vocab.json')):
        from analytics_cup.prepare import prepare
        prepare()
    vocab = load_vocab()
    # A different player ordering would silently associate IDs with the wrong embeddings.
    fingerprint = hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest()
    if fingerprint != 'e37a2b01d20288ef7f37bfafe8131a9ec458bafdba757bd966c651f1e8e4c4df':
        raise ValueError('Run 7 vocabulary mismatch. Rebuild with uv run python -m analytics_cup.prepare.')
    return vocab


def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'

@dataclass
class TrainConfig:
    B: int = 32
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 500
    start_iter: int = 0
    max_iters: int = 100000
    eval_interval: int = 2500     # also how often step<N>.pt is kept
    eval_iters: int = 20
    save_interval: int = 250      # how often last.pt is written
    log_interval: int = 100
    device: str = pick_device()
    seed: int = 1337
    out_dir: str = 'checkpoints/run7'
    resume: bool = True
    hide_frac: float = 0.5        # share of windows with all 22 player IDs hidden
    swap_frac: float = 0.5        # share of training windows with home and away swapped
    weight_decay: float = 0.1
    grad_clip: float = 1.0
#-----------

@torch.no_grad()
def estimate_loss(model, splits, mconfig, tconfig):
    """Movement losses with nobody hidden, player guessing (mpp) with everybody hidden."""
    model.eval()
    out = {}
    for name, data in splits.items():
        totals = {'player': 0.0, 'ball_xy': 0.0, 'ball_z': 0.0, 'mpp': 0.0}
        for _ in range(tconfig.eval_iters):
            batch = get_batch(mconfig, tconfig, data)

            nfp = model(batch, hide_frac=0.0)
            for head in ('player', 'ball_xy', 'ball_z'):
                totals[head] += nfp[head][1].item()

            totals['mpp'] += model(batch, hide_frac=1.0)['mpp'][1].item()

        out[name] = {head: s / tconfig.eval_iters for head, s in totals.items()}
        out[name]['nfp'] = out[name]['player'] + out[name]['ball_xy'] + out[name]['ball_z']
        out[name]['total'] = out[name]['nfp'] + out[name]['mpp']
    model.train()
    return out

def new_config(vocab):
    return ModelConfig(
        n_feats=len(vocab['feats']) + 4,      # + last step: dx, dy, dz, is_real
        n_player=max(vocab['pid2idx'].values()) + 1,
        n_team=max(vocab['team2idx'].values()) + 1,
        n_role=max(vocab['role2idx'].values()) + 1,   # not used by FootyDex
        T=20,
        K=vocab['K'],
        n_xy_player=vocab['n_xy_player'],
        n_xy_ball=vocab['n_xy_ball'],
        n_z_ball=vocab['n_z_ball'],
        emb_player=16,
        dropout=0.1,
        last_step=True,
    )

def train_step(model, optimizer, batch, tconfig):
    out = model(batch, hide_frac=tconfig.hide_frac)
    loss = sum(l for _, l in out.values() if l is not None)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tconfig.grad_clip)
    optimizer.step()
    return loss.item(), grad_norm.item()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-until', type=int, metavar='STEP',
                        help='Continue Run 7 to this absolute step in checkpoints/run7-resumed')
    args = parser.parse_args()
    tconfig = TrainConfig()
    device = tconfig.device
    stop_step = tconfig.max_iters
    if args.resume_until is not None:
        stop_step = args.resume_until
        tconfig.out_dir = 'checkpoints/run7-resumed'

    last_path = Path(tconfig.out_dir) / 'last.pt'
    best_path = Path(tconfig.out_dir) / 'best.pt'

    source = last_path
    if args.resume_until is not None and not source.exists():
        source = Path('checkpoints/run7/last.pt')
        if not source.exists():
            parser.error(f'Missing {source}. Check out the Run 7 branch before resuming.')
    ckpt = torch.load(source, map_location='cpu', weights_only=True) if tconfig.resume and source.exists() else None
    if ckpt and ckpt['step'] >= stop_step:
        parser.error(f"Checkpoint at step {ckpt['step']}. Use --resume-until with a higher step.")

    if args.resume_until is not None:
        vocab = run7_vocab()
        if source != last_path:
            last_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.with_name('best.pt'), best_path)
            shutil.copyfile(source, last_path)
    else:
        vocab = load_vocab()
    mconfig = ModelConfig(**ckpt['model_config']) if ckpt else new_config(vocab)

    torch.manual_seed(tconfig.seed)
    model = FootyDex(mconfig).to(device)
    optimizer = make_optimizer(model, tconfig)
    start_step, best_val = 0, float('inf')

    if ckpt:
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_step, best_val = ckpt['step'], ckpt['val_loss']
        torch.manual_seed(tconfig.seed + start_step)    # don't replay the batches from the start of the run
        print(f'resuming from step {start_step}, best val {best_val:.3f}', flush=True)

    df = load_stage(['train', 'val'])
    splits = {}
    for name in ('train', 'val'):
        data = get_split(df[df['split'] == name], vocab, mconfig)
        splits[name] = {k: v.to(device) for k, v in data.items()}
    del df
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters on {device}', flush=True)

    t0 = time.time()
    for step in range(start_step, stop_step + 1):       # the extra step is only the final eval
        if step % tconfig.eval_interval == 0 or step == stop_step:
            losses = estimate_loss(model, splits, mconfig, tconfig)
            minutes = (time.time() - t0) / 60
            print(f"step {step} ({minutes:.1f} min): train {fmt(losses['train'])} | val {fmt(losses['val'])}", flush=True)
            if losses['val']['total'] < best_val:
                best_val = losses['val']['total']
                save_checkpoint(best_path, model, optimizer, mconfig, tconfig, step, best_val)
            save_checkpoint(Path(tconfig.out_dir) / f'step{step}.pt', model, optimizer, mconfig, tconfig, step, best_val)

        if step % tconfig.save_interval == 0 or step == stop_step:
            save_checkpoint(last_path, model, optimizer, mconfig, tconfig, step, best_val)

        if step == stop_step:
            break

        lr = get_lr(step, tconfig)
        for group in optimizer.param_groups:
            group['lr'] = lr

        batch = swap_sides(get_batch(mconfig, tconfig, splits['train']), mconfig, tconfig.swap_frac)
        loss, grad_norm = train_step(model, optimizer, batch, tconfig)

        if not math.isfinite(loss):
            raise SystemExit(f'loss is {loss} at step {step}: stopping. last.pt is from before this.')
        if step % tconfig.log_interval == 0:
            print(f"  iter {step}: loss {loss:.3f}, grad_norm {grad_norm:.2f}, lr {lr:.2e}", flush=True)
