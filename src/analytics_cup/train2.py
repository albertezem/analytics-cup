import math
import time
import torch
from dataclasses import dataclass, asdict
from pathlib import Path
from analytics_cup.model import FootyVec, ModelConfig
from analytics_cup.data import get_batch, get_split, load_stage, load_vocab

#-----------
@dataclass
class TrainConfig:
    B: int = 32
    lr: float = 5e-5
    min_lr: float = 1.5e-5
    warmup_iters: int = 1000
    start_iter: int = 0
    max_iters: int = 300000
    eval_interval: int = 5000  # steps between estimate_loss calls
    eval_iters: int = 100 # *10
    log_interval: int = 100
    device: str = 'mps'
    seed: int = 1337
    out_dir: str = 'checkpoints/run4'
    resume: bool = True
    init_from: str = 'weights/footyvec_run3e.pt'
    no_mask_frac: float = 0.25
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    ball_weight: float = 1.0
#-----------
def get_lr(step, tconfig):
    step = step - tconfig.start_iter
    if step < tconfig.warmup_iters:
        return tconfig.lr * (step + 1) / tconfig.warmup_iters
    progress = (step - tconfig.warmup_iters) / (tconfig.max_iters - tconfig.start_iter - tconfig.warmup_iters)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return tconfig.min_lr + cosine * (tconfig.lr - tconfig.min_lr)

def make_optimizer(model, tconfig):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{'params': decay, 'weight_decay': tconfig.weight_decay},
         {'params': no_decay, 'weight_decay': 0.0}],
        lr=tconfig.lr,
    )

def fmt(l):
    return f"{l['total']:.3f} (nfp {l['nfp']:.2f}: ball {l['ball_xy']:.2f}, z {l['ball_z']:.2f}, player {l['player']:.2f} | mpp {l['mpp']:.2f})"

@torch.no_grad()
def estimate_loss(model, splits, mconfig, tconfig):
    model.eval()
    out = {}
    for name, data in splits.items():
        totals = {}
        for _ in range(tconfig.eval_iters):
            batch = get_batch(mconfig, tconfig, data)

            nfp = model(batch, mask=False)
            for head in ('player', 'ball_xy', 'ball_z'):
                totals[head] = totals.get(head, 0.0) + nfp[head][1].item()

            mpp = model(batch, mask=True)
            totals['mpp'] = totals.get('mpp', 0.0) + mpp['mpp'][1].item()

        out[name] = {head: s / tconfig.eval_iters for head, s in totals.items()}
        out[name]['nfp'] = out[name]['player'] + out[name]['ball_xy'] + out[name]['ball_z']
        out[name]['total'] = out[name]['nfp'] + out[name]['mpp']
    model.train()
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
    model = FootyVec(config).to(device)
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

        optimizer = make_optimizer(model, tconfig)
        optimizer.load_state_dict(ckpt['optimizer'])

        start_step = ckpt['step'] + 1
        best_val = ckpt['val_loss']
        print(f'resuming from step {start_step}, best val {best_val:.3f}')
    elif tconfig.init_from:
        ckpt = torch.load(tconfig.init_from, map_location=device)
        mconfig = ModelConfig(**{**ckpt['model_config'], 'cand_table': True})
        model = FootyVec(mconfig).to(device)
        result = model.load_state_dict(ckpt['model'], strict=False)
        assert result.missing_keys == ['cand_embs.weight'] and not result.unexpected_keys, result
        with torch.no_grad():
            model.cand_embs.weight.copy_(model.tokenizer.player_embs.weight)
        model.train()

        optimizer = make_optimizer(model, tconfig)

        start_step = 0
        best_val = float('inf')
        print(f"warm start from {tconfig.init_from} (step {ckpt['step']}), candidate table copied from player_embs")
    else:
        mconfig = ModelConfig(
            n_feats=len(vocab['feats']),
            n_player=max(vocab['pid2idx'].values()) + 1,
            n_team=max(vocab['team2idx'].values()) + 1,
            n_role=max(vocab['role2idx'].values()) + 1,
            T=20,
            K=vocab['K'],
            n_xy_player=vocab['n_xy_player'],
            n_xy_ball=vocab['n_xy_ball'],
            n_z_ball=vocab['n_z_ball'],
            emb_player=16,
            dropout=0.1,
            blank_ids=0.25,
        )
        model = FootyVec(mconfig).to(device)

        optimizer = make_optimizer(model, tconfig)

        start_step = 0
        best_val = float('inf')

    train = {k: v.to(device) for k, v in get_split(df[df.split == 'train'], vocab, mconfig).items()}
    val   = {k: v.to(device) for k, v in get_split(df[df.split == 'val'],   vocab, mconfig).items()}
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters')

    t0 = time.time()
    for step in range(start_step, tconfig.max_iters):
        if step % tconfig.eval_interval == 0:
            losses = estimate_loss(model, {'train': train, 'val': val}, mconfig, tconfig)
            elapsed = time.time() - t0
            rate = (step - start_step) / max(elapsed, 1)
            print(f"step {step} ({rate:.1f} it/s, {elapsed / 60:.1f} min): train {fmt(losses['train'])} | val {fmt(losses['val'])}", flush=True)
            if losses['val']['total'] < best_val:
                best_val = losses['val']['total']
                save_checkpoint(best_path, model, optimizer, mconfig, tconfig, step, best_val)
            save_checkpoint(last_path, model, optimizer, mconfig, tconfig, step, best_val)
            save_checkpoint(Path(tconfig.out_dir) / f'step{step}.pt', model, optimizer, mconfig, tconfig, step, best_val)

        lr = get_lr(step, tconfig)
        for group in optimizer.param_groups:
            group['lr'] = lr

        batch = get_batch(mconfig, tconfig, train)
        hide = torch.rand(1).item() >= tconfig.no_mask_frac
        out = model(batch, mask=hide)
        weights = {'ball_xy': tconfig.ball_weight}
        loss = sum(weights.get(head, 1.0) * l for head, (_, l) in out.items() if l is not None)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tconfig.grad_clip)
        optimizer.step()

        if step % tconfig.log_interval == 0:
            print(f"  iter {step}: loss {loss.item():.3f}, grad_norm {grad_norm.item():.2f}, lr {lr:.2e}", flush=True)

    losses = estimate_loss(model, {'train': train, 'val': val}, mconfig, tconfig)
    print(f"final step {tconfig.max_iters}: train {fmt(losses['train'])} | val {fmt(losses['val'])}", flush=True)
    if losses['val']['total'] < best_val:
        best_val = losses['val']['total']
        save_checkpoint(best_path, model, optimizer, mconfig, tconfig, tconfig.max_iters, best_val)
    save_checkpoint(last_path, model, optimizer, mconfig, tconfig, tconfig.max_iters, best_val)
