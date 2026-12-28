import torch

from analytics_cup.sample import device, load


@torch.inference_mode()
def test_released_footyvec():
    model = load("footyvec", device)
    cfg = model.config
    shape = (1, 2, 23)
    data = {
        "X": torch.zeros(*shape, cfg.n_feats, device=device),
        "team": torch.tensor([0] + [1] * 11 + [2] * 11, device=device).expand(shape),
        "player": torch.arange(23, device=device).expand(shape),
        "role": torch.zeros(shape, dtype=torch.long, device=device),
    }
    outputs = model(data, mask=False)
    for key, size in {
        "player": (1, 2, 22, cfg.n_xy_player),
        "ball_xy": (1, 2, cfg.n_xy_ball),
        "ball_z": (1, 2, cfg.n_z_ball),
    }.items():
        logits, _ = outputs[key]
        assert logits.shape == size
        assert torch.isfinite(logits).all()
