import torch
from torch.nn import functional as F

from analytics_cup.model import FootyDex, ModelConfig


def test_mpp_roster_columns_and_ignored_slots():
    config = ModelConfig(n_feats=9, n_player=36, n_team=3, n_role=0, K=23,
                         n_xy_player=5, n_xy_ball=5, n_z_ball=3, T=2, n_layer=1)
    model = FootyDex(config).eval()
    batch = {
        'X': torch.zeros(1, 2, 23, 9),
        'player': torch.zeros(1, 2, 23, dtype=torch.long),
        'team': torch.tensor([0] + [1]*11 + [2]*11).expand(1, 2, 23),
        'cands': torch.tensor([[8, 35, 17, 0]]),
    }
    batch['player'][:, :, 0] = 1
    batch['player'][:, :, 1] = 17
    # Only the outgoing player was detected in slot 2. All other slots are unknown.
    batch['player'][0, :, 2] = torch.tensor([35, 8])
    batch['X'][0, 1, 2, 3] = 1
    assert model(batch, hide_frac=0)['mpp'] == (None, None)

    scores, loss = model(batch, hide_frac=1)['mpp']
    assert scores.shape == (1, 22, 4)
    assert scores[:, :, 3].isneginf().all()
    torch.testing.assert_close(loss, -F.log_softmax(scores[0, 0], dim=0)[2])

    # Changing the answer changes the loss, but a hidden ID cannot affect the scores.
    batch['player'][:, :, 1] = 35
    new_scores, new_loss = model(batch, hide_frac=1)['mpp']
    torch.testing.assert_close(new_scores, scores)
    torch.testing.assert_close(new_loss, -F.log_softmax(scores[0, 0], dim=0)[1])

    batch['X'][..., 3] = 1
    assert model(batch, hide_frac=1)['mpp'][1] is None


def test_run7_released_checkpoints():
    from analytics_cup.run7_losses import CHECKPOINTS
    from analytics_cup.sample import load

    for step, path in CHECKPOINTS.items():
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        assert checkpoint["step"] == step
        if path.name == "last.pt":
            assert checkpoint["optimizer"]["state"]
        model = load("footydex", "cpu", path)
        assert not model.training
        assert (model.config.T, model.config.K) == (20, 23)
