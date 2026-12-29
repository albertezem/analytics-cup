"""Compare released FootyDex checkpoints on the same 640 validation windows."""

import torch

from analytics_cup.data import get_split, load_stage
from analytics_cup.sample import ROOT, load
from analytics_cup.train3 import TrainConfig, estimate_loss, run7_vocab

CHECKPOINTS = {
    42500: ROOT / "checkpoints/run7/best.pt",
    157500: ROOT / "weights/footydex_run7_157500.pt",
    243750: ROOT / "checkpoints/run7/last.pt",
}


def main():
    # Use CPU for identical sampling across machines with different accelerators.
    config = TrainConfig(device="cpu", B=32, eval_iters=20, seed=1337)
    vocab = run7_vocab()
    val = None
    metrics = ("player", "ball_xy", "ball_z", "nfp", "mpp", "total")
    print("   step", *(f"{key:>8}" for key in metrics))
    for step, path in CHECKPOINTS.items():
        model = load("footydex", config.device, path)
        if val is None:
            val = get_split(load_stage(["val"]), vocab, model.config)
        # Reset after model initialization, which consumes random numbers.
        torch.manual_seed(config.seed)
        losses = estimate_loss(model, {"val": val}, model.config, config)["val"]
        print(f"{step:7d}", *(f"{losses[key]:8.4f}" for key in metrics), flush=True)


if __name__ == "__main__":
    main()
