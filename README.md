# FootyDex Run 7

## Evaluate on another computer

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). Run these commands in a terminal.

```sh
git clone --branch claude/determined-cannon-67ykeg https://github.com/albertezem/analytics-cup.git
cd analytics-cup
uv run --locked --no-dev python -m analytics_cup.run7_losses
```

The first run installs the locked dependencies, downloads about 1.9 GB of public SkillCorner match and tracking files and builds the feature table. Allow extra disk space for PyTorch and preprocessing. A GPU is optional. The downloader needs access to raw.githubusercontent.com and media.githubusercontent.com. The dataset stays in the ignored `data/` directory.

To reuse a cache, set `ANALYTICS_CUP_DATA` to the directory containing `processed/stage.parquet` and `processed/vocab.json`. Both FootyDex commands check that the vocabulary matches the checkpoint's player ordering.

### Compare validation losses

The command above scores the same 640 validation windows for each checkpoint on CPU (seed 1337, 20 batches of 32 sampled with replacement). Next-frame prediction (NFP) sums player XY, ball XY and ball height losses with IDs visible. Masked player prediction (MPP) hides all player IDs. Total loss is NFP plus MPP. Small numerical differences between machines are possible.

| Step | Player XY | Ball XY | Ball Z | NFP | MPP | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42,500 | 0.9059 | 1.9696 | 0.6131 | 3.4886 | 2.2896 | 5.7783 |
| 157,500 | 0.8274 | 1.8549 | 0.5777 | 3.2600 | 2.6747 | 5.9347 |
| 243,750 | 0.8500 | 1.8595 | 0.5766 | 3.2861 | 2.8604 | 6.1465 |

Training sampled fresh windows at each evaluation, so the [resumed training log](logs/run7-resumed.log) reports different totals. The original best checkpoint at 42,500 had a training-time validation loss of 5.705. Step 157,500 had the lowest logged validation loss during the resumed portion (5.839). The last saved state is at step 243,750. The log includes some later unsaved iterations and repeated steps after interruptions.

### Measure movement error and player identification

The default is `checkpoints/run7/best.pt`. The second command shows how to select the later movement model. Use `--checkpoint checkpoints/run7/last.pt` for the last saved state. For a quick smoke test, append `--clips 4 --windows 32`.

```sh
uv run --locked --no-dev python -m analytics_cup.evaluate footydex
uv run --locked --no-dev python -m analytics_cup.evaluate footydex --checkpoint weights/footydex_run7_157500.pt
```

Both evaluation workflows score validation matches only. See the [architecture walkthrough](src/analytics_cup/footydex.md) for the training objectives.

## Optional training continuation

Training was stopped. To resume explicitly from a fresh checkout, run the following command.

```sh
uv run --locked --no-dev python -m analytics_cup.train3 --resume-until 300000
```

The trainer loads the model and AdamW state from step 243,750, reseeds from the step number and continues at the minimum learning rate of 0.00003. It prefers an existing local `checkpoints/run7-resumed/last.pt` if present. It saves there every 250 steps and validates every 2,500 steps and at completion. Keep that directory if moving an ongoing run to another machine. The 157,500 file contains evaluation weights only.
