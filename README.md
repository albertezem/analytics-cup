# Resume FootyDex Run 7

From a checkout of the `claude/determined-cannon-67ykeg` branch, with [uv](https://docs.astral.sh/uv/) installed, run this from the repository root.

```sh
uv run --locked --no-dev python -m analytics_cup.train3 --resume-until 300000
```

The example targets 300,000 total steps. Replace it with any step above the saved step. The first run uses `checkpoints/run7/last.pt` (155,169 steps, model and AdamW state). It keeps the original 100,000-step cosine schedule, which has already reached its minimum learning rate of 0.00003. The best validation checkpoint is `checkpoints/run7/best.pt` at step 42,500.

The command downloads missing SkillCorner tracking and match files (roughly 1.9 GB) and rebuilds the processed table if necessary. It checks the Run 7 vocabulary before training. No notebook is required. To prepare data separately, run `uv run --locked --no-dev python -m analytics_cup.prepare`. To use an existing local cache, set `ANALYTICS_CUP_DATA` to the directory containing `processed/stage.parquet` and `processed/vocab.json`. Keep competition data out of Git.

Training selects CUDA, MPS or CPU automatically. Watch for `resuming from step 155169` on the first launch. It saves under `checkpoints/run7-resumed/`, leaving the Git checkpoints untouched. Run the same command again after interruption. It prefers the newer local `last.pt`, saved every 250 steps and at completion. Validation runs every 2,500 steps and at completion. The checkpoint does not contain the original random generator state, so the trainer reseeds using the step number.

If using temporary compute, persist `checkpoints/run7-resumed/` before the instance is deleted. To continue from those later steps on another machine, transfer that directory as well.

See [the architecture walkthrough](src/analytics_cup/footydex.md) for details on the model and training objectives.
