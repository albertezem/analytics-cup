# Training notes: runs 3 to 3d (15 Dec 2026)

This is a log of every pause, the reason for it, and the fix applied. Checkpoints are in `checkpoints/<run>/` and logs in `logs/<run>.log`.

The shared settings for runs 3 to 3d are T=20, B=32, emb_player=16, n_hidden=3, ID blanking 0.25, weight decay 0.1 and grad clip 1.0.

**Val NFP** is the next-frame loss on the validation matches (ball + ball height + players). **Val MPP** is the loss for guessing which hidden player is which. Lower is better for both.

## Run 3 (`checkpoints/run3`, `logs/run3.log`), stopped at about 55k

- **What happened:** around 45k, the train *and* val NFP losses jumped up together (val NFP 9.30 → 11.3). Val MPP kept improving, reaching 0.55.
- **First diagnosis:** training had gone unstable. The learning rate was a constant 3e-4, because the planned warmup + cosine schedule had been left out.
- **Fix:** add warmup (2k steps) + cosine decay from 3e-4 to 3e-5 over 150k steps, plus a log line every 100 steps (loss, grad norm, lr). We restarted from scratch as run 3b.
- The step-55k weights are kept in `checkpoints/run3/step55k_mpp055.pt`.

## Run 3b (`checkpoints/run3b`, `logs/run3b.log`), stopped at about 70k

- **What happened:** the same jump came back at 55k–60k (val NFP 8.86 → 11.0 → 12.8), but the per-step training loss kept *falling* (about 8.3 → 8.0).
- **Diagnosis:** the model only broke with **attention dropout switched off**, which is how every eval runs. On the same batches at 60k, NFP was 8.08 with attention dropout on and 11.07 with it off. At 50k the two were still close (8.39 / 8.26).
  - I checked that PyTorch's attention dropout on MPS is correct (the causal mask is respected, and the average matches no-dropout). So it isn't a library bug.
  - A "peaked attention" explanation was tested and **rejected**: the attention entropy was unchanged. The exact mechanism is unknown.
  - Run 3's jump was probably the same thing.
- **Fix:** a new `attn_dropout` config field (default 0), used only for attention. The other dropout stays at 0.1. We resumed from run 3b's step-50k checkpoint (which still worked without attention dropout) as run 3c.

## Run 3c (`checkpoints/run3c`, `logs/run3c.log`), stopped at 85k

- **What happened:** val NFP fell to 7.93 at 65k, then crept up (8.35, 8.10, 8.33), while the training loss kept falling. The grad norm (before clipping) rose steadily from about 25 to about 95.
- **Diagnosis:** a **mismatch between training and eval**. Training always hides 6 players, but the eval scores next-frame prediction with *nobody* hidden, a situation the model never trained on. Under its training conditions it kept improving:

  | checkpoint | val NFP, nobody hidden (logged) | val NFP, 6 hidden |
  |---|---|---|
  | 3b 50k | 8.79 | 8.84 |
  | 3c 65k | 7.86 | 7.28 |
  | 3c 80k | 8.27 | 6.87 |

  So `best.pt` (chosen by the nobody-hidden number) was stuck at 65k, although 80k was better. The attention-dropout problem had *not* come back: at 80k, dropout on and off gave 6.57 / 6.50.
- **Fix (run 3d):**
  1. In 25% of training steps nobody is hidden (`no_mask_frac = 0.25`). Those steps train next-frame prediction only, with no MPP. The model then learns the "all players known" case we need for rollouts.
  2. A checkpoint is kept at every eval (`step<N>.pt`, about 16 MB each), so a bad `best.pt` choice can't lose a good model.
  3. The loss sum skips heads that return no loss (MPP on no-hide steps).

  We resumed from run 3c's step-85k checkpoint. Everything else is unchanged.
- **Note:** the 85k eval, which came in just before the stop, was run 3c's best on the logged metric as well (val NFP 7.51, player 3.16, MPP 0.41). So the drift wasn't one-way. `checkpoints/run3c/best.pt` = step 85k.

## Run 3d (`checkpoints/run3d`, `logs/run3d.log`), started 18:58 from step 85k

- It runs in tmux session `mpp2` and is scheduled to end at step 150k (around 21:30).
- The grad norm before clipping is about 60–130 at the start. Clipping keeps the updates bounded; I'm watching it.
- **Finished at 150k (21:22) with no further interventions.** No loss spikes, and train and eval stayed in step. Val improved slowly to the end: final val NFP 5.76, player 2.31, MPP 0.42. `checkpoints/run3d/best.pt` = step 150k, and every 5k step is kept as `step<N>.pt`.
- **Step 90k:** the nobody-hidden eval improved sharply right after the fix: val NFP 7.51 → **6.54**, player 3.16 → **2.76**, ball 3.37 → 2.98. Val MPP is 0.43 (it was 0.41). The 25% no-hide steps fixed the mismatch, at no visible cost to MPP.


## Final comparison (val matches, the same 60 batches of 32 windows for each model)

| model | val NFP, nobody hidden | val NFP, 6 hidden | val player, nobody hidden | val MPP | **MPP top-1** |
|---|---|---|---|---|---|
| run 2 `best.pt` (80k) | 5.83 | **5.30** | 2.45 | 0.72 | 72% |
| run 3c `best.pt` (85k) | 7.56 | 6.70 | 3.16 | **0.40** | 83% |
| **run 3d `best.pt` (150k)** | **5.82** | 5.83 | **2.34** | **0.40** | **84%** |

The baselines for MPP top-1 (guessing among 3 hidden teammates) are 33% for chance and **50% for position only** (each player's average training position).

- **Run 3d is the best overall.** Its re-identification is much better than run 2's (84% vs 72%, against the 50% position baseline). Its next-frame loss with nobody hidden matches run 2. It works the same whether players are hidden or not, which run 2 didn't.
- Run 1 (val 4.44) still looks better at next-frame prediction, but it isn't directly comparable: it used T=10, not T=20, and a different eval.

## Run 3e (`checkpoints/run3e`, `logs/run3e.log`), started 15 Dec, continuing from run 3d's step 150k

- **Why continue:** val was still falling at the end of run 3d (6.30 at 140k, 6.25 at 145k, 6.17 at 150k). Run 1 trained for about 1.2M steps; run 3d had 150k in total. Run 3d's *training* player loss (1.99) is still worse than run 1's val (about 1.8), so the model is undertrained rather than overfitting. Next-frame prediction hasn't yet benefited from the longer T=20 context.
- **Change:** a second learning-rate cycle. The LR had already decayed to its 3e-5 floor. `get_lr` now subtracts `start_iter` (150000), so warmup and cosine start again from there.
  - It warms up over 2k steps to a **1.5e-4 peak**. That is half the original peak, because run 3 became unstable at a constant 3e-4.
  - It then follows a cosine down to 1.5e-5 at step **400k**.
  - 250k steps at 7.5 it/s is about 9 hours.
- Weights and optimizer state come from `run3d/last.pt`, copied to `run3e/last.pt`. `run3d/` is untouched. `best.pt` is written only when val total beats 6.173, run 3d's best.
- Expect val to rise a little while the LR is high, then fall as it decays. If it never gets back below 6.17, `run3d/best.pt` is still the model.
- **Step 155k (first eval):** train 5.25 → 6.27 and val 6.17 → 7.20. **This is expected, not a fault:** train and val rose *together*, which is the sign of a higher LR rather than overfitting. Run 3d sat at the same level (train 6.07, val 6.97 at 90k) when its LR was about 1.3e-4. Its low end-of-run loss came from the LR decaying. Grad norms are mostly 90–140 with occasional spikes to 200–330, and clipping caps them. The real test is whether val goes below 6.17 once the LR drops below about 7e-5, around step 300k+.
- **Stopped at about 01:20 (step 226.3k) by an unexplained Ctrl-C in the tmux pane.** It wasn't the user, and there's no traceback. The pane shows `^C` followed by an automatic ` source .venv/bin/activate`, which looks like an editor or terminal integration attaching to the shell. The run was resumed at 01:55 from `last.pt` (step 225k), and the log is appended to. A stall detector now flags it if the log goes quiet for 3 minutes.
- **Up to 225k:** val NFP 5.94 and val player 2.23, both better than run 3d. But val MPP rose from 0.44 to 0.49 between 215k and 225k while train MPP stayed flat at 0.19. That is early MPP overfitting to watch.

## Diagnostic (16 Dec): ball prediction in flight is worse than "keep the same velocity"

Script: `scratchpad/ball_regimes.py`. It uses 100 val batches with nobody hidden and frames t≥2. "Model err" is the distance between the most likely predicted ball step and the true step. "Const-vel err" is the same distance for a guess that the ball repeats its previous step.

| situation (share of frames) | run 2 err | run 3e err | const-vel err |
|---|---|---|---|
| slow / carried, <0.5 m per frame (48%) | 0.081 m | 0.086 m | 0.083 m |
| steady flight, >1 m per frame with no kick in the last 2 frames (17%) | 0.164 m | **0.198 m** | **0.121 m** |
| new kick, step change >1 m per frame (0.1%) | 0.59 m | 0.64 m | 1.10 m |

- In steady flight, the case that should be easiest, the model is worse than copying the last step, and run 3e is worse than run 2. Rollouts will slow the ball down or send it off course.
- Kicks are very rare (0.1% of frames), so the ball loss is driven by flight and carrying, not by unpredictable passes.
- Likely cause: the inputs are positions only (`x_in, y_in, z_in, stale_in, been_seen_this_period`). The model has to work out velocity by attending across frames, and the shared trunk doesn't do this precisely for the ball.

**Follow-up check on training matches.** On train, steady-flight error is 0.125 m for run 2 and 0.155 m for run 3e, against 0.120 m for "repeat last step". So even on matches it has seen, the model never learned to carry the ball's velocity forward. This is under-learning, not memorisation.
- Short context is ruled out: carrying velocity forward needs only 2–3 frames, and run 1 at T=10 is better on the ball.
- A bigger model is not the first thing to try: run 2 has the same size as run 3e, is better on ball flight, and doesn't use dropout.

## Run 3f (`checkpoints/run3f`, `logs/run3f.log`): fine-tune with ball loss weighted 3×, from run 3e's step 330k

- **Why:** the ball xy loss is the biggest component, but much of it is a floor (0.1 m bins and tracking jitter). The ball's gradient is also much noisier than the players': each head's loss is averaged separately, the ball over 20 tokens per window and the players over 440. So the trunk is shaped mostly by players and comps.
- **Change:** training loss is `player + 3·ball_xy + ball_z + mpp` (the new `ball_weight` setting in TrainConfig). Eval totals and `best.pt` selection stay **unweighted**, so they compare directly with earlier runs. The training loss printed every 100 iterations is weighted, so it reads higher.
- **Schedule:** `start_iter = 330000`, then a 500-step warmup to 5e-5 (about run 3e's LR when it stopped), then a cosine down to 1.5e-5 at 380k. That's 50k steps, about 2 hours.
- Dropout stays at 0.1, so only one thing changes at a time. Dropout off is the next lever if the ball doesn't improve.
- Run 3e was stopped at about 333k to start this. Its `step330000.pt` (val total 5.87, its best) was copied to `run3f/last.pt`.
- **Success test:** run `ball_regimes.py` on val. Steady-flight error should fall below 0.12 m (beating "repeat last step"), with val player no worse than about 1.96 and re-ID staying around 82%.
- **Finished at 380k.** `run3f/best.pt` = step 375k (val total 5.79, val NFP 5.33, ball xy 2.60, player 2.01, MPP 0.46). The last eval, at 380k, was noisy (val 6.08).
- **Result on the fixed val batches** (`best.pt`, compared with run 3e at 330k):
  - NFP with nobody hidden: 5.41 (run 3e: 5.52 at 315k);
  - ball loss 2.50 (2.56);
  - steady-flight error 0.185 m (0.197);
  - player loss 1.87 (1.80);
  - re-ID top-1 82.4%.

  So weighting the ball 3× helped the ball a little and cost the players a little. It does not fix flight: copying the last step still gets 0.121 m.
- `ball_weight` is set back to 1.0 in `train2.py` (normal loss) for the next run.

## Diagnostic (16 Dec): models against simple baselines (`scratchpad/baselines.py`, val, nobody hidden)

The baselines are fitted on training matches only. "Const-vel dist" puts the training distribution of step changes around each agent's last step, which turns "copy last step" into a probability distribution comparable with the model's loss.

| | model loss (run 2 / 3e 330k / 3f 375k) | marginal | **const-vel dist** | model error | copy-last error |
|---|---|---|---|---|---|
| ball | 2.49 / 2.56 / 2.50 | 6.08 | 2.78 | 0.115–0.123 m | **0.112 m** |
| player | 2.25 / 1.80 / 1.87 | 5.55 | **1.32** | 0.041–0.044 m | **0.019 m** |

- For players, every model is worse than constant velocity, by a large margin. The model never learned "keep doing what you were doing": the trunk can't precisely compute position(t) − position(t−1) from raw coordinates at a 0.05 m resolution.
- Weighting a head more doesn't fix this (run 3f). The planned fix, within the baller2vec family, is a baller2vec++-style input: an embedding of each agent's previous displacement class `y[t−1]`, zero-initialised so it can be fine-tuned from the current weights.

## Run 3e resumed (16 Dec) from step 330k, normal loss

- At the user's request, run 3e continues from `run3e/last.pt` (step 330k) on its original schedule: LR about 3.8e-5, decaying to 1.5e-5 at step 400k, with `ball_weight = 1.0`. It writes to `checkpoints/run3e`.
- **Note on baller2vec++** (checked against `baller2vecplusplus.py` in airalcorn2's repo): plain baller2vec's tokens are positions only (`pos_mlp([player_emb, x, y, hoop_side])`). ++ adds a trajectory token for each player and frame, `traj_mlp([player_emb, x+dx, y+dy, hoop_side, dx, dy])`, interleaved with the position tokens under a lower-triangular mask. So ++ feeds each player's previous displacement as raw `dx, dy`; there is no embedding table for it.
- **First eval after the resume (335k):** val 5.96 (NFP 5.49, ball 2.75, player 2.03, MPP 0.46).

## Comps check on the player tables (from the parallel session, 16 Dec)

Top-5 nearest neighbours over 140 players, for run3d / 3e best / 3f best / 3e last:
- share a position group: 0.81 / 0.82 / 0.82 / 0.82;
- share a club: 0.06 / 0.05 / 0.05 / 0.05;
- off-ball style correlation: +0.22 / +0.25 / +0.24 / +0.25;
- neighbour overlap: 0.56 between run3d and 3e best, 0.91 between 3e best and 3e last.

So neighbours group by position, not by club; the comps are about style, not team.

## Run 4 (planned by the user, after run 3e finishes)

`train2.py` now defaults to run 4: out_dir `checkpoints/run4`, `init_from = checkpoints/run3e/best.pt`, LR 5e-5 → 1.5e-5, warmup 1000, 30k steps. It uses a separate MPP candidate table (`ModelConfig.cand_table`; `cand_embs` is initialised from `player_embs`). Don't relaunch `train2.py` with its defaults for run 3e or for other tests. Set `out_dir` and `init_from` first.

## Run 3e finished (16 Dec, about 21:30) at step 400k

- The last logged eval: val 6.06 (NFP 5.57, ball 2.78, player 2.08, MPP 0.48). No eval after the resume beat 5.866, so `run3e/best.pt` is still **step 330k**.
- Fixed val batches (`final_eval.py`) for 330k best / 400k last / run3f 375k best:
  - NFP with nobody hidden: 5.41 / 5.65 / 5.41;
  - player: 1.98 / 2.12 / 2.05;
  - MPP: 0.46 / 0.46 / 0.45;
  - re-ID top-1: 82.2% / 82.4% / 82.4%.
- **The last 70k steps at a low LR made next-step prediction worse** (NFP +0.24, steady-flight ball error 0.214 m against 0.197). On the baseline table, `last.pt` has player loss 1.95 (const-vel 1.32) and ball 2.68 (const-vel 2.78). Comps didn't change. So 330k is the right starting point for run 4 (`init_from = run3e/best.pt`), and `run3e/last.pt` shouldn't be used.

## Run 4 (`checkpoints/run4`, `logs/run4.log`), launched 16 Dec around 21:45 for an overnight run

- This is the plan from the parallel session: warm start from `run3e/best.pt` (step 330k), with a separate MPP candidate table (`cand_table=True`, `cand_embs` copied from `player_embs`) and a fresh optimizer. LR warms up over 1000 steps to 5e-5, then follows a cosine down to 1.5e-5.
- **The one change, at the user's request:** `max_iters` went from 30k to **300k** (about 11 hours at 7.4 it/s), so the cosine runs over 300k steps. Every 5k step is kept as `step<N>.pt`.
- **Startup checks:** 1,304,899 parameters (+4,080 for the 255×16 candidate table). The step-0 val is 5.864, matching run 3e's 330k (5.866), so the warm start is exact. Grad norms over the first 500 iterations are 100–190, the same as before.
- **Reminder from run 3e:** a long tail at low LR made next-step prediction worse after about 330k. Pick the checkpoint from the 5k snapshots on the fixed val batches; don't take `last.pt` by default.
- **Step 65k: player loss jumped** (train eval 1.74 → 2.11, val 2.10 → 2.53). Ball and MPP didn't change. Since about 60k, grad norms before clipping often spike to 400–830, against 100–250 earlier in run 4. A check of eval mode against train mode on 40 fixed val batches (`scratchpad/modecheck4.py`) gives player loss eval/train of 2.06/1.96 at 55k, 2.10/1.99 at 60k and **2.52/2.25 at 65k**. Both modes got worse, so this is a real setback in the player head, not only the dropout eval/train mismatch, though the gap between the modes also widened. LR is 4.6e-5. Not intervening yet: I'm watching whether it recovers by 70–75k. `step60000.pt` is the last good snapshot.
- **Step 70k: recovered.** Train player is back to 1.73 and val player to 2.11, the same as 60k. The 65k eval was a transient bump; no intervention was needed.
- **Halfway check (100k):** val total has stayed between 5.95 and 6.27 since 5k and never beat step 0 (5.864). Val MPP is flat at 0.44–0.51 with no trend, so the separate candidate table hasn't moved MPP so far. The LR is still about 4e-5 here and only drops below 3e-5 after about 180k; if gains come, they should come late (as in run 3e). `best.pt` is still step 0, identical to run3e 330k.
- **Step 140k: a second player bump** (train player 1.63 → 1.90, val 1.99 → 2.29), one eval after run 4's best player value (val 1.99 at 135k). Grad norms before clipping have **crept up steadily** over the run, in medians / 90th percentiles / maxima:
  - 0–20k: 203 / 295 / 744;
  - 55–65k: 247 / 403 / 827;
  - 120–135k: 291 / 371 / 779;
  - 135–140k: 322 / 499 / 1055.

  The player head keeps bumping while the LR is still about 3.7e-5. That looks like slow-building instability, not a collapse. Not intervening (no standing authorization); the LR keeps decaying. Candidate checkpoints for the morning: `step0` (= run3e 330k), `step80000`, `step135000`. Compare them on the fixed batches (NFP, player, MPP/re-ID, comps metrics).

## Run 4 finished (17 Dec) at step 300k

- The last logged eval was val 6.14. `run4/best.pt` = step 205k (logged val 5.83, the only eval below step 0's 5.864).
- **Fixed val batches** (`final_eval.py`, 60 batches of 32):

| run 4 snapshot | NFP, nobody hidden | player | MPP | re-ID top-1 |
|---|---|---|---|---|
| step 0 (= run3e 330k) | **5.41** | **1.98** | **0.459** | **82.2%** |
| 80k | 5.55 | 2.07 | 0.466 | 81.8% |
| 135k | 5.52 | 2.03 | 0.501 | 81.4% |
| 205k (`best.pt`) | 5.46 | 2.07 | 0.485 | 81.8% |
| 255k | 5.50 | 2.10 | 0.489 | 81.6% |
| 285k | 5.53 | 2.06 | 0.502 | 81.3% |
| 300k (`last.pt`) | 5.62 | 2.16 | 0.492 | 81.5% |

- **Run 4 didn't improve on its starting point on any metric.** Step 0, which is run 3e's 330k checkpoint, is best on NFP, player, MPP and re-ID. The logged 205k "best" was eval noise: on fixed batches it's 5.46 against 5.41. The separate candidate table didn't help comps: val MPP drifted from 0.46 to about 0.49–0.50, and re-ID fell from 82.2% to about 81.5%.
- During the run, the player head bumped twice (65k, 140k) and recovered both times. Grad norms crept up from a median of about 200 to about 320.
- **Best model overall is still `run3e/best.pt` (330k)**, identical to `run4/step0.pt`. `run3d/best.pt` is still slightly better for re-ID alone (83.7%).

## Checkpoint leaderboard (17 Dec)

Same 60 fixed val batches (seed 0, B=32). Overall = NFP with 6 players hidden + MPP, the same quantity `best.pt` is chosen by.

| checkpoint | step | player | ball xy | ball z | MPP | re-ID top-1 | overall |
|---|---|---|---|---|---|---|---|
| run2/best | 80k | 2.449 | 2.678 | 0.705 | 0.718 | 71.7% | 6.021 |
| run3c/best | 85k | 3.155 | 3.407 | 0.997 | **0.398** | 83.5% | 7.102 |
| run3d/best | 150k | 2.336 | 2.735 | 0.746 | 0.399 | **83.7%** | 6.229 |
| run3e/best | 330k | **1.975** | 2.712 | 0.724 | 0.459 | 82.2% | 5.889 |
| run3e/last | 400k | 2.122 | 2.826 | 0.706 | 0.460 | 82.4% | 6.080 |
| run3f/best | 375k | 2.045 | **2.642** | 0.722 | 0.447 | 82.4% | **5.840** |
| run4/best | 205k | 2.066 | 2.687 | 0.707 | 0.485 | 81.8% | 5.912 |
| run4/last | 300k | 2.158 | 2.761 | **0.703** | 0.492 | 81.5% | 6.074 |

## Player-ID ablation (17 Dec)

Same 60 fixed batches, nobody hidden. Player IDs in slots 1–22 set to 0, the "unknown" ID the model saw on 25% of training windows (`blank_ids`). Every val player also appears in train (61/61).

| checkpoint | split | player loss, real IDs | player loss, IDs blanked | change |
|---|---|---|---|---|
| run3d/best | train | 1.960 | 2.039 | +0.079 |
| run3d/best | val | 2.336 | 2.257 | **−0.079** |
| run3e/best | train | 1.625 | 1.709 | +0.084 |
| run3e/best | val | 1.975 | 1.858 | **−0.117** |
| run3f/best | val | 2.045 | 1.896 | **−0.149** |

Ball heads unchanged (±0.01). On train, IDs help; on val, blanking them helps, and more so the longer the model trained. So the next-frame head uses identity to memorise the training matches rather than as transferable style. Blanking IDs and roles together sends val loss to 6.7–16.5, but all-zero roles never appeared in training, so that number isn't a fair ablation.

Re-ID with the visible players' IDs blanked too (hidden players' true IDs still used as candidates):

| checkpoint | MPP, real IDs | MPP, IDs blanked | top-1, real IDs | top-1, IDs blanked |
|---|---|---|---|---|
| run3d/best | 0.399 | 0.400 | 83.7% | 83.5% |
| run3e/best | 0.459 | 0.461 | 82.2% | 82.0% |
| run3f/best | 0.447 | 0.452 | 82.4% | 82.5% |

No change: re-ID works from movement and roles alone and doesn't lean on teammates' or opponents' IDs.

## Re-ID ladder, run3d/best (17 Dec)

Same 60 fixed val batches, 11,520 hidden-player queries. The MPP query is scored against every row of `player_embs` and the true player's rank is read off within each candidate set. "All known players" = the 254 IDs seen in training (every val player is among them).

| candidates | top-1 | top-5 | median rank | chance top-1 / median |
|---|---|---|---|---|
| 3 hidden teammates (training task) | 83.7% | 100% | 1 | 33% / 2 |
| 22 on the pitch | 27.2% | 72.2% | 3 | 4.5% / 11.5 |
| all 254 known players | 4.0% | 17.7% | 25 | 0.4% / 127.5 |

When the top pick among all players is wrong, 33.5% of the time it shares the true player's most common role, against 8.7% for a random pair.

## Re-ID with queries averaged over time, run3d/best (17 Dec)

Val, non-overlapping 2 s windows (3,532). Each player in each window was hidden once (4 passes hiding 3 per team), giving one MPP query per player per window. Consecutive queries for the same player in the same match were averaged in blocks of N, then ranked against all 254 known players.

| play per player | blocks | top-1 | top-5 | top-20 | median rank |
|---|---|---|---|---|---|
| 2 s (1 window) | 75,685 | 3.3% | 16.9% | 42.7% | 28 |
| 10 s (5) | 15,120 | 3.6% | 18.9% | 45.7% | 24 |
| 30 s (15) | 5,024 | 3.8% | 21.0% | 49.5% | 21 |
| 1 min (30) | 2,501 | 3.7% | 22.8% | 51.5% | 19 |
| 3 min (90) | 808 | 5.2% | 24.4% | 53.0% | 18 |
| 10 min (300) | 226 | 7.1% | 26.1% | 56.2% | 17 |

Chance: top-1 0.4%, top-5 2%, median 127.5. Averaging helps only a little: median rank 28 → 17 over 300× more play. The 2 s query is a fairly stable signal that is mostly role/position, not individual style. Averaging independent 2 s views isn't the same as one model that sees 30 s at once, so this doesn't rule out a longer training window helping.
