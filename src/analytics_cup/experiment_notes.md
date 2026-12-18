## Experiment 1

First version: emb_player = 6, T=10, tasks: NFP (player, ball_xy, and ball_z)

Performance:

## Experiment 2

1. emb_player = 32, B = 16, T=20, tasks: NFP + MPP

Performance: for some reason hiding somes player IDs in 2.1 improves loss, suggesting that what the model is learning for the player_vectors isn't generalizing

Theory: Model is memorizing the individual match the player features in, in the player embedding. This doesn't work in val

2. emb_player=16, blanking IDs in 25% of windows to prevent model knowing which match it is

