# Notes

1. About 15% of frames have no players in them. Hopefully this is ~random and there aren't systematic gaps. Should look into that though

2. Not all players are being observed even when the camera is on. Unobserved player movement is probably interpolated - has future leakage. Will probably want to replace unobserved agent data my forward filling from last observed location. Will also want to let model know which agents were unobserved + how long its been since they have been observed, so it can properly weigh that info.

- Model should not calculate loss of interpolated players - we want to learn true player movement, not Skillcorner's model. However, info about player's last seen position is still useful: I may not know where exactly a player is, but I have an idea, and that idea helps me predict what happens next. So its just about passing this info as input properly

Questions:

1. Now that we know the camera doesn't catch all players and is not even always on, how much data do we actually even have? How many agent frames

* And even amongst agent frames, loss can only be trained on frames that start and end in observable locations. How many of those do we have

- 60% of rows

* Which positions tend to not be detected? How lacking are these positions? (for GKs, for example, do we even have enough data to include them? probably but)

- GK especially is usually not detected (14% of GK agent frames are detected) Honestly for all the others I think its fine

2. Player coverage: whats the distribution of minutes/gametime per unique player? 

Expected train data per player is like 1.5 games
80% of the 81 players in test also appear in train
Median minutes of minutes per player is 95, a bit over a game

- Also, note a lot of data at all, but we knew this. Player embeddings will have to come mostly from aggregated season stats. mapping stats -> embeddings

- Will still need some 'unknown player' embedding. Probably randomly mask players

3. What do the aggregate stats look like?
- for one, we already know there is leakage if used as is.

## Model Architecture

F = input feature vector
C = embedding size
B = batch size
K = player count
T = timesteps

F_P = player ID, x, y, direction = 4
F_B = x, y

1. MLP

Input: A table of KT x F

Layer 1: F x 128 + ReLU
Layer 2: 128 x 256 + ReLU
Layer 3: 256 x C

Output: KT x C

2. Transformer

We want, say 1-5M parameters



Input to transformer should be B × TK × C

Output: B x T x K x O (121 for players, ~7k for ball)
