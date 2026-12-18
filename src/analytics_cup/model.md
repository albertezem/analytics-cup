### Data Processing

1. Get player data: x,y, is_detected, frames_since_detected, id 
+ team 
+ position 
+ team_side, player in possession indicator*, team in possession indicator*, targets (relative displacement from current location)

2. Get ball data: x,y,z,is_detected, target 

3.

4. Ensure sequential structure is preserved: model can only train on uninterrupted sequences where at least 1+ player is being detected
- Identify breaks (frames where no one is detected)
- Ensure model can only start at frames where at least current & next frame had 1+ agent detected
- Filter out breaks

5. Build model

Model:

input features processed by 2 MLPs before going into transformer (one for players, one for ball) 

Shape for 1 player, 1 timestep = 1, 1, F
Shape for K players, 1 timestep = 1, K, F
Shape for K players, T timesteps = T, K, F

F: Player embedding vector + timestamp + period

Layer 1: F x 128 + ReLU
Layer 2: 128 x 256 + ReLU
Layer 3: 256 x 512 (C is 512, the transformer embedding size)

so a 512-dim vector was fed into the transformer (the embedding for this agent at this point in time)

Output of MLP for 1 agent, 1 timestep = 1, 1, C (512) 
Output of MLP for K agents, 1 timestep = 1, K, C
K agents, T timesteps = T, K, C
Output for B batches = B, T, K, C

Transformer input = A sequence of these MLP outputs
Input for 1 agent across T timesteps = 1 x T x C
Input for K agents across T timesteps = K x T x C
Input for B batches across T timesteps = B x K x T x C

- But transformers expect form B x T x C, so we reshape to B x KT x C (they actually shaped it as B x TK x C)

8 attention heads
6 layers
d_ff = 512 x 4 = 2048

Output: for players, 31x31 grid of 0.05x0.05m relative displacements = 961 potential outputs
for ball, 51x51 grid of 0.1x0.1m relative displacements on x,y = 2601 outputs + 41 bins for 0.05m relative displacements on z

### Goal

Next frame prediction

Data Processing

1. Get player data: x,y, id, team, position, team_side,player in possession indicator*, team in possession indicator*, is_detected, frames_since_detected, targets 
2. Get ball data: x,y,z,is_detected, target 

3. Ensure sequential structure is preserved: model can only train on uninterrupted sequences where at least 1+ player is being detected
- Identify breaks (frames where no one is detected)
- Ensure model can only start at frames where at least current & next frame had 1+ agent detected
- Filter out breaks

4. Build model

### MODEL BUILDING

1. Start with a KT x F' table, load into memory, split into train and val, etc.
2. Part 1: 2 MLP's - 1 for players, 1 for ball
    Output should still be KT x F

3. Reshape to 