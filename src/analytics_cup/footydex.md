# Reading FootyDex from input to loss

Follow [FootyDex.forward](model.py#L371) with one Run 7 window. The code keeps a batch dimension B in front of these shapes.

```mermaid
flowchart TD
    D["20 frames × 23 agents<br/>Ball first, then 11 home and 11 away"]
    D --> F["9 motion features<br/>x, y, z, staleness, seen flag<br/>dx, dy, dz, valid step flag"]
    D --> S["Team side<br/>ball, home or away → 8 values"]
    D --> I["Input IDs<br/>50% chance of hiding all 22 players<br/>over all 20 frames"]
    I --> E["Shared player embedding table<br/>255 rows × 16 values"]
    E -->|"Input lookup, row 0 if hidden"| T
    F --> T["Concatenate 33 values per token<br/>MLP 33 → 128 → 128 → 128"]
    S --> T
    T --> H["4 transformer blocks and final LayerNorm<br/>20 × 23 × 128"]
    H --> P["All frames, player slots<br/>128 → 961 XY bins"]
    H --> A["All frames, ball slot<br/>128 → 2601 XY bins<br/>128 → 41 Z bins"]
    P --> N["NFP · three cross-entropies<br/>over valid next steps"]
    A --> N
    H --> Q["Last frame, 22 player slots<br/>mpp_head gives 22 × 16 queries"]
    R["Known match roster including substitutes"] --> E
    E -->|"Roster lookup with real IDs"| C["C × 16 candidates"]
    Q --> M["Normalize both sets of vectors<br/>10 × queries @ candidates.T<br/>22 × C logits"]
    C --> M
    D --> G["Unmasked final IDs → target columns<br/>Only hidden, known, observed players count"]
    G --> L["MPP · mean cross-entropy"]
    M --> L
    L --> J["Sum available losses in train_step"]
    N --> J
```

The two lookups share weights. The tokenizer sees the unknown embedding when IDs are hidden. The roster lookup supplies all possible answers without revealing which slot belongs to which candidate. The team embedding encodes side, and there is no role input.

Each block uses four attention heads of width 32. An agent attends to everyone in its frame and earlier frames. The block adds the attention output back to its input, then does the same with a 128 → 512 → 128 feed-forward layer. Each sublayer receives a layer-normalized input. This makes all 20 frames available to the last frame while keeping earlier movement predictions causal.

## Trace one MPP answer

Run 7 best checkpoint, validation match 2010085, start frame 50009, all IDs hidden, evaluation mode.

1. **Slot 16** holds Lucas Mauragis in the final frame. Removing ball slot 0 puts him in **row 15**. His hidden state has 128 values. The linear MPP head turns these into a 16-value query.
2. The true **model ID 114** indexes the player embedding table. In this match, ID 114 is at **column 12** of 30 roster entries. Every query competes against all 30 entries, including opponents.
3. The normalized dot product for row 15 and column 12 is 0.68435. Scaling by 10 gives 6.8435. Softmax across that row gives column 12 a probability of 0.71277.
4. The row contributes −ln(0.71277) ≈ 0.3386. PyTorch cross-entropy takes logits directly and performs the log-softmax internally. The 21 eligible rows average to 1.6427. Slot 22 has no detection for its final occupant, so its target is −100 and it contributes nothing.

A padded candidate column gets a logit of negative infinity. An ignored player row gets target −100. These masks operate on different axes. Two rows can choose the same player because each row is classified independently.

## How this differs from FootyVec

[FootyVec.forward](model.py#L265) gathers the hidden slots per team and uses those same slots, in order, to construct the candidates. Each player competes with two other hidden teammates under the default configuration. The correct column follows directly from that ordering.

FootyDex uses the whole match roster. Its order is independent of the 22 slots, so the target comes from finding each true ID in the roster. The data loader includes every known match player in that list. The [training loop](train3.py#L83) adds MPP to the three movement losses when eligible rows exist. Gradients from MPP update the query head, the backbone and the shared player table.

For the earlier duplicate experiment, we froze the backbone and query head, saved the queries, and optimized just one candidate embedding at a time. That isolates the roster side of this diagram. Full training also changes the machinery producing the queries.
