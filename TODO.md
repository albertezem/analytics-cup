# TODO

## Preprocessing

- [ ] **Replace SkillCorner's gap fill with a causal forward-fill.** Their imputed positions are anchored to where players reappear (hand-over test, 20 matches: ~0.2 m step at every gap length, vs 60 m for a causal guess on 30 s+ gaps), so as inputs they leak the future.
  - For undetected frames, set x, y to NaN, then `ffill` within `(player_id, segment_id)`. Reset the fill at camera cuts, replay gaps and half-time.
  - Leading gaps with nothing to fill from: 0 + flag (or bfill, and say so in the README).
  - The ball too (~18% of frames imputed).
  - Add `frames_since_detected` (capped or log-scaled) as an input feature, next to `is_detected`.
  - Compute velocities after the fill.
  - README: one sentence plus the hand-over figure.
