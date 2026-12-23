# American Mahjong experiments
Python 3.10+, NumPy. Run from repository root with scripts copied there or invoke their paths. Default input mahjong/mahjong_2026.json; override --hands.

python intrinsic_difficulty.py --hands mahjong_2026.json
python probability_graph.py --hands mahjong_2026.json --trials 100000 --draws 25
python aggression_simulation.py --hands mahjong_2026.json --trials 1000

Exact difficulty: uniform 13+draws physical tiles, unlimited retention, legal joker allocation, no calls or Charleston. CSV probabilities are fractions. Symmetric patterns share exact results.
Graph: shared samples, all pairwise matrices in NPZ, offline interactive HTML neighborhood. Rescue is undefined if primary always completes. Structural distance ignores joker substitution. Unconditional option value is not a pivot policy; rare edges require more samples. HTML embeds matrices and may be large.
Aggression: default target Consecutive Run/4/001 in supplied JSON (3,3,4,4); override --target. Distance includes jokers, not minimum over all card hands. Starting racks sampled uniformly conditional on target distance and joker count. Two paired policies: pass all nonwinning offers, or call a group whenever it reduces deficiency. Both accept winning natural discards. Fixed target, surplus-first discard, no Charleston, no opponent wins, no redemption. Random external offers are wall samples, not actual opponent discards; external jokers unavailable. Fixed 3 external offers then 1 personal draw, no turn jumps. 99 events max. Exposures lock natural tiles and jokers. Censored games are included in completion rate and restricted mean; conditional means among wins alone can be misleading. This measures readiness and exposure benefit under a simplified model, not optimal aggression. Full 1000 trials per cell may take several minutes. 
