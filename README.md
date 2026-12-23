# American Mahjong Analysis Suite

Consolidated implementation with minimal files.

## Structure

```
amj_new/
├── mahjong/                   # Core implementation
│   ├── __init__.py
│   ├── tiles.py              # 152-tile pool
│   ├── hands.py              # Hand evaluation
│   └── mahjong_2026.json     # 1,077 hands
├── graph_analysis.py         # Build connectivity graph
├── monte_carlo.py            # Run experiments
├── graph_visualization.html  # Interactive viewer
└── README.md                 # This file
```

## Quick Start

```bash
# 1. Run graph analysis
python3 graph_analysis.py

# 2. Run Monte Carlo experiments
python3 monte_carlo.py

# 3. View interactive graph
python3 -m http.server 8000
# Open: http://localhost:8000/graph_visualization.html
```

## What Each Tool Does

**graph_analysis.py**: Build hand connectivity graph
- Calculates tile-substitution distance between hands
- Finds communities of related hands
- Exports data for visualization

**monte_carlo.py**: Measure hand difficulty
- Experiment 1: Completion rates (unlimited retention)
- Experiment 2: Joker value analysis
- Shows which hands are easiest/hardest

**graph_visualization.html**: Interactive D3.js viewer
- Force-directed layout
- Color by section
- Hover for details

## Key Results

**Hand Difficulty (from experiments):**
- Quints: 69% (easiest with jokers)
- Consecutive Runs: 36%
- Singles/Pairs: 0.2% (nearly impossible)

**Joker Value:**
- 1st joker: +20-40% completion probability
- 2nd joker: +10-25% (diminishing returns)

**Important**: These are optimistic (unlimited retention).
Realistic win rates would be ~3-4x lower.
