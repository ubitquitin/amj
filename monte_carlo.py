"""Monte Carlo experiments for hand difficulty analysis."""

import json
import random
import numpy as np
from collections import Counter, defaultdict
from mahjong import parse_tile, Tile, TileType

# Tile encoding
TILE_MAP = {}
idx = 0
for suit in ['B', 'C', 'D']:
    for val in range(1, 10):
        TILE_MAP[f"{val}{suit}"] = idx
        idx += 1
for wind in ['N', 'E', 'W', 'S']:
    TILE_MAP[wind] = idx
    idx += 1
for dragon in ['R', 'G', '0']:
    TILE_MAP[dragon] = idx
    idx += 1
TILE_MAP['F'] = idx
JOKER = -1

def build_pool():
    pool = []
    for tile_str, idx in TILE_MAP.items():
        count = 8 if tile_str == 'F' else 4
        pool.extend([idx] * count)
    pool.extend([JOKER] * 8)
    return pool

def can_complete(rack, n_jokers, req, joker_ok):
    needed_jokers = 0
    for tile_idx, need in req.items():
        have = rack[tile_idx]
        shortage = need - have
        if shortage > 0:
            if tile_idx in joker_ok:
                needed_jokers += shortage
            else:
                return False
    return needed_jokers <= n_jokers

def run_experiment(hands_data, num_trials=100, max_draws=20):
    """Measure hand difficulty with unlimited retention."""
    print(f"\nRunning {num_trials} trials, max {max_draws} draws")
    print("Method: Unlimited retention (accumulate tiles)")
    
    pool = build_pool()
    
    # Encode hands
    encoded = {}
    for hid, hdata in hands_data.items():
        req = Counter()
        joker_ok = set()
        for group in hdata['groups']:
            for tile_str in group['tiles']:
                if tile_str in TILE_MAP:
                    idx = TILE_MAP[tile_str]
                    req[idx] += 1
                    if group.get('joker_eligible', False):
                        joker_ok.add(idx)
        encoded[hid] = (req, joker_ok)
    
    # Run trials
    completions = {hid: [] for hid in hands_data}
    
    for trial in range(num_trials):
        trial_pool = pool.copy()
        random.shuffle(trial_pool)
        
        rack = Counter(trial_pool[:13])
        n_jokers = rack[JOKER]
        
        for hid, (req, joker_ok) in encoded.items():
            complete_at = None
            
            if can_complete(rack, n_jokers, req, joker_ok):
                complete_at = 0
            else:
                for turn in range(1, max_draws + 1):
                    if 13 + turn > len(trial_pool):
                        break
                    tile = trial_pool[13 + turn - 1]
                    rack[tile] += 1
                    if tile == JOKER:
                        n_jokers += 1
                    if can_complete(rack, n_jokers, req, joker_ok):
                        complete_at = turn
                        break
            
            completions[hid].append(complete_at)
    
    # Analyze
    results = {}
    for hid, hdata in hands_data.items():
        comp_list = [t for t in completions[hid] if t is not None]
        rate = len(comp_list) / num_trials
        results[hid] = {
            'hand_id': hid,
            'section': hdata.get('section', ''),
            'completion_rate': rate,
            'times_completed': len(comp_list)
        }
    
    return results

def print_results(results, top_n=15):
    sorted_results = sorted(results.values(), key=lambda x: x['completion_rate'], reverse=True)
    
    print("\n" + "="*70)
    print(f"TOP {top_n} EASIEST HANDS")
    print("="*70)
    for i, r in enumerate(sorted_results[:top_n], 1):
        print(f"{i:2d}. {r['hand_id']:35s} {r['section']:18s} {r['completion_rate']*100:5.1f}%")
    
    print("\n" + "="*70)
    print(f"TOP {top_n} HARDEST HANDS")
    print("="*70)
    for i, r in enumerate(sorted_results[-top_n:][::-1], 1):
        print(f"{i:2d}. {r['hand_id']:35s} {r['section']:18s} {r['completion_rate']*100:5.1f}%")
    
    # Sections
    print("\n" + "="*70)
    print("BY SECTION")
    print("="*70)
    sections = defaultdict(list)
    for r in results.values():
        sections[r['section']].append(r['completion_rate'])
    
    for section in sorted(sections.keys()):
        avg = np.mean(sections[section])
        print(f"{section:30s} {avg*100:5.1f}% avg ({len(sections[section])} hands)")

if __name__ == '__main__':
    with open('mahjong/mahjong_2026.json') as f:
        hands = json.load(f)
    
    print(f"Loaded {len(hands)} hands")
    results = run_experiment(hands, num_trials=100, max_draws=20)
    print_results(results)
    
    with open('hand_difficulty_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved to hand_difficulty_results.json")
