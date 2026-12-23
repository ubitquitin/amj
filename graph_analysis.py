"""Hand connectivity graph - builds and analyzes hand relationships."""

import json
import networkx as nx
from collections import Counter
from mahjong import parse_tile

def load_hands():
    with open('mahjong/mahjong_2026.json') as f:
        return json.load(f)

def calculate_distance(hand1_data, hand2_data):
    """Tile-substitution distance between hands."""
    tiles1 = Counter()
    for group in hand1_data['groups']:
        for tile_str in group['tiles']:
            tiles1[parse_tile(tile_str)] += 1
    
    tiles2 = Counter()
    for group in hand2_data['groups']:
        for tile_str in group['tiles']:
            tiles2[parse_tile(tile_str)] += 1
    
    shared = sum(min(tiles1[t], tiles2[t]) for t in set(tiles1) | set(tiles2))
    return 14 - shared

def build_graph(hands_data, max_distance=6):
    """Build connectivity graph."""
    G = nx.Graph()
    hand_ids = list(hands_data.keys())
    
    for hand_id in hand_ids:
        hand = hands_data[hand_id]
        G.add_node(hand_id, section=hand.get('section', ''))
    
    print(f"Calculating distances between {len(hand_ids)} hands...")
    for i, h1 in enumerate(hand_ids):
        if i % 100 == 0:
            print(f"  {i}/{len(hand_ids)}")
        for h2 in hand_ids[i+1:]:
            dist = calculate_distance(hands_data[h1], hands_data[h2])
            if dist <= max_distance:
                G.add_edge(h1, h2, distance=dist)
    
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G

def export_for_visualization(G):
    """Export to JSON for D3.js."""
    nodes = [{'id': n, 'section': G.nodes[n]['section'], 'degree': G.degree(n)} 
             for n in G.nodes()]
    edges = [{'source': u, 'target': v, 'distance': d['distance']} 
             for u, v, d in G.edges(data=True)]
    
    with open('graph_data.json', 'w') as f:
        json.dump({'nodes': nodes, 'edges': edges}, f, indent=2)
    print("Exported to graph_data.json")

if __name__ == '__main__':
    hands = load_hands()
    print(f"Loaded {len(hands)} hands")
    G = build_graph(hands)
    export_for_visualization(G)
    print("Done! Open graph_visualization.html to view.")
