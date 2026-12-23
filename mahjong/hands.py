"""Hand evaluation for American Mahjong."""

from collections import Counter
from .tiles import Tile, TileType, parse_tile


def can_complete_hand(rack_tiles, hand_data):
    """
    Check if tiles can complete a hand.

    Args:
        rack_tiles: List of Tile objects
        hand_data: Dictionary with hand definition from JSON

    Returns:
        (can_complete, jokers_used)
    """
    tile_counts = Counter(rack_tiles)
    jokers_available = tile_counts.get(Tile(TileType.JOKER), 0)

    # Build required tile counts
    required_counts = Counter()
    joker_eligible_tiles = set()

    for group_data in hand_data['groups']:
        group_tiles = [parse_tile(t) for t in group_data['tiles']]
        is_joker_eligible = group_data.get('joker_eligible', False)

        for tile in group_tiles:
            required_counts[tile] += 1
            if is_joker_eligible:
                joker_eligible_tiles.add(tile)

    # Try to match tiles
    jokers_needed = 0

    for tile, needed in required_counts.items():
        if tile.is_joker():
            continue

        have = tile_counts.get(tile, 0)
        shortage = needed - have

        if shortage > 0:
            if tile in joker_eligible_tiles:
                jokers_needed += shortage
            else:
                return False, 0

    if jokers_needed <= jokers_available:
        return True, jokers_needed

    return False, 0


def calculate_hand_distance(rack, hand_data):
    """Calculate minimum distance to complete hand."""
    rack_counts = Counter(rack)

    required_counts = Counter()
    for group_data in hand_data['groups']:
        for tile_str in group_data['tiles']:
            tile = parse_tile(tile_str)
            required_counts[tile] += 1

    shared_tiles = sum(
        min(rack_counts[tile], required_counts[tile])
        for tile in set(rack_counts.keys()) | set(required_counts.keys())
    )

    return 14 - shared_tiles
