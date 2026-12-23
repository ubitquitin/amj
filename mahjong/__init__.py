"""
American Mahjong core implementation.
"""

from .tiles import (
    Tile, TileType, Wind, Dragon, TileSet,
    parse_tile, parse_tiles
)

from .hands import (
    can_complete_hand, calculate_hand_distance
)

__all__ = [
    'Tile', 'TileType', 'Wind', 'Dragon', 'TileSet',
    'parse_tile', 'parse_tiles',
    'can_complete_hand', 'calculate_hand_distance'
]
