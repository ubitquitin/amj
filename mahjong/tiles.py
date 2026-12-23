"""
Core tile definitions for American Mahjong.

Defines tile types, counts, and operations for the American Mahjong tile set.
"""

from enum import Enum, auto
from dataclasses import dataclass
from typing import Optional


class TileType(Enum):
    """Types of tiles in American Mahjong."""
    BAM = auto()      # Bamboo (1-9)
    CRAK = auto()     # Character (1-9)
    DOT = auto()      # Dot (1-9)
    WIND = auto()     # N, E, W, S
    DRAGON = auto()   # Red, Green, White (Soap)
    FLOWER = auto()   # F
    JOKER = auto()    # *


class Wind(Enum):
    """Wind tile values."""
    NORTH = "N"
    EAST = "E"
    WEST = "W"
    SOUTH = "S"


class Dragon(Enum):
    """Dragon tile values."""
    RED = "R"
    GREEN = "G"
    SOAP = "0"  # White dragon (Soap) - displayed as 0, not W


@dataclass(frozen=True)
class Tile:
    """
    Represents a single tile in American Mahjong.

    Attributes:
        tile_type: The type of tile (BAM, CRAK, DOT, WIND, DRAGON, FLOWER, JOKER)
        value: Optional value (1-9 for suited tiles, Wind/Dragon enum for honors)
    """
    tile_type: TileType
    value: Optional[int | Wind | Dragon] = None

    def __post_init__(self):
        """Validate tile construction."""
        if self.tile_type in (TileType.BAM, TileType.CRAK, TileType.DOT):
            if not isinstance(self.value, int) or not 1 <= self.value <= 9:
                raise ValueError(f"Suited tiles must have value 1-9, got {self.value}")
        elif self.tile_type == TileType.WIND:
            if not isinstance(self.value, Wind):
                raise ValueError(f"Wind tiles must have Wind enum value, got {self.value}")
        elif self.tile_type == TileType.DRAGON:
            if not isinstance(self.value, Dragon):
                raise ValueError(f"Dragon tiles must have Dragon enum value, got {self.value}")
        elif self.tile_type in (TileType.FLOWER, TileType.JOKER):
            if self.value is not None:
                raise ValueError(f"{self.tile_type.name} tiles should not have a value")

    def __str__(self) -> str:
        """Human-readable string representation."""
        if self.tile_type == TileType.BAM:
            return f"{self.value}B"
        elif self.tile_type == TileType.CRAK:
            return f"{self.value}C"
        elif self.tile_type == TileType.DOT:
            return f"{self.value}D"
        elif self.tile_type == TileType.WIND:
            return self.value.value
        elif self.tile_type == TileType.DRAGON:
            return self.value.value
        elif self.tile_type == TileType.FLOWER:
            return "F"
        elif self.tile_type == TileType.JOKER:
            return "*"
        return "?"

    def __repr__(self) -> str:
        """Developer-friendly representation."""
        return f"Tile({str(self)})"

    def is_suited(self) -> bool:
        """Check if tile is a suited tile (BAM, CRAK, DOT)."""
        return self.tile_type in (TileType.BAM, TileType.CRAK, TileType.DOT)

    def is_honor(self) -> bool:
        """Check if tile is an honor tile (WIND, DRAGON)."""
        return self.tile_type in (TileType.WIND, TileType.DRAGON)

    def is_terminal(self) -> bool:
        """Check if tile is a terminal (1 or 9 of a suit)."""
        return self.is_suited() and self.value in (1, 9)

    def is_simple(self) -> bool:
        """Check if tile is a simple (2-8 of a suit)."""
        return self.is_suited() and 2 <= self.value <= 8

    def is_joker(self) -> bool:
        """Check if tile is a joker."""
        return self.tile_type == TileType.JOKER

    def is_flower(self) -> bool:
        """Check if tile is a flower."""
        return self.tile_type == TileType.FLOWER

    def matches_suit(self, other: 'Tile') -> bool:
        """Check if two tiles are from the same suit."""
        if not (self.is_suited() and other.is_suited()):
            return False
        return self.tile_type == other.tile_type

    def is_consecutive(self, other: 'Tile') -> bool:
        """Check if this tile is consecutive to another (same suit, adjacent value)."""
        if not self.matches_suit(other):
            return False
        return abs(self.value - other.value) == 1


class TileSet:
    """
    Represents the complete set of tiles available in American Mahjong.

    Total: 152 tiles
    - Suited tiles (BAM, CRAK, DOT): 4 copies each of 1-9 = 108 tiles
    - Winds (N, E, W, S): 4 copies each = 16 tiles
    - Dragons (R, G, W): 4 copies each = 12 tiles
    - Flowers: 8 copies = 8 tiles
    - Jokers: 8 copies = 8 tiles
    """

    @staticmethod
    def get_tile_count(tile: Tile) -> int:
        """Get the number of copies of a tile in a standard set."""
        if tile.tile_type in (TileType.FLOWER, TileType.JOKER):
            return 8
        return 4

    @staticmethod
    def all_tiles() -> list[Tile]:
        """Generate all tiles in a standard American Mahjong set."""
        tiles = []

        # Suited tiles: 4 each of 1-9 for BAM, CRAK, DOT
        for tile_type in (TileType.BAM, TileType.CRAK, TileType.DOT):
            for value in range(1, 10):
                for _ in range(4):
                    tiles.append(Tile(tile_type, value))

        # Winds: 4 each of N, E, W, S
        for wind in Wind:
            for _ in range(4):
                tiles.append(Tile(TileType.WIND, wind))

        # Dragons: 4 each of R, G, W
        for dragon in Dragon:
            for _ in range(4):
                tiles.append(Tile(TileType.DRAGON, dragon))

        # Flowers: 8 copies
        for _ in range(8):
            tiles.append(Tile(TileType.FLOWER))

        # Jokers: 8 copies
        for _ in range(8):
            tiles.append(Tile(TileType.JOKER))

        return tiles

    @staticmethod
    def unique_tiles() -> list[Tile]:
        """Generate list of unique tile types (one of each)."""
        tiles = []

        # Suited tiles: 1-9 for each suit
        for tile_type in (TileType.BAM, TileType.CRAK, TileType.DOT):
            for value in range(1, 10):
                tiles.append(Tile(tile_type, value))

        # Winds
        for wind in Wind:
            tiles.append(Tile(TileType.WIND, wind))

        # Dragons
        for dragon in Dragon:
            tiles.append(Tile(TileType.DRAGON, dragon))

        # Flower and Joker (single instances)
        tiles.append(Tile(TileType.FLOWER))
        tiles.append(Tile(TileType.JOKER))

        return tiles


def parse_tile(s: str) -> Tile:
    """
    Parse a tile from string notation.

    Examples:
        "1B" -> Tile(BAM, 1)
        "9C" -> Tile(CRAK, 9)
        "5D" -> Tile(DOT, 5)
        "N" -> Tile(WIND, NORTH)
        "R" -> Tile(DRAGON, RED)
        "F" -> Tile(FLOWER)
        "*" -> Tile(JOKER)

    Args:
        s: String representation of tile

    Returns:
        Parsed Tile object

    Raises:
        ValueError: If string cannot be parsed
    """
    s = s.strip().upper()

    if s == "*":
        return Tile(TileType.JOKER)
    if s == "F":
        return Tile(TileType.FLOWER)

    # Wind tiles
    wind_map = {"N": Wind.NORTH, "E": Wind.EAST, "W": Wind.WEST, "S": Wind.SOUTH}
    if s in wind_map:
        return Tile(TileType.WIND, wind_map[s])

    # Dragon tiles - "0" for white dragon (Soap)
    dragon_map = {"R": Dragon.RED, "G": Dragon.GREEN, "0": Dragon.SOAP}
    if s in dragon_map:
        return Tile(TileType.DRAGON, dragon_map[s])

    # For White dragon, use "SOAP" or handle special case
    if s in ("SOAP", "WHITE"):
        return Tile(TileType.DRAGON, Dragon.SOAP)

    # Suited tiles: format is <number><suit>
    if len(s) >= 2:
        try:
            value = int(s[:-1])
            suit = s[-1]

            suit_map = {"B": TileType.BAM, "C": TileType.CRAK, "D": TileType.DOT}
            if suit in suit_map and 1 <= value <= 9:
                return Tile(suit_map[suit], value)
        except ValueError:
            pass

    raise ValueError(f"Cannot parse tile from string: '{s}'")


def parse_tiles(s: str) -> list[Tile]:
    """
    Parse multiple tiles from a space-separated string.

    Example:
        "1B 2B 3B N E W" -> [Tile(BAM,1), Tile(BAM,2), Tile(BAM,3),
                              Tile(WIND,NORTH), Tile(WIND,EAST), Tile(WIND,WEST)]

    Args:
        s: Space-separated string of tiles

    Returns:
        List of parsed Tile objects
    """
    return [parse_tile(token) for token in s.split() if token.strip()]
