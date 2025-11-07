"""
Base data structures and enums for the Blokus RL AI system.

This module contains foundational types used throughout the Blokus AlphaZero implementation,
including game pieces, coordinates, moves, and utility constants.

Author: Claude AI
Date: 2025-11-07
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

import numpy as np
import numpy.typing as npt

# ============================================================================
# Core Enums
# ============================================================================


class PlayerColor(IntEnum):
    """Represents the four player colors in Blokus."""

    BLUE = 0
    YELLOW = 1
    RED = 2
    GREEN = 3

    @classmethod
    def from_index(cls, index: int) -> PlayerColor:
        """Create PlayerColor from index (0-3)."""
        if not 0 <= index <= 3:
            raise ValueError(f"Player index must be 0-3, got {index}")
        return cls(index)

    def to_index(self) -> int:
        """Get player index (0-3)."""
        return self.value

    def __str__(self) -> str:
        """String representation of color."""
        return self.name


class PieceType(IntEnum):
    """Represents the 21 different piece types in Blokus."""

    # Monomino (1 piece)
    MONOMINO = 0

    # Domino (1 piece)
    DOMINO = 1

    # Trominoes (2 pieces)
    L_TROMINO = 2
    I_TROMINO = 3

    # Tetrominoes (5 pieces)
    L_TETROMINO = 4
    SQUARE_TETROMINO = 5
    T_TETROMINO = 6
    L_SKEW_TETROMINO = 7
    I_TETROMINO = 8

    # Pentominoes (12 pieces)
    F_PENTOMINO = 9
    I_PENTOMINO = 10
    L_PENTOMINO = 11
    N_PENTOMINO = 12
    P_PENTOMINO = 13
    T_PENTOMINO = 14
    U_PENTOMINO = 15
    V_PENTOMINO = 16
    W_PENTOMINO = 17
    X_PENTOMINO = 18
    Y_PENTOMINO = 19
    Z_PENTOMINO = 20

    @classmethod
    def all_pieces(cls) -> list[PieceType]:
        """Get list of all piece types."""
        return list(cls)

    @classmethod
    def from_index(cls, index: int) -> PieceType:
        """Create PieceType from index (0-20)."""
        if not 0 <= index <= 20:
            raise ValueError(f"Piece index must be 0-20, got {index}")
        return cls(index)

    def to_index(self) -> int:
        """Get piece index (0-20)."""
        return self.value

    def get_name(self) -> str:
        """Get human-readable name for the piece."""
        return self.name.replace("_", " ").title()


class Direction(Enum):
    """Represents the four cardinal directions."""

    NORTH = (0, -1)
    SOUTH = (0, 1)
    EAST = (1, 0)
    WEST = (-1, 0)

    # Diagonal directions
    NORTHEAST = (1, -1)
    NORTHWEST = (-1, -1)
    SOUTHEAST = (1, 1)
    SOUTHWEST = (-1, 1)

    def __init__(self, dx: int, dy: int):
        """Initialize direction with delta coordinates."""
        self.dx = dx
        self.dy = dy

    def get_delta(self) -> tuple[int, int]:
        """Get coordinate delta for this direction."""
        return (self.dx, self.dy)


class Rotation(IntEnum):
    """Represents piece rotation in 90-degree increments."""

    ROTATION_0 = 0  # No rotation
    ROTATION_90 = 1  # 90 degrees clockwise
    ROTATION_180 = 2  # 180 degrees
    ROTATION_270 = 3  # 270 degrees clockwise (or 90 CCW)

    @classmethod
    def from_degrees(cls, degrees: int) -> Rotation:
        """Create rotation from degrees (must be multiple of 90)."""
        degrees_normalized = degrees % 360
        if degrees_normalized < 0:
            degrees_normalized += 360

        rotation_map = {
            0: cls.ROTATION_0,
            90: cls.ROTATION_90,
            180: cls.ROTATION_180,
            270: cls.ROTATION_270,
        }

        if degrees_normalized not in rotation_map:
            raise ValueError(f"Rotation must be multiple of 90 degrees, got {degrees}")

        return rotation_map[degrees_normalized]

    def to_degrees(self) -> int:
        """Convert rotation to degrees."""
        return self.value * 90

    def to_radians(self) -> float:
        """Convert rotation to radians."""
        return (self.value * 90) * (3.141592653589793 / 180)


class MoveType(Enum):
    """Type of move in Blokus."""

    PLACE_PIECE = "place_piece"
    PASS = "pass"


class GamePhase(Enum):
    """Phase of the game."""

    PLACEMENT = "placement"  # Normal piece placement phase
    GAME_OVER = "game_over"  # Game has ended


# ============================================================================
# Base Coordinate and Position Types
# ============================================================================


@dataclass(frozen=True)
class Coordinate:
    """Represents a board coordinate (row, col)."""

    row: int
    col: int

    def __post_init__(self) -> None:
        """Validate coordinate values."""
        if not isinstance(self.row, int) or not isinstance(self.col, int):
            raise TypeError("Coordinate values must be integers")

    def is_valid_for_board(self, board_size: int = 20) -> bool:
        """Check if coordinate is within board bounds."""
        return 0 <= self.row < board_size and 0 <= self.col < board_size

    def offset(self, dr: int, dc: int) -> Coordinate:
        """Create new coordinate with offset."""
        return Coordinate(self.row + dr, self.col + dc)

    def offset_by_direction(self, direction: Direction) -> Coordinate:
        """Create new coordinate offset by a direction."""
        return self.offset(direction.dy, direction.dx)

    def distance_to(self, other: Coordinate) -> int:
        """Calculate Manhattan distance to another coordinate."""
        return abs(self.row - other.row) + abs(self.col - other.col)

    def get_neighbors(self, diagonal: bool = False) -> list[Coordinate]:
        """Get adjacent coordinates (4-directional or 8-directional)."""
        if diagonal:
            directions = list(Direction)
        else:
            directions = [
                Direction.NORTH,
                Direction.SOUTH,
                Direction.EAST,
                Direction.WEST,
            ]

        return [self.offset_by_direction(d) for d in directions]

    def to_tuple(self) -> tuple[int, int]:
        """Convert to (row, col) tuple."""
        return (self.row, self.col)

    @classmethod
    def from_tuple(cls, coords: tuple[int, int]) -> Coordinate:
        """Create from (row, col) tuple."""
        return cls(row=coords[0], col=coords[1])

    def __str__(self) -> str:
        """String representation."""
        return f"({self.row}, {self.col})"

    def __repr__(self) -> str:
        """Developer representation."""
        return f"Coordinate(row={self.row}, col={self.col})"


@dataclass(frozen=True)
class Position:
    """Represents a piece placement position with rotation and reflection."""

    coordinate: Coordinate
    rotation: Rotation = Rotation.ROTATION_0
    reflection: bool = False  # True for reflected/flipped piece

    def __post_init__(self) -> None:
        """Validate position values."""
        if not isinstance(self.reflection, bool):
            raise TypeError("Reflection must be a boolean")

    def with_rotation(self, rotation: Rotation) -> Position:
        """Create new position with different rotation."""
        return Position(self.coordinate, rotation, self.reflection)

    def with_reflection(self, reflection: bool) -> Position:
        """Create new position with different reflection."""
        return Position(self.coordinate, self.rotation, reflection)

    def with_coordinate(self, coordinate: Coordinate) -> Position:
        """Create new position with different coordinate."""
        return Position(coordinate, self.rotation, self.reflection)

    def __str__(self) -> str:
        """String representation."""
        refl = " (reflected)" if self.reflection else ""
        return f"Pos{self.coordinate} rot={self.rotation.to_degrees()}°{refl}"


# ============================================================================
# Move Types
# ============================================================================


@dataclass(frozen=True)
class Move:
    """Represents a single move in Blokus."""

    # Move identification
    player_id: int  # 0-3
    move_type: MoveType

    # Piece placement (if applicable)
    piece_id: int | None = None  # 0-20
    position: Position | None = None

    # Move metadata
    move_id: str | None = None
    legal: bool = True

    def __post_init__(self) -> None:
        """Validate move fields."""
        if not 0 <= self.player_id <= 3:
            raise ValueError(f"Player ID must be 0-3, got {self.player_id}")

        if self.move_type == MoveType.PLACE_PIECE:
            if self.piece_id is None or self.position is None:
                raise ValueError("PLACE_PIECE moves must have piece_id and position")
            if not 0 <= self.piece_id <= 20:
                raise ValueError(f"Piece ID must be 0-20, got {self.piece_id}")
        elif self.move_type == MoveType.PASS:
            if self.piece_id is not None or self.position is not None:
                raise ValueError("PASS moves should not have piece_id or position")

    def is_pass(self) -> bool:
        """Check if this is a pass move."""
        return self.move_type == MoveType.PASS

    def is_piece_placement(self) -> bool:
        """Check if this is a piece placement move."""
        return self.move_type == MoveType.PLACE_PIECE

    def to_action_index(self) -> int:
        """
        Convert move to action index for neural network.

        Action encoding:
        - Pass: 0
        - Piece placements: 1 + (piece_id * 8 * 20 * 20) + (rotation * 20 * 20) +
                           (reflection * 20 * 20) + (row * 20) + col

        Total action space size: 1 + (21 * 8 * 20 * 20) = 1 + 67200 = 67201
        """
        if self.is_pass():
            return 0

        if not self.is_piece_placement() or self.position is None:
            raise ValueError("Cannot convert invalid move to action index")

        piece_id = self.piece_id
        rotation_index = self.position.rotation.value
        reflection_index = 1 if self.position.reflection else 0
        row = self.position.coordinate.row
        col = self.position.coordinate.col

        # Validate board bounds
        if not (0 <= row < 20 and 0 <= col < 20):
            raise ValueError(f"Coordinate out of bounds: ({row}, {col})")

        # Calculate action index
        rotation_reflection_index = rotation_index * 2 + reflection_index
        position_index = rotation_reflection_index * 20 * 20 + row * 20 + col
        action_index = 1 + piece_id * 8 * 20 * 20 + position_index

        return action_index

    @classmethod
    def from_action_index(cls, action_index: int, player_id: int) -> Move:
        """
        Create move from action index.

        Inverse of to_action_index().
        """
        if not 0 <= player_id <= 3:
            raise ValueError(f"Player ID must be 0-3, got {player_id}")

        if action_index == 0:
            return cls(player_id=player_id, move_type=MoveType.PASS)

        if action_index < 1:
            raise ValueError(f"Invalid action index: {action_index}")

        # Reverse the encoding
        adjusted_index = action_index - 1

        piece_id = adjusted_index // (8 * 20 * 20)
        remaining = adjusted_index % (8 * 20 * 20)

        rotation_reflection_index = remaining // (20 * 20)
        position_remaining = remaining % (20 * 20)

        rotation = Rotation(rotation_reflection_index // 2)
        reflection = (rotation_reflection_index % 2) == 1

        row = position_remaining // 20
        col = position_remaining % 20

        if piece_id > 20:
            raise ValueError(f"Invalid piece_id from action index: {piece_id}")

        coordinate = Coordinate(row=row, col=col)
        position = Position(
            coordinate=coordinate, rotation=rotation, reflection=reflection
        )

        return cls(
            player_id=player_id,
            move_type=MoveType.PLACE_PIECE,
            piece_id=piece_id,
            position=position,
        )

    def __str__(self) -> str:
        """String representation."""
        if self.is_pass():
            return f"Player {self.player_id}: PASS"
        else:
            return f"Player {self.player_id}: Place piece {self.piece_id} at {self.position}"


# ============================================================================
# Type Aliases and Constants
# ============================================================================

# Core type aliases
BoardArray = npt.NDArray[np.int8]  # Board representation (20x20 or 4x20x20)
PolicyArray = npt.NDArray[np.float32]  # Neural network policy output
ActionArray = npt.NDArray[np.float32]  # Action probabilities

# Game constants
BOARD_SIZE = 20
NUM_PLAYERS = 4
NUM_PIECES_PER_PLAYER = 21
TOTAL_PIECES = NUM_PLAYERS * NUM_PIECES_PER_PLAYER

# Action space constants
ACTION_SPACE_SIZE = 1 + (21 * 8 * 20 * 20)  # Pass + all piece placements
PASS_ACTION_INDEX = 0

# Piece shapes (simplified - actual piece shapes would be defined in pieces.py)
# These are basic representations for the type system
PIECE_SHAPES: dict[PieceType, list[tuple[int, int]]] = {
    PieceType.MONOMINO: [(0, 0)],
    PieceType.DOMINO: [(0, 0), (0, 1)],
    # Additional piece shapes would be added in the full implementation
    # ...
}

# Common collections
PlayerPieceSet = set[int]  # Available pieces for a player
ScoreList = list[int]  # Scores for all players
MoveList = list[Move]  # List of moves
LegalMoves = set[int]  # Set of legal action indices

# Training types
TrainingSampleTuple = tuple[BoardArray, PolicyArray, float]
GameStateDict = dict[str, Any]


# ============================================================================
# Utility Functions
# ============================================================================


def create_initial_player_pieces() -> PlayerPieceSet:
    """Create initial set of available pieces for a player."""
    return set(range(NUM_PIECES_PER_PLAYER))


def create_initial_scores() -> ScoreList:
    """Create initial scores (all zero)."""
    return [0] * NUM_PLAYERS


def is_valid_action_index(action_index: int) -> bool:
    """Check if action index is within valid range."""
    return 0 <= action_index < ACTION_SPACE_SIZE


def get_piece_type_from_index(piece_index: int) -> PieceType:
    """Get PieceType from index."""
    return PieceType.from_index(piece_index)


def get_player_color_from_index(player_index: int) -> PlayerColor:
    """Get PlayerColor from index."""
    return PlayerColor.from_index(player_index)


# ============================================================================
# Validation Functions
# ============================================================================


def validate_coordinate(coord: Coordinate, board_size: int = BOARD_SIZE) -> bool:
    """Validate coordinate is within board bounds."""
    return coord.is_valid_for_board(board_size)


def validate_player_id(player_id: int) -> bool:
    """Validate player ID is in correct range."""
    return 0 <= player_id < NUM_PLAYERS


def validate_piece_id(piece_id: int) -> bool:
    """Validate piece ID is in correct range."""
    return 0 <= piece_id < NUM_PIECES_PER_PLAYER


def validate_rotation(rotation: Rotation) -> bool:
    """Validate rotation is a valid Rotation enum value."""
    return isinstance(rotation, Rotation) and rotation in Rotation


def validate_move_structure(move: Move) -> bool:
    """Validate move structure is consistent."""
    try:
        if move.is_pass():
            return move.piece_id is None and move.position is None
        elif move.is_piece_placement():
            return (
                move.piece_id is not None
                and move.position is not None
                and validate_piece_id(move.piece_id)
            )
        return False
    except Exception:
        return False


# Export public API
__all__ = [
    # Enums
    "PlayerColor",
    "PieceType",
    "Direction",
    "Rotation",
    "MoveType",
    "GamePhase",
    # Data classes
    "Coordinate",
    "Position",
    "Move",
    # Type aliases
    "BoardArray",
    "PolicyArray",
    "ActionArray",
    "PlayerPieceSet",
    "ScoreList",
    "MoveList",
    "LegalMoves",
    "TrainingSampleTuple",
    "GameStateDict",
    # Constants
    "BOARD_SIZE",
    "NUM_PLAYERS",
    "NUM_PIECES_PER_PLAYER",
    "TOTAL_PIECES",
    "ACTION_SPACE_SIZE",
    "PASS_ACTION_INDEX",
    "PIECE_SHAPES",
    # Utility functions
    "create_initial_player_pieces",
    "create_initial_scores",
    "is_valid_action_index",
    "get_piece_type_from_index",
    "get_player_color_from_index",
    # Validation functions
    "validate_coordinate",
    "validate_player_id",
    "validate_piece_id",
    "validate_rotation",
    "validate_move_structure",
]
