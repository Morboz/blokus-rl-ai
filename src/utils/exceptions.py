"""
Exception hierarchy for Blokus RL AI system

This module defines custom exceptions used throughout the Blokus AlphaZero implementation,
providing clear error handling and debugging information.
"""

from __future__ import annotations

import traceback
from typing import Any


class BlokusAIError(Exception):
    """Base exception class for all Blokus AI system errors."""

    def __init__(
        self,
        message: str,
        details: dict[str, Any] | None = None,
        cause: Exception | None = None,
    ):
        """Initialize Blokus AI error.

        Args:
            message: Human-readable error message
            details: Additional context information as key-value pairs
            cause: The underlying exception that caused this error
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.cause = cause

    def __str__(self) -> str:
        """String representation with details."""
        base_msg = self.message
        if self.details:
            detail_str = ", ".join(f"{k}={v}" for k, v in self.details.items())
            base_msg += f" ({detail_str})"
        if self.cause:
            base_msg += f" caused by: {self.cause}"
        return base_msg

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dictionary for logging."""
        return {
            "type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
            "cause": str(self.cause) if self.cause else None,
            "traceback": traceback.format_exc(),
        }


# ============================================================================
# Game Logic Exceptions
# ============================================================================


class GameError(BlokusAIError):
    """Base class for all game-related errors."""

    pass


class InvalidMoveError(GameError):
    """Raised when an invalid move is attempted."""

    def __init__(
        self, message: str, move: Any | None = None, player: int | None = None, **kwargs
    ):
        """Initialize invalid move error."""
        details = kwargs.get("details", {})
        if move is not None:
            details["move"] = str(move)
        if player is not None:
            details["player"] = player
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class IllegalPlacementError(InvalidMoveError):
    """Raised when a piece placement violates game rules."""

    def __init__(
        self,
        message: str,
        piece_id: int | None = None,
        position: Any | None = None,
        violation_type: str | None = None,
        **kwargs,
    ):
        """Initialize illegal placement error."""
        details = kwargs.get("details", {})
        if piece_id is not None:
            details["piece_id"] = piece_id
        if position is not None:
            details["position"] = str(position)
        if violation_type is not None:
            details["violation_type"] = violation_type
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class OutOfBoundsError(InvalidMoveError):
    """Raised when a move tries to place outside the board."""

    def __init__(self, position: Any, board_size: int = 20, **kwargs):
        """Initialize out of bounds error."""
        message = f"Position {position} is outside board bounds (0-{board_size-1})"
        details = kwargs.get("details", {})
        details.update({"position": str(position), "board_size": board_size})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class PieceNotAvailableError(InvalidMoveError):
    """Raised when trying to use a piece that's already been played."""

    def __init__(self, piece_id: int, player: int, **kwargs):
        """Initialize piece not available error."""
        message = f"Piece {piece_id} is not available for player {player}"
        details = kwargs.get("details", {})
        details.update({"piece_id": piece_id, "player": player})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class GameOverError(GameError):
    """Raised when trying to make a move after game has ended."""

    def __init__(self, message: str = "Game is over, no moves allowed", **kwargs):
        super().__init__(message, **kwargs)


class InvalidGameStateError(GameError):
    """Raised when game state is inconsistent or corrupted."""

    def __init__(self, message: str, state_issue: str | None = None, **kwargs):
        """Initialize invalid game state error."""
        details = kwargs.get("details", {})
        if state_issue:
            details["state_issue"] = state_issue
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class InvalidPlayerError(GameError):
    """Raised when player ID is invalid or out of turn."""

    def __init__(self, player_id: int, expected_player: int | None = None, **kwargs):
        """Initialize invalid player error."""
        if expected_player is not None:
            message = f"Invalid player: {player_id}, expected: {expected_player}"
        else:
            message = f"Invalid player ID: {player_id} (must be 0-3)"

        details = kwargs.get("details", {})
        details.update({"player_id": player_id, "expected_player": expected_player})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# MCTS Exceptions
# ============================================================================


class MCTSError(BlokusAIError):
    """Base class for all MCTS-related errors."""

    pass


class MCTSNodeError(MCTSError):
    """Raised when there's an issue with MCTS node operations."""

    def __init__(self, message: str, node_id: str | None = None, **kwargs):
        """Initialize MCTS node error."""
        details = kwargs.get("details", {})
        if node_id:
            details["node_id"] = node_id
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class NoLegalMovesError(MCTSError):
    """Raised when MCTS can't find any legal moves from a position."""

    def __init__(self, player: int, game_state: str | None = None, **kwargs):
        """Initialize no legal moves error."""
        message = f"No legal moves available for player {player}"
        details = kwargs.get("details", {})
        details.update({"player": player})
        if game_state:
            details["game_state_summary"] = game_state
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class MCTSTimeoutError(MCTSError):
    """Raised when MCTS search exceeds time limit."""

    def __init__(
        self, time_limit: float, actual_time: float, simulations: int, **kwargs
    ):
        """Initialize MCTS timeout error."""
        message = f"MCTS search timeout: {actual_time:.2f}s > {time_limit:.2f}s"
        details = kwargs.get("details", {})
        details.update(
            {
                "time_limit": time_limit,
                "actual_time": actual_time,
                "simulations_completed": simulations,
            }
        )
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Neural Network Exceptions
# ============================================================================


class NeuralNetworkError(BlokusAIError):
    """Base class for all neural network-related errors."""

    pass


class ModelNotLoadedError(NeuralNetworkError):
    """Raised when trying to use a neural network that hasn't been loaded."""

    def __init__(self, model_path: str | None = None, **kwargs):
        """Initialize model not loaded error."""
        message = "Neural network model is not loaded"
        if model_path:
            message += f" (attempted path: {model_path})"

        details = kwargs.get("details", {})
        if model_path:
            details["model_path"] = model_path
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class InvalidInputShapeError(NeuralNetworkError):
    """Raised when input tensor has wrong shape for neural network."""

    def __init__(self, expected_shape: tuple, actual_shape: tuple, **kwargs):
        """Initialize invalid input shape error."""
        message = f"Invalid input shape: expected {expected_shape}, got {actual_shape}"
        details = kwargs.get("details", {})
        details.update({"expected_shape": expected_shape, "actual_shape": actual_shape})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class ModelInferenceError(NeuralNetworkError):
    """Raised when neural network inference fails."""

    def __init__(self, message: str, model_name: str | None = None, **kwargs):
        """Initialize model inference error."""
        details = kwargs.get("details", {})
        if model_name:
            details["model_name"] = model_name
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Training Exceptions
# ============================================================================


class TrainingError(BlokusAIError):
    """Base class for all training-related errors."""

    pass


class DataBufferError(TrainingError):
    """Raised when there's an issue with the training data buffer."""

    def __init__(self, message: str, buffer_size: int | None = None, **kwargs):
        """Initialize data buffer error."""
        details = kwargs.get("details", {})
        if buffer_size is not None:
            details["buffer_size"] = buffer_size
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class InsufficientDataError(TrainingError):
    """Raised when there's not enough training data."""

    def __init__(self, required: int, available: int, **kwargs):
        """Initialize insufficient data error."""
        message = f"Insufficient training data: need {required}, have {available}"
        details = kwargs.get("details", {})
        details.update({"required_samples": required, "available_samples": available})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class CheckpointError(TrainingError):
    """Raised when there's an issue saving/loading model checkpoints."""

    def __init__(
        self,
        message: str,
        checkpoint_path: str | None = None,
        operation: str | None = None,
        **kwargs,
    ):
        """Initialize checkpoint error."""
        details = kwargs.get("details", {})
        if checkpoint_path:
            details["checkpoint_path"] = checkpoint_path
        if operation:
            details["operation"] = operation
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Configuration and Setup Exceptions
# ============================================================================


class ConfigurationError(BlokusAIError):
    """Raised when there's an issue with system configuration."""

    def __init__(
        self,
        message: str,
        config_key: str | None = None,
        config_file: str | None = None,
        **kwargs,
    ):
        """Initialize configuration error."""
        details = kwargs.get("details", {})
        if config_key:
            details["config_key"] = config_key
        if config_file:
            details["config_file"] = config_file
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class DependencyError(BlokusAIError):
    """Raised when required dependencies are missing or incompatible."""

    def __init__(self, dependency: str, version: str | None = None, **kwargs):
        """Initialize dependency error."""
        message = f"Missing or incompatible dependency: {dependency}"
        if version:
            message += f" (version: {version})"

        details = kwargs.get("details", {})
        details.update({"dependency": dependency})
        if version:
            details["required_version"] = version
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Storage and I/O Exceptions
# ============================================================================


class StorageError(BlokusAIError):
    """Base class for all storage-related errors."""

    pass


class FileFormatError(StorageError):
    """Raised when file format is invalid or corrupted."""

    def __init__(
        self,
        message: str,
        file_path: str | None = None,
        expected_format: str | None = None,
        **kwargs,
    ):
        """Initialize file format error."""
        details = kwargs.get("details", {})
        if file_path:
            details["file_path"] = file_path
        if expected_format:
            details["expected_format"] = expected_format
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class DataCorruptionError(StorageError):
    """Raised when stored data appears to be corrupted."""

    def __init__(self, message: str, data_source: str | None = None, **kwargs):
        """Initialize data corruption error."""
        details = kwargs.get("details", {})
        if data_source:
            details["data_source"] = data_source
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Performance and Resource Exceptions
# ============================================================================


class PerformanceError(BlokusAIError):
    """Base class for performance-related errors."""

    pass


class MemoryError(PerformanceError):
    """Raised when system runs out of memory."""

    def __init__(
        self,
        memory_required: int | None = None,
        memory_available: int | None = None,
        **kwargs,
    ):
        """Initialize memory error."""
        message = "Insufficient memory for operation"
        details = kwargs.get("details", {})
        if memory_required is not None:
            details["memory_required_mb"] = memory_required // (1024 * 1024)
        if memory_available is not None:
            details["memory_available_mb"] = memory_available // (1024 * 1024)
        kwargs["details"] = details
        super().__init__(message, **kwargs)


class ResourceTimeoutError(PerformanceError):
    """Raised when an operation times out."""

    def __init__(self, operation: str, timeout_seconds: float, **kwargs):
        """Initialize resource timeout error."""
        message = (
            f"Operation '{operation}' timed out after {timeout_seconds:.2f} seconds"
        )
        details = kwargs.get("details", {})
        details.update({"operation": operation, "timeout_seconds": timeout_seconds})
        kwargs["details"] = details
        super().__init__(message, **kwargs)


# ============================================================================
# Utility Functions
# ============================================================================


def handle_exception(exc: Exception, context: str | None = None) -> BlokusAIError:
    """Convert any exception to a BlokusAIError with context.

    Args:
        exc: The original exception
        context: Additional context about where the error occurred

    Returns:
        A BlokusAIError with appropriate details
    """
    if isinstance(exc, BlokusAIError):
        # Already a Blokus AI error, just add context
        if context and "context" not in exc.details:
            exc.details["context"] = context
        return exc

    # Convert to appropriate Blokus AI error
    message = f"{exc.__class__.__name__}: {exc}"
    details = {"original_exception": exc.__class__.__name__}
    if context:
        details["context"] = context

    return BlokusAIError(message, details=details, cause=exc)


def format_exception_for_logging(exc: Exception) -> dict[str, Any]:
    """Format exception for structured logging.

    Args:
        exc: Exception to format

    Returns:
        Dictionary with exception information suitable for logging
    """
    if isinstance(exc, BlokusAIError):
        return exc.to_dict()
    else:
        return {
            "type": exc.__class__.__name__,
            "message": str(exc),
            "details": {},
            "cause": None,
            "traceback": traceback.format_exc(),
        }


# Export public API
__all__ = [
    # Base exception
    "BlokusAIError",
    # Game exceptions
    "GameError",
    "InvalidMoveError",
    "IllegalPlacementError",
    "OutOfBoundsError",
    "PieceNotAvailableError",
    "GameOverError",
    "InvalidGameStateError",
    "InvalidPlayerError",
    # MCTS exceptions
    "MCTSError",
    "MCTSNodeError",
    "NoLegalMovesError",
    "MCTSTimeoutError",
    # Neural network exceptions
    "NeuralNetworkError",
    "ModelNotLoadedError",
    "InvalidInputShapeError",
    "ModelInferenceError",
    # Training exceptions
    "TrainingError",
    "DataBufferError",
    "InsufficientDataError",
    "CheckpointError",
    # Configuration exceptions
    "ConfigurationError",
    "DependencyError",
    # Storage exceptions
    "StorageError",
    "FileFormatError",
    "DataCorruptionError",
    # Performance exceptions
    "PerformanceError",
    "MemoryError",
    "ResourceTimeoutError",
    # Utility functions
    "handle_exception",
    "format_exception_for_logging",
]
