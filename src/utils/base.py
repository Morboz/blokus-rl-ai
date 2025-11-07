"""
Base classes and interfaces for Blokus RL AI system

This module defines abstract base classes that implement the contracts specified
in the API contracts document, providing the foundation for all system components.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .exceptions import (
    ModelNotLoadedError,
)
from .types import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    NUM_PLAYERS,
    ActionArray,
    BoardArray,
    GameStateDict,
    Move,
    PolicyArray,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Game Environment Interfaces
# ============================================================================


class BlokusGameInterface(ABC):
    """Interface for Blokus game environment."""

    @abstractmethod
    def get_initial_state(self) -> BoardArray:
        """
        Returns initial game state as tensor.

        Returns:
            np.ndarray: Shape (5, 20, 20) - 4 player boards + current player channel
        """
        pass

    @abstractmethod
    def get_valid_moves(self, state: BoardArray, player: int) -> np.ndarray:
        """
        Returns binary mask of valid moves.

        Args:
            state: Current game state tensor
            player: Player ID (0-3)

        Returns:
            np.ndarray: Binary mask of shape (action_size,)
        """
        pass

    @abstractmethod
    def make_move(self, state: BoardArray, action: int, player: int) -> BoardArray:
        """
        Apply move and return new state.

        Args:
            state: Current game state tensor
            action: Action index
            player: Player making the move

        Returns:
            np.ndarray: New game state tensor

        Raises:
            InvalidMoveError: If move is invalid
        """
        pass

    @abstractmethod
    def is_game_over(self, state: BoardArray) -> bool:
        """
        Check if game is over.

        Args:
            state: Current game state tensor

        Returns:
            bool: True if game is over
        """
        pass

    @abstractmethod
    def get_game_result(self, state: BoardArray, player: int) -> float:
        """
        Get game result from player's perspective.

        Args:
            state: Final game state tensor
            player: Player ID (0-3)

        Returns:
            float: Game outcome in [-1, 1] range
        """
        pass

    @abstractmethod
    def get_canonical_form(self, state: BoardArray, player: int) -> BoardArray:
        """
        Convert state to canonical form (player's perspective).

        Args:
            state: Current game state tensor
            player: Current player ID

        Returns:
            np.ndarray: Canonical state tensor
        """
        pass

    @abstractmethod
    def get_action_size(self) -> int:
        """Return total number of possible actions."""
        pass

    @abstractmethod
    def get_board_size(self) -> tuple[int, int]:
        """Return board dimensions (height, width)."""
        pass

    @abstractmethod
    def get_num_players(self) -> int:
        """Return number of players."""
        pass

    @abstractmethod
    def state_to_dict(self, state: BoardArray) -> GameStateDict:
        """Convert state tensor to dictionary representation."""
        pass

    @abstractmethod
    def state_from_dict(self, state_dict: GameStateDict) -> BoardArray:
        """Convert dictionary representation to state tensor."""
        pass

    @abstractmethod
    def move_to_action(self, move: Move) -> int:
        """Convert Move object to action index."""
        pass

    @abstractmethod
    def action_to_move(self, action: int, player: int) -> Move:
        """Convert action index to Move object."""
        pass

    def get_symmetries(
        self, state: BoardArray, pi: PolicyArray
    ) -> list[tuple[BoardArray, PolicyArray]]:
        """
        Get board symmetries for data augmentation.

        Args:
            state: Game state tensor
            pi: Policy array

        Returns:
            List of (state, policy) tuples for each symmetry
        """
        # Default implementation - can be overridden
        return [(state, pi)]

    def render(self, state: BoardArray) -> str:
        """
        Get string representation of board state.

        Args:
            state: Game state tensor

        Returns:
            String representation of board
        """
        # Default implementation
        return f"Board state shape: {state.shape}"


# ============================================================================
# Neural Network Interfaces
# ============================================================================


class NeuralNetworkInterface(ABC):
    """Interface for AlphaZero neural network."""

    @abstractmethod
    def predict(self, state: BoardArray) -> tuple[PolicyArray, float]:
        """
        Predict policy and value for given state.

        Args:
            state: Game state tensor shape (batch, channels, height, width)

        Returns:
            Tuple[np.ndarray, float]: (policy_logits, value)
                - policy_logits: shape (batch, action_size)
                - value: shape (batch,)
        """
        pass

    @abstractmethod
    def predict_batch(self, states: list[BoardArray]) -> tuple[PolicyArray, np.ndarray]:
        """
        Predict for batch of states.

        Args:
            states: List of game state tensors

        Returns:
            Tuple[np.ndarray, np.ndarray]: (policies, values)
                - policies: shape (batch, action_size)
                - values: shape (batch,)
        """
        pass

    @abstractmethod
    def train_step(
        self, training_data: list[tuple[BoardArray, PolicyArray, float]]
    ) -> dict[str, float]:
        """
        Perform one training step.

        Args:
            training_data: List of (state, target_policy, target_value) tuples

        Returns:
            Dictionary with training metrics (loss, policy_loss, value_loss, etc.)
        """
        pass

    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """Save model to file."""
        pass

    @abstractmethod
    def load_model(self, filepath: str) -> None:
        """Load model from file."""
        pass

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Get model information and parameters."""
        pass

    def is_loaded(self) -> bool:
        """Check if model is loaded and ready for inference."""
        return True

    def set_training_mode(self, training: bool) -> None:
        """Set model to training or evaluation mode."""
        pass

    def get_device(self) -> str:
        """Get device model is running on."""
        return "cpu"


# ============================================================================
# MCTS Interfaces
# ============================================================================


class MCTSNodeInterface(ABC):
    """Interface for MCTS tree node."""

    @abstractmethod
    def is_expanded(self) -> bool:
        """Check if node has been expanded."""
        pass

    @abstractmethod
    def get_value(self) -> float:
        """Get node value."""
        pass

    @abstractmethod
    def get_visit_count(self) -> int:
        """Get number of times node was visited."""
        pass

    @abstractmethod
    def get_action_probabilities(self, temperature: float = 1.0) -> ActionArray:
        """
        Get action probabilities based on visit counts.

        Args:
            temperature: Temperature parameter for exploration

        Returns:
            Action probabilities array
        """
        pass

    @abstractmethod
    def select_child(self, exploration_constant: float) -> MCTSNodeInterface:
        """Select child using UCB1 formula."""
        pass

    @abstractmethod
    def expand(
        self,
        action_probabilities: ActionArray,
        game: BlokusGameInterface,
        state: BoardArray,
        player: int,
    ) -> None:
        """Expand node with given action probabilities."""
        pass

    @abstractmethod
    def backup(self, value: float) -> None:
        """Backup value through tree."""
        pass

    @abstractmethod
    def get_children(self) -> dict[int, MCTSNodeInterface]:
        """Get child nodes."""
        pass

    @abstractmethod
    def get_state(self) -> BoardArray:
        """Get state associated with this node."""
        pass

    @abstractmethod
    def get_player(self) -> int:
        """Get player who made move to reach this node."""
        pass


class MCTSInterface(ABC):
    """Interface for Monte Carlo Tree Search."""

    @abstractmethod
    def search(
        self, game: BlokusGameInterface, state: BoardArray, player: int
    ) -> ActionArray:
        """
        Run MCTS search and return action probabilities.

        Args:
            game: Game environment
            state: Current state
            player: Current player

        Returns:
            Action probabilities array
        """
        pass

    @abstractmethod
    def get_best_action(self, temperature: float = 1.0) -> int:
        """
        Get best action based on search results.

        Args:
            temperature: Temperature for action selection

        Returns:
            Best action index
        """
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Get search statistics."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset search tree."""
        pass


# ============================================================================
# Training Interfaces
# ============================================================================


class TrainingDataBufferInterface(ABC):
    """Interface for training data storage."""

    @abstractmethod
    def add_sample(self, state: BoardArray, policy: PolicyArray, value: float) -> None:
        """Add training sample to buffer."""
        pass

    @abstractmethod
    def add_batch(self, samples: list[tuple[BoardArray, PolicyArray, float]]) -> None:
        """Add batch of training samples."""
        pass

    @abstractmethod
    def sample_batch(
        self, batch_size: int
    ) -> list[tuple[BoardArray, PolicyArray, float]]:
        """Sample random batch from buffer."""
        pass

    @abstractmethod
    def get_size(self) -> int:
        """Get current buffer size."""
        pass

    @abstractmethod
    def is_ready(self, min_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all samples from buffer."""
        pass

    @abstractmethod
    def save_buffer(self, filepath: str) -> None:
        """Save buffer to file."""
        pass

    @abstractmethod
    def load_buffer(self, filepath: str) -> None:
        """Load buffer from file."""
        pass


class SelfPlayInterface(ABC):
    """Interface for self-play game generation."""

    @abstractmethod
    def play_game(
        self,
        game: BlokusGameInterface,
        neural_network: NeuralNetworkInterface,
        mcts: MCTSInterface,
    ) -> list[tuple[BoardArray, PolicyArray, float]]:
        """
        Play a single self-play game.

        Args:
            game: Game environment
            neural_network: Neural network for move selection
            mcts: MCTS for search

        Returns:
            List of training samples from the game
        """
        pass

    @abstractmethod
    def generate_games(
        self, num_games: int
    ) -> list[tuple[BoardArray, PolicyArray, float]]:
        """
        Generate multiple self-play games.

        Args:
            num_games: Number of games to generate

        Returns:
            Training samples from all games
        """
        pass

    @abstractmethod
    def get_game_stats(self) -> dict[str, Any]:
        """Get statistics from generated games."""
        pass


# ============================================================================
# Evaluation Interfaces
# ============================================================================


class EvaluatorInterface(ABC):
    """Interface for model evaluation."""

    @abstractmethod
    def evaluate_model(
        self, model: NeuralNetworkInterface, opponents: list[str], num_games: int
    ) -> dict[str, float]:
        """
        Evaluate model against opponents.

        Args:
            model: Model to evaluate
            opponents: List of opponent types
            num_games: Number of games per opponent

        Returns:
            Evaluation results dictionary
        """
        pass

    @abstractmethod
    def tournament(self, models: list[NeuralNetworkInterface]) -> dict[str, Any]:
        """
        Run tournament between multiple models.

        Args:
            models: List of models to compete

        Returns:
            Tournament results
        """
        pass

    @abstractmethod
    def get_evaluation_report(self) -> dict[str, Any]:
        """Get detailed evaluation report."""
        pass


# ============================================================================
# Storage Interfaces
# ============================================================================


class StorageInterface(ABC):
    """Interface for data storage operations."""

    @abstractmethod
    def save_training_data(
        self, data: list[tuple[BoardArray, PolicyArray, float]], filepath: str
    ) -> None:
        """Save training data to file."""
        pass

    @abstractmethod
    def load_training_data(
        self, filepath: str
    ) -> list[tuple[BoardArray, PolicyArray, float]]:
        """Load training data from file."""
        pass

    @abstractmethod
    def save_model_checkpoint(
        self, model: NeuralNetworkInterface, metrics: dict[str, Any], filepath: str
    ) -> None:
        """Save model checkpoint with metadata."""
        pass

    @abstractmethod
    def load_model_checkpoint(
        self, filepath: str
    ) -> tuple[NeuralNetworkInterface, dict[str, Any]]:
        """Load model checkpoint with metadata."""
        pass

    @abstractmethod
    def save_game_records(self, games: list[dict[str, Any]], filepath: str) -> None:
        """Save game records to file."""
        pass

    @abstractmethod
    def load_game_records(self, filepath: str) -> list[dict[str, Any]]:
        """Load game records from file."""
        pass


# ============================================================================
# Base Implementations (Partial)
# ============================================================================


class BaseBlokusGame(BlokusGameInterface):
    """Base implementation of Blokus game interface."""

    def __init__(self, board_size: int = BOARD_SIZE, num_players: int = NUM_PLAYERS):
        """Initialize base game."""
        self.board_size = board_size
        self.num_players = num_players
        self.action_size = ACTION_SPACE_SIZE

    def get_action_size(self) -> int:
        """Return total number of possible actions."""
        return self.action_size

    def get_board_size(self) -> tuple[int, int]:
        """Return board dimensions (height, width)."""
        return (self.board_size, self.board_size)

    def get_num_players(self) -> int:
        """Return number of players."""
        return self.num_players


class BaseNeuralNetwork(NeuralNetworkInterface):
    """Base implementation of neural network interface."""

    def __init__(self, action_size: int = ACTION_SPACE_SIZE):
        """Initialize base neural network."""
        self.action_size = action_size
        self._is_loaded = False
        self._training_mode = True
        self._device = "cpu"

    def is_loaded(self) -> bool:
        """Check if model is loaded and ready for inference."""
        return self._is_loaded

    def set_training_mode(self, training: bool) -> None:
        """Set model to training or evaluation mode."""
        self._training_mode = training

    def get_device(self) -> str:
        """Get device model is running on."""
        return self._device

    def _ensure_loaded(self) -> None:
        """Ensure model is loaded before use."""
        if not self.is_loaded():
            raise ModelNotLoadedError("Neural network model is not loaded")


class BaseMCTSNode(MCTSNodeInterface):
    """Base implementation of MCTS node interface."""

    def __init__(
        self,
        state: BoardArray,
        player: int,
        parent: BaseMCTSNode | None = None,
        action: int | None = None,
    ):
        """Initialize base MCTS node."""
        self._state = state.copy()
        self._player = player
        self._parent = parent
        self._action = action
        self._children: dict[int, BaseMCTSNode] = {}
        self._visit_count = 0
        self._value_sum = 0.0
        self._action_probabilities: ActionArray | None = None
        self._is_expanded = False

    def is_expanded(self) -> bool:
        """Check if node has been expanded."""
        return self._is_expanded

    def get_value(self) -> float:
        """Get node value."""
        if self._visit_count == 0:
            return 0.0
        return self._value_sum / self._visit_count

    def get_visit_count(self) -> int:
        """Get number of times node was visited."""
        return self._visit_count

    def get_state(self) -> BoardArray:
        """Get state associated with this node."""
        return self._state.copy()

    def get_player(self) -> int:
        """Get player who made move to reach this node."""
        return self._player

    def get_children(self) -> dict[int, MCTSNodeInterface]:
        """Get child nodes."""
        return dict(self._children)


# Export public API
__all__ = [
    # Game interfaces
    "BlokusGameInterface",
    "BaseBlokusGame",
    # Neural network interfaces
    "NeuralNetworkInterface",
    "BaseNeuralNetwork",
    # MCTS interfaces
    "MCTSNodeInterface",
    "MCTSInterface",
    "BaseMCTSNode",
    # Training interfaces
    "TrainingDataBufferInterface",
    "SelfPlayInterface",
    # Evaluation interfaces
    "EvaluatorInterface",
    # Storage interfaces
    "StorageInterface",
]
