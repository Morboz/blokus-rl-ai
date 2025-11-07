# API Contracts: Blokus Reinforcement Learning AI

**Date**: 2025-11-07
**Feature**: 001-blokus-ai
**Phase**: 1 - Design & Contracts

## Overview

This document defines the core interfaces and contracts for the Blokus AlphaZero system. These contracts specify the interactions between game environment, neural network, MCTS, training pipeline, and evaluation components.

## Core Interfaces

### 1. Game Environment Interface

```python
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
import numpy as np

class BlokusGameInterface(ABC):
    """Interface for Blokus game environment"""

    @abstractmethod
    def get_initial_state(self) -> np.ndarray:
        """
        Returns initial game state as tensor

        Returns:
            np.ndarray: Shape (5, 20, 20) - 4 player boards + current player channel
        """
        pass

    @abstractmethod
    def get_valid_moves(self, state: np.ndarray, player: int) -> np.ndarray:
        """
        Returns binary mask of valid moves

        Args:
            state: Current game state tensor
            player: Player ID (0-3)

        Returns:
            np.ndarray: Binary mask of shape (action_size,)
        """
        pass

    @abstractmethod
    def make_move(self, state: np.ndarray, action: int, player: int) -> np.ndarray:
        """
        Apply move and return new state

        Args:
            state: Current game state tensor
            action: Action index
            player: Player making the move

        Returns:
            np.ndarray: New game state tensor
        """
        pass

    @abstractmethod
    def is_game_over(self, state: np.ndarray) -> bool:
        """
        Check if game is over

        Args:
            state: Current game state tensor

        Returns:
            bool: True if game is over
        """
        pass

    @abstractmethod
    def get_game_result(self, state: np.ndarray, player: int) -> float:
        """
        Get game result from player's perspective

        Args:
            state: Final game state tensor
            player: Player ID (0-3)

        Returns:
            float: Game outcome in [-1, 1] range
        """
        pass

    @abstractmethod
    def get_canonical_form(self, state: np.ndarray, player: int) -> np.ndarray:
        """
        Convert state to canonical form (player's perspective)

        Args:
            state: Current game state tensor
            player: Current player ID

        Returns:
            np.ndarray: Canonical state tensor
        """
        pass

    @abstractmethod
    def get_action_size(self) -> int:
        """Return total number of possible actions"""
        pass

    @abstractmethod
    def get_board_size(self) -> Tuple[int, int]:
        """Return board dimensions (height, width)"""
        pass

    @abstractmethod
    def get_num_players(self) -> int:
        """Return number of players"""
        pass
```

### 2. Neural Network Interface

```python
class NeuralNetworkInterface(ABC):
    """Interface for AlphaZero neural network"""

    @abstractmethod
    def predict(self, state: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Predict policy and value for given state

        Args:
            state: Game state tensor shape (batch, channels, height, width)

        Returns:
            Tuple[np.ndarray, float]: (policy_logits, value)
                - policy_logits: shape (batch, action_size)
                - value: shape (batch,)
        """
        pass

    @abstractmethod
    def predict_batch(self, states: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict for batch of states

        Args:
            states: List of game state tensors

        Returns:
            Tuple[np.ndarray, np.ndarray]: (policies, values)
        """
        pass

    @abstractmethod
    def train_step(self,
                   states: np.ndarray,
                   target_policies: np.ndarray,
                   target_values: np.ndarray) -> Dict[str, float]:
        """
        Perform one training step

        Args:
            states: Batch of states shape (batch, channels, height, width)
            target_policies: Target policy distributions shape (batch, action_size)
            target_values: Target values shape (batch,)

        Returns:
            Dict[str, float]: Training metrics (loss, policy_loss, value_loss)
        """
        pass

    @abstractmethod
    def save_checkpoint(self, filepath: str, iteration: int, metrics: Dict[str, Any]) -> None:
        """Save model checkpoint with metadata"""
        pass

    @abstractmethod
    def load_checkpoint(self, filepath: str) -> Dict[str, Any]:
        """Load model checkpoint and return metadata"""
        pass

    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model configuration and metadata"""
        pass
```

### 3. MCTS Interface

```python
class MCTSInterface(ABC):
    """Interface for Monte Carlo Tree Search"""

    @abstractmethod
    def search(self,
               state: np.ndarray,
               player: int,
               num_simulations: int = 100) -> np.ndarray:
        """
        Run MCTS search and return action probabilities

        Args:
            state: Current game state tensor
            player: Current player ID
            num_simulations: Number of MCTS simulations

        Returns:
            np.ndarray: Action probability distribution shape (action_size,)
        """
        pass

    @abstractmethod
    def get_best_action(self, state: np.ndarray, player: int, temperature: float = 1.0) -> int:
        """
        Get best action using MCTS

        Args:
            state: Current game state tensor
            player: Current player ID
            temperature: Temperature for action selection

        Returns:
            int: Selected action index
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset MCTS tree for new game"""
        pass

    @abstractmethod
    def get_search_stats(self) -> Dict[str, Any]:
        """Get search statistics and diagnostics"""
        pass

    @abstractmethod
    def set_exploration_weight(self, weight: float) -> None:
        """Set exploration weight for UCB1 formula"""
        pass
```

### 4. Training Pipeline Interface

```python
class TrainingPipelineInterface(ABC):
    """Interface for AlphaZero training pipeline"""

    @abstractmethod
    def run_self_play(self,
                     num_games: int,
                     model_version: str) -> List[Dict[str, Any]]:
        """
        Generate self-play games

        Args:
            num_games: Number of games to generate
            model_version: Model version to use for play

        Returns:
            List[Dict]: Game records with states, policies, and outcomes
        """
        pass

    @abstractmethod
    def train_model(self,
                   training_data: List[Dict[str, Any]],
                   num_epochs: int = 1) -> Dict[str, float]:
        """
        Train neural network on training data

        Args:
            training_data: List of training samples
            num_epochs: Number of training epochs

        Returns:
            Dict[str, float]: Training metrics
        """
        pass

    @abstractmethod
    def evaluate_model(self,
                      model_version: str,
                      opponents: List[str],
                      num_games: int = 100) -> Dict[str, Any]:
        """
        Evaluate model against opponents

        Args:
            model_version: Model to evaluate
            opponents: List of opponent names
            num_games: Number of games per opponent

        Returns:
            Dict[str, Any]: Evaluation results
        """
        pass

    @abstractmethod
    def run_training_iteration(self,
                              iteration: int,
                              games_per_iteration: int = 1000) -> Dict[str, Any]:
        """
        Run complete training iteration

        Args:
            iteration: Training iteration number
            games_per_iteration: Number of self-play games

        Returns:
            Dict[str, Any]: Training metrics and results
        """
        pass

    @abstractmethod
    def save_training_state(self, filepath: str) -> None:
        """Save complete training state"""
        pass

    @abstractmethod
    def load_training_state(self, filepath: str) -> Dict[str, Any]:
        """Load training state and resume training"""
        pass
```

### 5. Evaluation Interface

```python
class EvaluationInterface(ABC):
    """Interface for model evaluation and benchmarking"""

    @abstractmethod
    def play_game(self,
                  player1: str,
                  player2: str,
                  player3: str = None,
                  player4: str = None) -> Dict[str, Any]:
        """
        Play a single game between specified agents

        Args:
            player1-4: Agent/model identifiers

        Returns:
            Dict: Game result and statistics
        """
        pass

    @abstractmethod
    def run_tournament(self,
                      participants: List[str],
                      games_per_matchup: int = 50) -> Dict[str, Any]:
        """
        Run round-robin tournament

        Args:
            participants: List of participant identifiers
            games_per_matchup: Games per head-to-head matchup

        Returns:
            Dict: Tournament results and rankings
        """
        pass

    @abstractmethod
    def calculate_elo_ratings(self, game_results: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculate Elo ratings from game results

        Args:
            game_results: List of game outcome dictionaries

        Returns:
            Dict[str, float]: Agent ID to Elo rating mapping
        """
        pass

    @abstractmethod
    def benchmark_performance(self,
                            model_version: str,
                            test_positions: List[np.ndarray]) -> Dict[str, Any]:
        """
        Benchmark model performance on test positions

        Args:
            model_version: Model to benchmark
            test_positions: List of test game states

        Returns:
            Dict: Performance metrics and analysis
        """
        pass
```

## Configuration Contracts

### 1. Training Configuration

```python
@dataclass
class TrainingConfig:
    """Configuration for AlphaZero training"""

    # Training parameters
    num_iterations: int = 1000
    games_per_iteration: int = 1000
    training_epochs: int = 10
    batch_size: int = 32

    # Learning parameters
    learning_rate: float = 0.001
    learning_rate_schedule: str = "cosine"
    weight_decay: float = 1e-4
    momentum: float = 0.9

    # MCTS parameters
    mcts_simulations: int = 100
    mcts_exploration_weight: float = 1.0
    mcts_temperature: float = 1.0
    mcts_temperature_decay: float = 0.999

    # Self-play parameters
    max_game_length: int = 400
    resignation_threshold: float = -0.9
    augment_data: bool = True

    # Evaluation parameters
    evaluation_frequency: int = 10
    evaluation_games: int = 100
    win_rate_threshold: float = 0.55

    # Checkpointing
    checkpoint_frequency: int = 50
    max_checkpoints: int = 10

    # Resource limits
    max_memory_gb: float = 32.0
    gpu_memory_fraction: float = 0.9

    def validate(self) -> bool:
        """Validate configuration parameters"""
        return all([
            self.num_iterations > 0,
            self.games_per_iteration > 0,
            self.learning_rate > 0,
            0 < self.mcts_exploration_weight < 2,
            0 < self.mcts_temperature <= 1,
        ])
```

### 2. Model Configuration

```python
@dataclass
class ModelConfig:
    """Configuration for neural network architecture"""

    # Architecture
    architecture_type: str = "resnet"
    num_res_blocks: int = 6
    num_filters: int = 128
    num_hidden_units: int = 256

    # Input/output
    input_channels: int = 5  # 4 player boards + current player
    board_size: int = 20
    action_size: int = 2048

    # Regularization
    dropout_rate: float = 0.3
    batch_norm: bool = True
    weight_init: str = "xavier_uniform"

    # Training
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "policy": 1.0,
        "value": 1.0
    })

    # Optimization
    optimizer: str = "adam"
    learning_rate: float = 0.001
    scheduler: str = "cosine_annealing"

    def validate(self) -> bool:
        """Validate model configuration"""
        return all([
            self.num_res_blocks > 0,
            self.num_filters > 0,
            self.action_size > 0,
            0 <= self.dropout_rate < 1,
        ])
```

### 3. Evaluation Configuration

```python
@dataclass
class EvaluationConfig:
    """Configuration for model evaluation"""

    # Tournament settings
    tournament_type: str = "round_robin"  # "round_robin", "swiss", "elimination"
    games_per_matchup: int = 50
    time_per_move: float = 1.0

    # Opponents
    baseline_opponents: List[str] = field(default_factory=lambda: [
        "random", "greedy", "minimax_depth_2"
    ])

    # Metrics
    calculate_elo: bool = True
    statistical_tests: bool = True
    confidence_level: float = 0.95

    # Performance benchmarks
    benchmark_positions: int = 100
    search_depth_test: bool = True

    # Output
    save_games: bool = True
    save_statistics: bool = True
    visualize_results: bool = False

    def validate(self) -> bool:
        """Validate evaluation configuration"""
        return all([
            self.games_per_matchup > 0,
            self.time_per_move > 0,
            0 < self.confidence_level < 1,
        ])
```

## Error Handling Contracts

### 1. Exception Classes

```python
class BlokusAIBaseException(Exception):
    """Base exception for Blokus AI system"""
    pass

class GameStateError(BlokusAIBaseException):
    """Raised for invalid game states"""
    pass

class InvalidMoveError(BlokusAIBaseException):
    """Raised for illegal moves"""
    pass

class ModelError(BlokusAIBaseException):
    """Raised for neural network errors"""
    pass

class TrainingError(BlokusAIBaseException):
    """Raised for training pipeline errors"""
    pass

class MCTSError(BlokusAIBaseException):
    """Raised for MCTS search errors"""
    pass

class EvaluationError(BlokusAIBaseException):
    """Raised for evaluation errors"""
    pass
```

### 2. Error Response Format

```python
@dataclass
class ErrorResponse:
    """Standard error response format"""

    error_type: str
    error_message: str
    error_code: str
    timestamp: str
    context: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation"""
        return asdict(self)
```

## Data Format Contracts

### 1. Training Data Format

```python
@dataclass
class TrainingDataFormat:
    """Format for training data storage"""

    # Metadata
    version: str = "1.0"
    created_at: str
    model_version: str
    iteration: int

    # Data fields
    states_shape: Tuple[int, ...] = (None, 5, 20, 20)  # (batch, channels, height, width)
    policies_shape: Tuple[int, ...] = (None, 2048)     # (batch, action_size)
    values_shape: Tuple[int, ...] = (None,)             # (batch,)

    # Data types
    state_dtype: str = "float32"
    policy_dtype: str = "float32"
    value_dtype: str = "float32"

    # Compression
    compression: str = "lz4"
    chunk_size: int = 1000

    def validate_data(self,
                     states: np.ndarray,
                     policies: np.ndarray,
                     values: np.ndarray) -> bool:
        """Validate training data format"""
        return all([
            states.shape[1:] == self.states_shape[1:],
            policies.shape[1:] == self.policies_shape[1:],
            values.shape[1:] == self.values_shape[1:],
            states.shape[0] == policies.shape[0] == values.shape[0],
        ])
```

### 2. Checkpoint Format

```python
@dataclass
class CheckpointFormat:
    """Format for model checkpoints"""

    version: str = "1.0"

    # Model state
    model_state_dict: Dict[str, Any]
    optimizer_state_dict: Dict[str, Any]

    # Training metadata
    iteration: int
    training_loss: float
    validation_loss: float
    best_metric: float

    # Configuration
    model_config: ModelConfig
    training_config: TrainingConfig

    # Timestamps
    created_at: str
    training_duration_hours: float

    # Performance metrics
    metrics: Dict[str, float] = field(default_factory=dict)

    def validate(self) -> bool:
        """Validate checkpoint format"""
        required_fields = [
            'model_state_dict', 'optimizer_state_dict',
            'iteration', 'model_config', 'training_config'
        ]
        return all(hasattr(self, field) for field in required_fields)
```

These contracts provide a comprehensive interface specification for the Blokus AlphaZero system, ensuring consistent interactions between components and enabling modular development and testing.
