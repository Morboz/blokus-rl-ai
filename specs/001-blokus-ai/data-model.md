# Data Model: Blokus Reinforcement Learning AI

**Date**: 2025-11-07
**Feature**: 001-blokus-ai
**Phase**: 1 - Design & Contracts

## Overview

This document defines the core data entities and relationships for the Blokus AlphaZero implementation. The data model supports 4-player game dynamics, AlphaZero training pipeline, and performance monitoring requirements.

## Core Entities

### 1. GameState

Represents the complete state of a Blokus game at any point in time.

```python
@dataclass
class GameState:
    """Complete representation of a Blokus game state"""

    # Board representation
    board: np.ndarray  # Shape: (4, 20, 20) - one channel per player
    board_size: int = 20
    num_players: int = 4

    # Player information
    current_player: int  # 0-3
    player_pieces: List[Set[int]]  # Available piece IDs for each player
    player_scores: List[int]  # Current scores for each player

    # Game metadata
    turn_count: int = 0
    game_id: str = ""
    move_history: List[Move] = field(default_factory=list)

    # Game status
    is_terminal: bool = False
    consecutive_passes: int = 0
    winner: Optional[int] = None  # Player ID or None

    def get_legal_moves(self, player_id: int) -> List[int]:
        """Return list of legal move indices for specified player"""
        pass

    def apply_move(self, move: 'Move') -> 'GameState':
        """Apply move and return new game state"""
        pass

    def is_valid_state(self) -> bool:
        """Validate game state invariants"""
        pass
```

**Fields Explanation**:
- `board`: 3D tensor with separate channels for each player's piece placements
- `player_pieces`: Sets of available piece IDs (0-20) for each of 4 players
- `current_player`: Index of player whose turn it is (0-3)
- `move_history`: Complete history of moves made in the game
- `consecutive_passes`: Track passes to detect game termination

### 2. Move

Represents a single move in Blokus (piece placement or pass).

```python
@dataclass
class Move:
    """Represents a single move in Blokus"""

    # Move identification
    move_id: str  # Unique identifier
    player_id: int  # 0-3
    move_type: MoveType  # PLACE_PIECE or PASS

    # Piece placement (if applicable)
    piece_id: Optional[int] = None  # 0-20 (21 pieces per player)
    position: Optional[Tuple[int, int]] = None  # (row, col)
    rotation: Optional[int] = None  # 0-3 (90-degree rotations)
    reflection: Optional[bool] = None  # True/False for flip

    # Move metadata
    timestamp: str = ""
    legal: bool = True
    mcts_visits: int = 0
    mcts_value: float = 0.0

    def to_action_index(self) -> int:
        """Convert move to action index for neural network"""
        pass

    @classmethod
    def from_action_index(cls, action_index: int) -> 'Move':
        """Create move from action index"""
        pass

    def get_piece_shape(self) -> Optional[np.ndarray]:
        """Get piece shape after rotation and reflection"""
        pass
```

**Enums**:
```python
class MoveType(Enum):
    PLACE_PIECE = "place_piece"
    PASS = "pass"
```

### 3. NeuralNetworkModel

Represents the AlphaZero neural network with policy and value heads.

```python
@dataclass
class NeuralNetworkModel:
    """AlphaZero neural network model"""

    # Model identification
    model_id: str
    version: str  # Training iteration/version
    created_at: str
    architecture: str = "resnet"

    # Model configuration
    input_channels: int = 5  # 4 player boards + current player indicator
    board_size: int = 20
    action_size: int = 2048  # Maximum possible moves
    hidden_layers: List[int] = field(default_factory=lambda: [256, 256])

    # Training configuration
    learning_rate: float = 0.001
    optimizer_state: Optional[Dict] = None
    training_iteration: int = 0

    # Model state
    state_dict: Optional[Dict] = None  # PyTorch model parameters
    is_training: bool = True

    # Performance metrics
    loss_history: List[float] = field(default_factory=list)
    accuracy_history: List[float] = field(default_factory=list)

    def predict(self, game_state: GameState) -> Tuple[np.ndarray, float]:
        """Predict policy and value for given game state"""
        pass

    def save_checkpoint(self, filepath: str) -> None:
        """Save model checkpoint"""
        pass

    @classmethod
    def load_checkpoint(cls, filepath: str) -> 'NeuralNetworkModel':
        """Load model from checkpoint"""
        pass
```

### 4. MCTSNode

Represents a node in the Monte Carlo Tree Search tree.

```python
@dataclass
class MCTSNode:
    """Monte Carlo Tree Search node"""

    # Node identification
    node_id: str
    game_state: GameState
    parent_id: Optional[str] = None
    player_id: int  # Player who made move to reach this node

    # Move information
    move: Optional[Move] = None  # Move that led to this node

    # MCTS statistics
    visit_count: int = 0
    value_sum: float = 0.0
    action_values: Dict[int, float] = field(default_factory=dict)  # action_index -> value
    action_visits: Dict[int, int] = field(default_factory=dict)  # action_index -> visits

    # Neural network predictions
    prior_policy: Optional[np.ndarray] = None  # Action prior probabilities
    network_value: Optional[float] = None  # Network value prediction

    # Tree structure
    children: Dict[int, str] = field(default_factory=dict)  # action_index -> child_node_id
    is_expanded: bool = False
    is_terminal: bool = False

    def get_ucb1_score(self, action_index: int, exploration_weight: float = 1.0) -> float:
        """Calculate UCB1 score for action selection"""
        pass

    def select_action(self, exploration_weight: float = 1.0) -> int:
        """Select action using UCB1 policy"""
        pass

    def expand(self, legal_actions: List[int], policy: np.ndarray) -> None:
        """Expand node with child actions"""
        pass

    def backup(self, value: float) -> None:
        """Backup value through tree"""
        pass
```

### 5. TrainingSample

Represents a single training sample generated from self-play.

```python
@dataclass
class TrainingSample:
    """Single training sample from self-play"""

    # Sample identification
    sample_id: str
    game_id: str
    move_number: int
    player_id: int

    # Game state and prediction
    game_state: GameState  # Canonical form (current player perspective)
    target_policy: np.ndarray  # MCTS visit count distribution
    target_value: float  # Game outcome from current player perspective

    # Metadata
    network_version: str  # Model version used for this move
    mcts_simulations: int  # Number of MCTS simulations performed
    timestamp: str = ""

    # Quality indicators
    search_confidence: float = 0.0  # Confidence in MCTS search
    value_accuracy: Optional[float] = None  # Accuracy if known from game outcome

    def to_training_tuple(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Convert to (state, policy, value) tuple for training"""
        pass

    @classmethod
    def from_game_record(cls, game_record: 'GameRecord', move_index: int) -> 'TrainingSample':
        """Create training sample from game record"""
        pass
```

### 6. GameRecord

Represents a complete self-play game with all moves and outcomes.

```python
@dataclass
class GameRecord:
    """Complete record of a self-play game"""

    # Game identification
    game_id: str
    timestamp: str
    training_iteration: int

    # Game configuration
    num_players: int = 4
    board_size: int = 20
    time_limit: Optional[float] = None

    # Game data
    initial_state: GameState
    moves: List[Move]
    final_state: GameState

    # Results
    winner: Optional[int]  # Player ID or None for tie
    final_scores: List[int]  # Final scores for all players
    game_length: int  # Number of moves

    # Quality metrics
    average_mcts_depth: float = 0.0
    average_search_time: float = 0.0
    total_searches: int = 0

    # Training metadata
    network_version: str
    training_config: Dict[str, Any] = field(default_factory=dict)

    def extract_training_samples(self) -> List[TrainingSample]:
        """Extract training samples from complete game"""
        pass

    def calculate_game_outcomes(self) -> Dict[int, float]:
        """Calculate game outcomes for each player (1 for win, -1 for loss)"""
        pass

    def validate_game_integrity(self) -> bool:
        """Validate that game follows Blokus rules"""
        pass
```

### 7. EvaluationResult

Represents results from evaluating model performance against baselines.

```python
@dataclass
class EvaluationResult:
    """Results from model evaluation"""

    # Evaluation identification
    evaluation_id: str
    model_version: str
    timestamp: str
    evaluation_type: str  # "vs_baseline", "self_play", "tournament"

    # Configuration
    num_games: int
    opponents: List[str]  # Baseline opponent names
    time_per_move: float

    # Results
    games_played: int
    wins: Dict[str, int]  # opponent_name -> win_count
    losses: Dict[str, int]  # opponent_name -> loss_count
    draws: Dict[str, int]  # opponent_name -> draw_count

    # Performance metrics
    win_rates: Dict[str, float]  # opponent_name -> win_rate
    average_scores: Dict[str, float]  # opponent_name -> avg_score_difference
    elo_scores: Dict[str, float]  # opponent_name -> elo_rating

    # Quality metrics
    average_move_time: float = 0.0
    average_mcts_depth: float = 0.0
    crashes: int = 0  # Number of crashes or timeouts

    # Statistical significance
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    p_values: Dict[str, float] = field(default_factory=dict)

    def calculate_elo_change(self, baseline_elo: float) -> float:
        """Calculate Elo rating change"""
        pass

    def is_statistically_significant(self, opponent: str, confidence: float = 0.95) -> bool:
        """Check if results are statistically significant"""
        pass
```

### 8. TrainingMetrics

Tracks training progress and performance over time.

```python
@dataclass
class TrainingMetrics:
    """Training metrics for a single iteration"""

    # Metrics identification
    iteration: int
    timestamp: str
    model_version: str

    # Training data metrics
    games_generated: int
    samples_collected: int
    data_generation_rate: float  # games per hour

    # Training performance
    training_loss: float
    policy_loss: float
    value_loss: float
    learning_rate: float

    # Model performance
    validation_loss: float
    validation_accuracy: float
    overfitting_indicator: float

    # Self-play performance
    average_game_length: float
    average_score: float
    win_rate_vs_random: float

    # Resource usage
    gpu_utilization: float = 0.0
    memory_usage_mb: float = 0.0
    training_time_hours: float = 0.0

    # Evaluation results
    elo_rating: float = 0.0
    win_rate_vs_greedy: float = 0.0

    def is_converging(self, window_size: int = 10) -> bool:
        """Check if training is converging"""
        pass

    def detect_overfitting(self, threshold: float = 0.1) -> bool:
        """Detect if model is overfitting"""
        pass
```

## Entity Relationships

```mermaid
erDiagram
    GameState ||--o{ Move : "has moves"
    GameState ||--|| GameRecord : "initial/final state"
    GameRecord ||--o{ TrainingSample : "generates samples"
    TrainingSample }o--|| NeuralNetworkModel : "uses model version"
    MCTSNode }o--|| GameState : "contains state"
    MCTSNode ||--o{ MCTSNode : "parent-child relationship"
    EvaluationResult }o--|| NeuralNetworkModel : "evaluates model"
    TrainingMetrics }o--|| NeuralNetworkModel : "tracks model performance"
```

## Data Validation Rules

### Game State Validation
1. **Board Integrity**: No overlapping pieces across player channels
2. **Piece Count**: Each player has between 0-21 pieces available
3. **Score Validity**: Scores are non-negative and sum to reasonable values
4. **Turn Order**: Current player index is within valid range (0-3)
5. **Move History**: All moves in history must be legal when applied sequentially

### Move Validation
1. **Piece Validity**: Piece ID must be in player's available pieces
2. **Position Validity**: Position must be within board bounds (0-19, 0-19)
3. **Legal Placement**: Piece must not overlap existing pieces
4. **Corner Connection**: Must satisfy Blokus corner connection rules
5. **Action Index**: Action index must map to valid move encoding

### Training Sample Validation
1. **Policy Distribution**: Target policy must sum to 1.0
2. **Value Range**: Target value must be in [-1, 1] range
3. **State Consistency**: Game state must be in canonical form
4. **Legal Moves**: Target policy must only assign probability to legal moves

### Model Validation
1. **Architecture Consistency**: Model dimensions must match game requirements
2. **Output Validation**: Policy outputs must be non-negative and sum to 1.0
3. **Value Range**: Value outputs must be in [-1, 1] range
4. **Gradient Flow**: Model must support gradient computation

## Data Flow

1. **Self-Play Generation**: GameRecord → TrainingSample → training data
2. **Neural Network Training**: TrainingSample → NeuralNetworkModel → updated model
3. **MCTS Integration**: GameState → MCTSNode → action selection
4. **Evaluation**: NeuralNetworkModel → EvaluationResult → performance metrics
5. **Progress Tracking**: TrainingMetrics → monitoring and optimization

This data model provides a comprehensive foundation for implementing the AlphaZero Blokus AI with proper separation of concerns, validation, and performance monitoring capabilities.
