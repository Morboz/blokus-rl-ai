# Quickstart Guide: Blokus Reinforcement Learning AI

**Date**: 2025-11-07
**Feature**: 001-blokus-ai
**Phase**: 1 - Design & Contracts

## Overview

This guide provides step-by-step instructions for setting up the development environment and implementing the Blokus AlphaZero AI system. The implementation follows the architecture and contracts defined in the specification documents.

## Prerequisites

### Hardware Requirements

**Minimum Configuration:**
- CPU: 8+ cores (Intel i7 or AMD Ryzen 7)
- RAM: 32GB DDR4
- GPU: NVIDIA RTX 4090 (24GB VRAM) or equivalent
- Storage: 1TB NVMe SSD + 2TB secondary storage

**Recommended Configuration:**
- CPU: 16+ cores (AMD 7950X or Intel 13900K)
- RAM: 64GB DDR5
- GPU: RTX 4090 × 2 (for parallel training)
- Storage: 2TB NVMe + 4TB SSD

### Software Requirements

- **Operating System**: Ubuntu 22.04 LTS or later
- **Python**: 3.11 (recommended)
- **CUDA**: 12.0 or later (for GPU support)
- **Git**: 2.30 or later

## Development Environment Setup

### 1. Clone Repository and Setup Python Environment

```bash
# Clone the repository
git clone <repository-url>
cd blokus-rl-ai

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip
```

### 2. Install Dependencies

```bash
# Install core ML dependencies
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.24.3
pip install gymnasium==0.28.1
pip install pyarrow==12.0.1
pip install fastparquet==0.8.4

# Install development dependencies
pip install pytest==7.4.3
pip install pytest-benchmark==4.0.0
pip install hypothesis==6.82.0
pip install pytest-cov==4.1.0

# Install experiment tracking
pip install mlflow==2.7.1
pip install tensorboard==2.14.1
pip install pandas==2.1.1

# Install additional utilities
pip install numba==0.58.1
pip install matplotlib==3.7.2
pip install plotly==5.17.0
pip install tqdm==4.66.1
pip install pydantic==2.4.2
pip install dataclasses-json==0.5.9
```

### 3. Setup Project Structure

```bash
# Create project directories
mkdir -p src/{game,neural_network,mcts,training,evaluation,utils}
mkdir -p tests/{unit,integration,performance}
mkdir -p data/{models,checkpoints,training_data,evaluation_results}
mkdir -p configs/{training,model,evaluation}
mkdir -p logs/{training,evaluation}
mkdir -p scripts

# Verify structure
tree -L 3
```

## Project Implementation

### 1. Core Game Environment (src/game/)

Create the Blokus game implementation:

```python
# src/game/blokus_game.py
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class BlokusGame:
    """4-player Blokus game implementation"""

    def __init__(self, board_size: int = 20, num_players: int = 4):
        self.board_size = board_size
        self.num_players = num_players
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset game to initial state"""
        self.board = np.zeros((self.num_players, self.board_size, self.board_size), dtype=np.int8)
        self.current_player = 0
        self.player_pieces = [set(range(21)) for _ in range(self.num_players)]  # 21 pieces per player
        self.move_history = []
        self.consecutive_passes = 0
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Get current game state as tensor"""
        # Create canonical form with current player channel
        state = np.zeros((self.num_players + 1, self.board_size, self.board_size), dtype=np.float32)
        state[:self.num_players] = self.board
        state[self.num_players] = self.current_player  # Current player indicator
        return state

    def get_valid_moves(self, player: Optional[int] = None) -> np.ndarray:
        """Get binary mask of valid moves for player"""
        if player is None:
            player = self.current_player

        valid_moves = np.zeros(self.get_action_size(), dtype=np.int8)

        # Implementation of move validation logic
        # This is a placeholder - full implementation required
        for move_idx in range(self.get_action_size()):
            if self._is_valid_move(move_idx, player):
                valid_moves[move_idx] = 1

        return valid_moves

    def make_move(self, action: int) -> Optional[np.ndarray]:
        """Apply move and return new state, or None if invalid"""
        if not self._is_valid_move(action):
            return None

        # Apply move logic here
        self.move_history.append(action)
        self.consecutive_passes = 0
        self.current_player = (self.current_player + 1) % self.num_players

        return self.get_state()

    def is_game_over(self) -> bool:
        """Check if game is over"""
        return self.consecutive_passes >= self.num_players

    def get_action_size(self) -> int:
        """Total number of possible actions"""
        return 2048  # Approximate upper bound for all possible placements

    def _is_valid_move(self, action: int, player: Optional[int] = None) -> bool:
        """Check if move is valid (placeholder)"""
        # Full implementation required
        return True
```

### 2. Neural Network Implementation (src/neural_network/)

```python
# src/neural_network/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class BlokusNet(nn.Module):
    """AlphaZero neural network for Blokus"""

    def __init__(self,
                 board_size: int = 20,
                 input_channels: int = 5,
                 action_size: int = 2048,
                 num_filters: int = 128,
                 num_blocks: int = 6):
        super().__init__()

        self.board_size = board_size
        self.input_channels = input_channels
        self.action_size = action_size

        # Input convolution
        self.conv_input = nn.Conv2d(input_channels, num_filters, 3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_filters)

        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(num_filters) for _ in range(num_blocks)
        ])

        # Policy head
        self.policy_conv = nn.Conv2d(num_filters, 32, 1)
        self.policy_bn = nn.BatchNorm2d(32)
        self.policy_fc = nn.Linear(32 * board_size * board_size, action_size)

        # Value head
        self.value_conv = nn.Conv2d(num_filters, 1, 1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input processing
        x = F.relu(self.bn_input(self.conv_input(x)))

        # Residual blocks
        for block in self.res_blocks:
            x = block(x)

        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy = self.policy_fc(policy)

        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))

        return policy, value.squeeze(-1)

class ResidualBlock(nn.Module):
    """Residual block for neural network"""

    def __init__(self, num_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)
```

### 3. MCTS Implementation (src/mcts/)

```python
# src/mcts/mcts.py
import numpy as np
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class MCTSNode:
    """MCTS search node"""

    state: np.ndarray
    player: int
    parent: Optional['MCTSNode'] = None
    move: Optional[int] = None

    # Statistics
    visit_count: int = 0
    value_sum: float = 0.0

    # Children
    children: Dict[int, 'MCTSNode'] = field(default_factory=dict)
    legal_moves: np.ndarray = field(default_factory=lambda: np.array([]))

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def get_value(self) -> float:
        return self.value_sum / max(1, self.visit_count)

    def get_ucb1_score(self, exploration_weight: float = 1.0) -> float:
        if self.visit_count == 0:
            return float('inf')

        exploitation = self.get_value()
        exploration = exploration_weight * math.sqrt(math.log(self.parent.visit_count) / self.visit_count)
        return exploitation + exploration

class MCTS:
    """Monte Carlo Tree Search implementation"""

    def __init__(self, neural_network, exploration_weight: float = 1.0):
        self.neural_network = neural_network
        self.exploration_weight = exploration_weight
        self.root = None

    def search(self, state: np.ndarray, player: int, num_simulations: int = 100) -> np.ndarray:
        """Run MCTS search and return action probabilities"""
        self.root = MCTSNode(state.copy(), player)

        for _ in range(num_simulations):
            self._simulate()

        return self._get_action_probabilities()

    def _simulate(self) -> float:
        """Run single MCTS simulation"""
        node = self.root
        search_path = [node]

        # Selection phase
        while node.is_expanded():
            action, node = self._select_child(node)
            search_path.append(node)

        # Expansion and evaluation
        value = self._evaluate_and_expand(node)

        # Backup phase
        for node in reversed(search_path):
            node.visit_count += 1
            node.value_sum += value

        return value

    def _select_child(self, node: MCTSNode) -> Tuple[int, MCTSNode]:
        """Select child using UCB1"""
        legal_moves = np.where(node.legal_moves)[0]

        best_score = -float('inf')
        best_action = None
        best_child = None

        for action in legal_moves:
            child = node.children[action]
            score = child.get_ucb1_score(self.exploration_weight)

            if score > best_score:
                best_score = score
                best_action = action
                best_child = child

        return best_action, best_child

    def _evaluate_and_expand(self, node: MCTSNode) -> float:
        """Evaluate node and expand children"""
        # Get neural network prediction
        state_tensor = torch.from_numpy(node.state).unsqueeze(0).float()
        with torch.no_grad():
            policy_logits, value = self.neural_network(state_tensor)

        # Get legal moves and expand
        legal_moves = self._get_legal_moves(node.state, node.player)
        node.legal_moves = legal_moves

        # Create child nodes
        for action in np.where(legal_moves)[0]:
            child_state = self._apply_move(node.state, action, node.player)
            child_node = MCTSNode(child_state, 1 - node.player, parent=node, move=action)
            node.children[action] = child_node

        return value.item()

    def _get_action_probabilities(self) -> np.ndarray:
        """Get action probabilities from visit counts"""
        action_probs = np.zeros(self.root.get_action_size())

        for action, child in self.root.children.items():
            action_probs[action] = child.visit_count

        # Normalize
        total_visits = np.sum(action_probs)
        if total_visits > 0:
            action_probs /= total_visits

        return action_probs

    def _get_legal_moves(self, state: np.ndarray, player: int) -> np.ndarray:
        """Get legal moves for state (placeholder)"""
        # Implementation depends on game logic
        return np.ones(self.get_action_size(), dtype=np.int8)

    def _apply_move(self, state: np.ndarray, action: int, player: int) -> np.ndarray:
        """Apply move and return new state (placeholder)"""
        # Implementation depends on game logic
        return state.copy()
```

## Running the System

### 1. Basic Training Script

```python
# scripts/train_basic.py
import torch
import torch.optim as optim
from src.game.blokus_game import BlokusGame
from src.neural_network.model import BlokusNet
from src.mcts.mcts import MCTS

def basic_training_loop():
    """Basic training loop for testing"""

    # Initialize components
    game = BlokusGame()
    model = BlokusNet()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    mcts = MCTS(model, exploration_weight=1.0)

    # Training loop
    for iteration in range(100):  # Small number for testing
        print(f"Iteration {iteration}")

        # Self-play game
        state = game.reset()
        game_data = []

        while not game.is_game_over():
            # Get move probabilities from MCTS
            action_probs = mcts.search(state, game.current_player, num_simulations=50)

            # Select move
            action = np.random.choice(len(action_probs), p=action_probs)

            # Make move
            new_state = game.make_move(action)
            if new_state is None:
                break

            game_data.append((state, action_probs, game.current_player))
            state = new_state

        # Process game results and train
        # (Simplified - full implementation requires proper training logic)
        print(f"Game completed with {len(game_data)} moves")

        # Save checkpoint every 10 iterations
        if iteration % 10 == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'iteration': iteration,
            }, f'data/models/checkpoint_{iteration}.pt')

if __name__ == "__main__":
    basic_training_loop()
```

### 2. Running Tests

```bash
# Run unit tests
pytest tests/unit/ -v

# Run integration tests
pytest tests/integration/ -v

# Run performance benchmarks
pytest tests/performance/ --benchmark-only
```

### 3. Training with MLflow

```bash
# Start MLflow tracking server
mlflow ui --port 5000 &

# Run training with MLflow logging
python scripts/train_with_mlflow.py --config configs/training/basic.yaml
```

## Configuration Files

### Basic Training Configuration

```yaml
# configs/training/basic.yaml
training:
  num_iterations: 1000
  games_per_iteration: 100
  mcts_simulations: 100
  learning_rate: 0.001

model:
  architecture: "resnet"
  num_blocks: 6
  num_filters: 128
  board_size: 20

evaluation:
  frequency: 50
  games_per_opponent: 50
  opponents: ["random", "greedy"]
```

## Development Workflow

### 1. Code Development

```bash
# Create new feature branch
git checkout -b feature/blokus-game-implementation

# Make changes
vim src/game/blokus_game.py

# Run tests
pytest tests/unit/test_blokus_game.py -v

# Commit changes
git add src/game/blokus_game.py
git commit -m "Implement basic Blokus game logic"
```

### 2. Debugging

```python
# Add debugging to your code
import pdb; pdb.set_trace()

# Or use Python logging
import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
logger.debug("Debug message")
```

### 3. Performance Profiling

```bash
# Profile code execution
python -m cProfile -o profile.stats scripts/train_basic.py

# Analyze profile results
python -c "
import pstats
p = pstats.Stats('profile.stats')
p.sort_stats('cumulative').print_stats(20)
"
```

## Monitoring and Debugging

### 1. TensorBoard

```bash
# Start TensorBoard
tensorboard --logdir logs/training --port 6006 &

# View at http://localhost:6006
```

### 2. MLflow

```bash
# Start MLflow UI
mlflow ui --port 5000 &

# View at http://localhost:5000
```

### 3. Resource Monitoring

```bash
# Monitor GPU usage
watch -n 1 nvidia-smi

# Monitor memory usage
watch -n 1 'free -h && ps aux --sort=-%mem | head'
```

## Next Steps

1. **Complete Game Logic**: Implement full Blokus rules including piece validation and corner connections
2. **Action Encoding**: Implement comprehensive action encoding for all piece placements
3. **Training Pipeline**: Build complete AlphaZero training loop with proper data handling
4. **Evaluation Framework**: Implement baseline agents and evaluation metrics
5. **Hyperparameter Tuning**: Optimize MCTS parameters and neural network architecture

This quickstart guide provides the foundation for implementing the Blokus AlphaZero AI system. Follow the interface contracts and data models defined in the specification documents for a robust, scalable implementation.
