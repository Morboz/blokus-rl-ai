"""
pytest configuration and fixtures for Blokus RL AI tests
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_game_state():
    """Create a sample game state for testing"""
    # 5 x 20 x 20 tensor: 4 player boards + current player indicator
    state = np.zeros((5, 20, 20), dtype=np.float32)
    state[4] = 0  # Current player is player 0
    return state


@pytest.fixture
def sample_action_mask():
    """Create a sample action mask for testing"""
    # 2048 possible actions (upper bound for Blokus)
    mask = np.zeros(2048, dtype=np.int8)
    # Mark first 100 actions as valid for testing
    mask[:100] = 1
    return mask


@pytest.fixture
def sample_policy_distribution():
    """Create a sample policy distribution for testing"""
    policy = np.random.rand(2048)
    policy = policy / np.sum(policy)  # Normalize
    return policy


@pytest.fixture
def sample_value():
    """Create a sample value for testing"""
    return np.random.uniform(-1.0, 1.0)


@pytest.fixture
def sample_training_data(sample_game_state, sample_policy_distribution, sample_value):
    """Create sample training data for testing"""
    return {
        'states': np.array([sample_game_state]),
        'policies': np.array([sample_policy_distribution]),
        'values': np.array([sample_value])
    }


# Performance testing configuration
def pytest_configure(config):
    """Configure pytest for performance testing"""
    config.addinivalue_line(
        "markers", "performance: marks tests as performance benchmarks", append=True
    )
    config.addinivalue_line(
        "markers", "slow: marks tests as slow running", append=True
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests", append=True
    )