"""
Configuration management system for Blokus RL AI

This module provides centralized configuration management with support for YAML files,
environment variables, and command-line arguments.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .exceptions import ConfigurationError

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class MCTSConfig:
    """Configuration for Monte Carlo Tree Search."""

    num_simulations: int = 1000
    exploration_constant: float = 1.414
    time_limit_seconds: float | None = None
    temperature: float = 1.0
    temperature_decay: float = 0.99
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    max_depth: int = 100


@dataclass
class NeuralNetworkConfig:
    """Configuration for neural network architecture."""

    model_type: str = "resnet"  # resnet, transformer, etc.
    hidden_dim: int = 256
    num_res_blocks: int = 8
    num_channels: int = 256
    policy_head_size: int = 67201  # Action space size
    value_head_size: int = 1
    dropout_rate: float = 0.3
    use_batch_norm: bool = True
    activation: str = "relu"


@dataclass
class TrainingConfig:
    """Configuration for training parameters."""

    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    num_epochs: int = 100
    checkpoint_interval: int = 10
    validation_interval: int = 5
    buffer_size: int = 100000
    min_buffer_size: int = 1000
    max_training_steps: int = 1000000
    learning_rate_schedule: str = "cosine"  # cosine, step, exponential
    warmup_steps: int = 1000
    gradient_clip_value: float = 1.0


@dataclass
class SelfPlayConfig:
    """Configuration for self-play games."""

    num_games_per_iteration: int = 100
    max_game_length: int = 400  # Maximum moves per game
    temperature_threshold: int = 30  # Moves before temperature starts to decay
    render_games: bool = False
    save_games: bool = True
    parallel_games: int = 4
    seed: int | None = None


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""

    num_evaluation_games: int = 100
    evaluation_opponents: list[str] = field(
        default_factory=lambda: ["random", "greedy"]
    )
    win_rate_threshold: float = 0.55
    mcts_simulations: int = 500
    use_tournament_mode: bool = False
    save_evaluation_results: bool = True


@dataclass
class LoggingConfig:
    """Configuration for logging and monitoring."""

    experiment_name: str = "blokus_alphazero"
    log_level: str = "INFO"
    log_dir: str = "logs"
    enable_mlflow: bool = True
    enable_tensorboard: bool = True
    log_interval: int = 10
    save_model_checkpoints: bool = True
    checkpoint_dir: str = "checkpoints"


@dataclass
class SystemConfig:
    """System-level configuration."""

    device: str = "auto"  # auto, cpu, cuda, mps
    num_workers: int = 4
    pin_memory: bool = True
    mixed_precision: bool = True
    deterministic: bool = False
    random_seed: int | None = None


@dataclass
class BlokusConfig:
    """Main configuration class for Blokus RL AI."""

    # Sub-configurations
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    neural_network: NeuralNetworkConfig = field(default_factory=NeuralNetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    # Game-specific settings
    board_size: int = 20
    num_players: int = 4
    pieces_per_player: int = 21
    action_space_size: int = 67201

    # Paths
    data_dir: str = "data"
    model_dir: str = "models"
    results_dir: str = "results"


class ConfigManager:
    """Manages configuration loading, validation, and access."""

    def __init__(self, config_file: str | Path | None = None):
        """Initialize configuration manager.

        Args:
            config_file: Path to YAML configuration file
        """
        self.config_file = Path(config_file) if config_file else None
        self._config: BlokusConfig | None = None
        self._env_prefix = "BLOKUS_"

    def load_config(self, config_file: str | Path | None = None) -> BlokusConfig:
        """Load configuration from file and environment variables.

        Args:
            config_file: Optional path to configuration file

        Returns:
            Loaded configuration
        """
        if config_file:
            self.config_file = Path(config_file)

        # Start with default configuration
        config_dict = {}

        # Load from YAML file if provided
        if self.config_file and self.config_file.exists():
            try:
                with open(self.config_file) as f:
                    file_config = yaml.safe_load(f) or {}
                config_dict.update(file_config)
                logger.info(f"Loaded configuration from {self.config_file}")
            except Exception as e:
                raise ConfigurationError(
                    f"Failed to load config file {self.config_file}: {e}",
                    config_file=str(self.config_file),
                )

        # Override with environment variables
        env_config = self._load_from_env()
        self._deep_update(config_dict, env_config)

        # Create configuration object
        try:
            self._config = self._dict_to_config(config_dict)
            self._validate_config(self._config)
            logger.info("Configuration loaded and validated successfully")
            return self._config
        except Exception as e:
            raise ConfigurationError(f"Failed to create configuration: {e}")

    def get_config(self) -> BlokusConfig:
        """Get current configuration.

        Returns:
            Current configuration object

        Raises:
            ConfigurationError: If configuration hasn't been loaded
        """
        if self._config is None:
            raise ConfigurationError(
                "Configuration not loaded. Call load_config() first."
            )
        return self._config

    def save_config(self, output_file: str | Path) -> None:
        """Save current configuration to YAML file.

        Args:
            output_file: Path to save configuration
        """
        if self._config is None:
            raise ConfigurationError("No configuration to save")

        config_dict = self._config_to_dict(self._config)
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(output_path, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {output_path}")
        except Exception as e:
            raise ConfigurationError(
                f"Failed to save config to {output_path}: {e}",
                config_file=str(output_path),
            )

    def _load_from_env(self) -> dict[str, Any]:
        """Load configuration from environment variables.

        Returns:
            Dictionary with configuration from environment variables
        """
        env_config = {}

        # Map environment variables to configuration keys
        env_mappings = {
            f"{self._env_prefix}MCTS_SIMULATIONS": ("mcts", "num_simulations"),
            f"{self._env_prefix}MCTS_EXPLORATION": ("mcts", "exploration_constant"),
            f"{self._env_prefix}NN_HIDDEN_DIM": ("neural_network", "hidden_dim"),
            f"{self._env_prefix}NN_BLOCKS": ("neural_network", "num_res_blocks"),
            f"{self._env_prefix}TRAIN_BATCH_SIZE": ("training", "batch_size"),
            f"{self._env_prefix}TRAIN_LR": ("training", "learning_rate"),
            f"{self._env_prefix}SELF_PLAY_GAMES": (
                "self_play",
                "num_games_per_iteration",
            ),
            f"{self._env_prefix}DEVICE": ("system", "device"),
            f"{self._env_prefix}LOG_LEVEL": ("logging", "log_level"),
            f"{self._env_prefix}EXPERIMENT_NAME": ("logging", "experiment_name"),
        }

        for env_var, (section, key) in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                if section not in env_config:
                    env_config[section] = {}
                env_config[section][key] = self._convert_env_value(value)

        return env_config

    def _convert_env_value(self, value: str) -> str | int | float | bool:
        """Convert environment variable string to appropriate type.

        Args:
            value: String value from environment

        Returns:
            Converted value
        """
        # Try boolean conversion
        if value.lower() in ("true", "false"):
            return value.lower() == "true"

        # Try integer conversion
        try:
            return int(value)
        except ValueError:
            pass

        # Try float conversion
        try:
            return float(value)
        except ValueError:
            pass

        # Return as string
        return value

    def _dict_to_config(self, config_dict: dict[str, Any]) -> BlokusConfig:
        """Convert dictionary to configuration object.

        Args:
            config_dict: Configuration dictionary

        Returns:
            Configuration object
        """
        # Extract sub-configurations
        mcts_dict = config_dict.get("mcts", {})
        nn_dict = config_dict.get("neural_network", {})
        training_dict = config_dict.get("training", {})
        self_play_dict = config_dict.get("self_play", {})
        evaluation_dict = config_dict.get("evaluation", {})
        logging_dict = config_dict.get("logging", {})
        system_dict = config_dict.get("system", {})

        return BlokusConfig(
            mcts=MCTSConfig(**mcts_dict),
            neural_network=NeuralNetworkConfig(**nn_dict),
            training=TrainingConfig(**training_dict),
            self_play=SelfPlayConfig(**self_play_dict),
            evaluation=EvaluationConfig(**evaluation_dict),
            logging=LoggingConfig(**logging_dict),
            system=SystemConfig(**system_dict),
            board_size=config_dict.get("board_size", 20),
            num_players=config_dict.get("num_players", 4),
            pieces_per_player=config_dict.get("pieces_per_player", 21),
            action_space_size=config_dict.get("action_space_size", 67201),
            data_dir=config_dict.get("data_dir", "data"),
            model_dir=config_dict.get("model_dir", "models"),
            results_dir=config_dict.get("results_dir", "results"),
        )

    def _config_to_dict(self, config: BlokusConfig) -> dict[str, Any]:
        """Convert configuration object to dictionary.

        Args:
            config: Configuration object

        Returns:
            Configuration dictionary
        """
        return {
            "mcts": config.mcts.__dict__,
            "neural_network": config.neural_network.__dict__,
            "training": config.training.__dict__,
            "self_play": config.self_play.__dict__,
            "evaluation": config.evaluation.__dict__,
            "logging": config.logging.__dict__,
            "system": config.system.__dict__,
            "board_size": config.board_size,
            "num_players": config.num_players,
            "pieces_per_player": config.pieces_per_player,
            "action_space_size": config.action_space_size,
            "data_dir": config.data_dir,
            "model_dir": config.model_dir,
            "results_dir": config.results_dir,
        }

    def _deep_update(
        self, base_dict: dict[str, Any], update_dict: dict[str, Any]
    ) -> None:
        """Deep update dictionary in place.

        Args:
            base_dict: Dictionary to update (modified in place)
            update_dict: Dictionary with updates
        """
        for key, value in update_dict.items():
            if (
                key in base_dict
                and isinstance(base_dict[key], dict)
                and isinstance(value, dict)
            ):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    def _validate_config(self, config: BlokusConfig) -> None:
        """Validate configuration values.

        Args:
            config: Configuration to validate

        Raises:
            ConfigurationError: If configuration is invalid
        """
        errors = []

        # Validate MCTS configuration
        if config.mcts.num_simulations <= 0:
            errors.append("mcts.num_simulations must be positive")
        if config.mcts.exploration_constant <= 0:
            errors.append("mcts.exploration_constant must be positive")
        if config.mcts.temperature < 0:
            errors.append("mcts.temperature must be non-negative")

        # Validate neural network configuration
        if config.neural_network.hidden_dim <= 0:
            errors.append("neural_network.hidden_dim must be positive")
        if config.neural_network.num_res_blocks <= 0:
            errors.append("neural_network.num_res_blocks must be positive")
        if config.neural_network.policy_head_size <= 0:
            errors.append("neural_network.policy_head_size must be positive")

        # Validate training configuration
        if config.training.batch_size <= 0:
            errors.append("training.batch_size must be positive")
        if config.training.learning_rate <= 0:
            errors.append("training.learning_rate must be positive")
        if config.training.buffer_size <= 0:
            errors.append("training.buffer_size must be positive")

        # Validate system configuration
        valid_devices = ["auto", "cpu", "cuda", "mps"]
        if config.system.device not in valid_devices:
            errors.append(f"system.device must be one of {valid_devices}")

        # Validate game configuration
        if config.board_size <= 0:
            errors.append("board_size must be positive")
        if config.num_players <= 0:
            errors.append("num_players must be positive")
        if config.pieces_per_player <= 0:
            errors.append("pieces_per_player must be positive")

        if errors:
            raise ConfigurationError(
                "Configuration validation failed: " + "; ".join(errors),
                details={"validation_errors": errors},
            )


# Global configuration manager instance
_config_manager: ConfigManager | None = None


def get_config_manager(config_file: str | Path | None = None) -> ConfigManager:
    """Get or create the global configuration manager.

    Args:
        config_file: Optional configuration file path

    Returns:
        Configuration manager instance
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_file)
    return _config_manager


def load_config(config_file: str | Path | None = None) -> BlokusConfig:
    """Load configuration from file and environment variables.

    Args:
        config_file: Optional path to configuration file

    Returns:
        Loaded configuration
    """
    manager = get_config_manager(config_file)
    return manager.load_config()


def get_config() -> BlokusConfig:
    """Get current global configuration.

    Returns:
        Current configuration object

    Raises:
        ConfigurationError: If configuration hasn't been loaded
    """
    manager = get_config_manager()
    return manager.get_config()


def save_config(output_file: str | Path) -> None:
    """Save current global configuration to file.

    Args:
        output_file: Path to save configuration
    """
    manager = get_config_manager()
    manager.save_config(output_file)


# Export public API
__all__ = [
    # Configuration classes
    "BlokusConfig",
    "MCTSConfig",
    "NeuralNetworkConfig",
    "TrainingConfig",
    "SelfPlayConfig",
    "EvaluationConfig",
    "LoggingConfig",
    "SystemConfig",
    # Configuration manager
    "ConfigManager",
    # Utility functions
    "get_config_manager",
    "load_config",
    "get_config",
    "save_config",
]
