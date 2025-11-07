"""
Logging infrastructure for Blokus RL AI
Supports both MLflow and TensorBoard logging
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch

try:
    import tensorboard

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class BlokusLogger:
    """
    Centralized logging system for Blokus RL AI
    Integrates MLflow and TensorBoard for comprehensive experiment tracking
    """

    def __init__(
        self,
        experiment_name: str = "blokus_alphazero",
        logging_dir: str = "logs",
        enable_mlflow: bool = True,
        enable_tensorboard: bool = True,
    ):
        """
        Initialize the logging system

        Args:
            experiment_name: Name for the MLflow experiment
            logging_dir: Base directory for log files
            enable_mlflow: Enable MLflow tracking
            enable_tensorboard: Enable TensorBoard logging
        """
        self.experiment_name = experiment_name
        self.logging_dir = Path(logging_dir)
        self.enable_mlflow = enable_mlflow
        self.enable_tensorboard = enable_tensorboard

        # Create logging directories
        self.logging_dir.mkdir(parents=True, exist_ok=True)
        (self.logging_dir / "training").mkdir(exist_ok=True)
        (self.logging_dir / "evaluation").mkdir(exist_ok=True)
        (self.logging_dir / "system").mkdir(exist_ok=True)

        # Setup Python logging
        self._setup_python_logging()

        # Setup MLflow
        if self.enable_mlflow:
            self._setup_mlflow()

        # Setup TensorBoard
        if self.enable_tensorboard:
            self._setup_tensorboard()

    def _setup_python_logging(self):
        """Configure Python logging with file and console handlers"""
        # Create formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

        # Setup root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # File handler for general logs
        file_handler = logging.FileHandler(
            self.logging_dir
            / "system"
            / f"blokus_{datetime.now().strftime('%Y%m%d')}.log"
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            # Set MLflow tracking URI
            mlflow.set_tracking_uri(f"file:{self.logging_dir / 'mlruns'}")

            # Create experiment if it doesn't exist
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            if experiment is None:
                mlflow.create_experiment(self.experiment_name)

            # Set experiment
            mlflow.set_experiment(self.experiment_name)

            # Log system info
            self._log_system_info()

            logging.info("MLflow tracking initialized successfully")

        except Exception as e:
            logging.error(f"Failed to setup MLflow: {e}")
            self.enable_mlflow = False

    def _setup_tensorboard(self):
        """Setup TensorBoard logging"""
        if not TENSORBOARD_AVAILABLE:
            logging.warning(
                "TensorBoard not available. Install with: pip install tensorboard"
            )
            self.enable_tensorboard = False
            return

        try:
            # Create TensorBoard log directory
            tb_dir = self.logging_dir / "tensorboard"
            tb_dir.mkdir(exist_ok=True)

            logging.info(f"TensorBoard logging directory: {tb_dir}")
            logging.info(
                "Start TensorBoard with: uv run tensorboard --logdir logs/tensorboard"
            )

        except Exception as e:
            logging.error(f"Failed to setup TensorBoard: {e}")
            self.enable_tensorboard = False

    def _log_system_info(self):
        """Log system information to MLflow"""
        import platform

        import torch

        if not self.enable_mlflow:
            return

        system_info = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }

        with mlflow.start_run(run_name="system_info") as run:
            for key, value in system_info.items():
                mlflow.log_param(key, value)

    def log_training_metrics(self, metrics: dict[str, Any], step: int | None = None):
        """Log training metrics"""
        if self.enable_mlflow:
            mlflow.log_metrics(metrics, step=step)

        # Also log to file
        self._log_to_file("training", metrics, step)

        # Log key metrics to console
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                logging.info(f"[TRAINING] {key}: {value:.4f}")

    def log_evaluation_metrics(self, metrics: dict[str, Any], model_version: str):
        """Log evaluation metrics"""
        if self.enable_mlflow:
            with mlflow.start_run(run_name=f"eval_{model_version}") as run:
                mlflow.log_params({"model_version": model_version})
                mlflow.log_metrics(metrics)

        # Also log to file
        self._log_to_file("evaluation", metrics, model_version)

        # Log key metrics to console
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                logging.info(f"[EVALUATION] {key}: {value:.4f}")

    def log_hyperparameters(self, params: dict[str, Any]):
        """Log hyperparameters"""
        if self.enable_mlflow:
            mlflow.log_params(params)

        # Also log to file
        self._log_to_file("system", params, "hyperparameters")

        logging.info("Hyperparameters logged")

    def _log_to_file(
        self, category: str, data: dict[str, Any], identifier: str | None = None
    ):
        """Log data to JSON file"""
        log_file = (
            self.logging_dir
            / category
            / f"{category}_{datetime.now().strftime('%Y%m%d')}.json"
        )

        try:
            # Load existing data if file exists
            if log_file.exists():
                with open(log_file) as f:
                    existing_data = json.load(f)
            else:
                existing_data = []

            # Add timestamp and identifier
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "identifier": identifier,
                "data": data,
            }
            existing_data.append(log_entry)

            # Write back to file
            with open(log_file, "w") as f:
                json.dump(existing_data, f, indent=2)

        except Exception as e:
            logging.error(f"Failed to log to file {log_file}: {e}")

    def create_run_context(
        self, run_name: str, params: dict[str, Any] | None = None
    ):
        """Create a new MLflow run context"""
        if not self.enable_mlflow:
            return None

        return mlflow.start_run(run_name=run_name, nested=True)

    def get_logger(self, name: str) -> logging.Logger:
        """Get a logger for a specific component"""
        return logging.getLogger(name)


# Global logger instance
_blokus_logger = None


def get_logger() -> BlokusLogger:
    """Get the global logger instance"""
    global _blokus_logger
    if _blokus_logger is None:
        _blokus_logger = BlokusLogger()
    return _blokus_logger


def setup_logging(
    experiment_name: str = "blokus_alphazero",
    logging_dir: str = "logs",
    enable_mlflow: bool = True,
    enable_tensorboard: bool = True,
) -> BlokusLogger:
    """
    Setup the logging system and return the logger instance

    Args:
        experiment_name: Name for the MLflow experiment
        logging_dir: Base directory for log files
        enable_mlflow: Enable MLflow tracking
        enable_tensorboard: Enable TensorBoard logging

    Returns:
        BlokusLogger instance
    """
    global _blokus_logger
    _blokus_logger = BlokusLogger(
        experiment_name=experiment_name,
        logging_dir=logging_dir,
        enable_mlflow=enable_mlflow,
        enable_tensorboard=enable_tensorboard,
    )
    return _blokus_logger
