"""
Data storage utilities for Blokus RL AI system

This module provides unified storage interfaces for training data, model checkpoints,
and game records using Parquet, SQLite, and PyTorch formats as specified in the research.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    PYARROW_AVAILABLE = True
except ImportError:
    PYARROW_AVAILABLE = False

from .base import NeuralNetworkInterface, StorageInterface
from .exceptions import (
    DataCorruptionError,
    DependencyError,
    FileFormatError,
    StorageError,
)
from .types import BoardArray, PolicyArray

logger = logging.getLogger(__name__)


# ============================================================================
# Data Structures
# ============================================================================


@dataclass
class TrainingSample:
    """Training data sample with metadata."""

    state_hash: str  # Hash of game state for deduplication
    state: BoardArray  # Game state tensor
    policy: PolicyArray  # Target policy
    value: float  # Target value
    game_id: str  # Unique game identifier
    move_number: int  # Move number in game
    player: int  # Player who made the move
    timestamp: datetime  # When sample was generated
    model_version: str | None = None  # Model version used for generation
    mcts_visits: int | None = None  # Number of MCTS visits for this move

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "state_hash": self.state_hash,
            "state_bytes": self.state.tobytes(),
            "policy_bytes": self.policy.tobytes(),
            "value": self.value,
            "game_id": self.game_id,
            "move_number": self.move_number,
            "player": self.player,
            "timestamp": self.timestamp.isoformat(),
            "model_version": self.model_version,
            "mcts_visits": self.mcts_visits,
            "state_shape": self.state.shape,
            "policy_shape": self.policy.shape,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingSample:
        """Create from dictionary."""
        try:
            state = np.frombuffer(data["state_bytes"], dtype=np.float32)
            state = state.reshape(data["state_shape"])

            policy = np.frombuffer(data["policy_bytes"], dtype=np.float32)
            policy = policy.reshape(data["policy_shape"])

            return cls(
                state_hash=data["state_hash"],
                state=state,
                policy=policy,
                value=data["value"],
                game_id=data["game_id"],
                move_number=data["move_number"],
                player=data["player"],
                timestamp=datetime.fromisoformat(data["timestamp"]),
                model_version=data.get("model_version"),
                mcts_visits=data.get("mcts_visits"),
            )
        except Exception as e:
            raise DataCorruptionError(f"Failed to reconstruct TrainingSample: {e}")


@dataclass
class GameRecord:
    """Complete game record with metadata."""

    game_id: str
    start_time: datetime
    end_time: datetime
    players: list[int]  # Player types/IDs
    final_scores: list[int]
    winner: int | None  # Winning player ID
    num_moves: int
    final_state: BoardArray
    move_history: list[dict[str, Any]]  # List of moves with metadata
    model_versions: list[str]  # Models used by each player
    training_samples: list[str]  # IDs of training samples generated
    metadata: dict[str, Any]  # Additional game metadata

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "game_id": self.game_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "players": self.players,
            "final_scores": self.final_scores,
            "winner": self.winner,
            "num_moves": self.num_moves,
            "final_state_bytes": self.final_state.tobytes(),
            "final_state_shape": self.final_state.shape,
            "move_history": json.dumps(self.move_history),
            "model_versions": self.model_versions,
            "training_samples": self.training_samples,
            "metadata": json.dumps(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameRecord:
        """Create from dictionary."""
        try:
            final_state = np.frombuffer(data["final_state_bytes"], dtype=np.float32)
            final_state = final_state.reshape(data["final_state_shape"])

            return cls(
                game_id=data["game_id"],
                start_time=datetime.fromisoformat(data["start_time"]),
                end_time=datetime.fromisoformat(data["end_time"]),
                players=data["players"],
                final_scores=data["final_scores"],
                winner=data.get("winner"),
                num_moves=data["num_moves"],
                final_state=final_state,
                move_history=json.loads(data["move_history"]),
                model_versions=data["model_versions"],
                training_samples=data["training_samples"],
                metadata=json.loads(data["metadata"]),
            )
        except Exception as e:
            raise DataCorruptionError(f"Failed to reconstruct GameRecord: {e}")


@dataclass
class ModelCheckpoint:
    """Model checkpoint with metadata."""

    model_path: str
    model_info: dict[str, Any]
    training_step: int
    training_loss: float
    validation_loss: float | None
    performance_metrics: dict[str, float]
    timestamp: datetime
    model_version: str
    training_config: dict[str, Any]
    data_hash: str | None = None  # Hash of training data used

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            "model_path": self.model_path,
            "model_info": json.dumps(self.model_info),
            "training_step": self.training_step,
            "training_loss": self.training_loss,
            "validation_loss": self.validation_loss,
            "performance_metrics": json.dumps(self.performance_metrics),
            "timestamp": self.timestamp.isoformat(),
            "model_version": self.model_version,
            "training_config": json.dumps(self.training_config),
            "data_hash": self.data_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCheckpoint:
        """Create from dictionary."""
        return cls(
            model_path=data["model_path"],
            model_info=json.loads(data["model_info"]),
            training_step=data["training_step"],
            training_loss=data["training_loss"],
            validation_loss=data.get("validation_loss"),
            performance_metrics=json.loads(data["performance_metrics"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            model_version=data["model_version"],
            training_config=json.loads(data["training_config"]),
            data_hash=data.get("data_hash"),
        )


# ============================================================================
# Training Data Storage (Parquet)
# ============================================================================


class ParquetTrainingDataStorage:
    """Training data storage using Parquet format with LZ4 compression."""

    def __init__(self, base_dir: str | Path):
        """Initialize Parquet storage.

        Args:
            base_dir: Base directory for storage
        """
        if not PYARROW_AVAILABLE:
            raise DependencyError("pyarrow", "PyArrow is required for Parquet storage")

        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.training_dir = self.base_dir / "training_data"
        self.training_dir.mkdir(exist_ok=True)

    def save_samples(
        self, samples: list[TrainingSample], filename: str | None = None
    ) -> str:
        """Save training samples to Parquet file.

        Args:
            samples: List of training samples
            filename: Optional filename (auto-generated if not provided)

        Returns:
            Path to saved file
        """
        if not samples:
            raise StorageError("No samples to save")

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"training_samples_{timestamp}.parquet"

        filepath = self.training_dir / filename

        try:
            # Convert samples to DataFrame
            sample_dicts = [sample.to_dict() for sample in samples]
            df = pd.DataFrame(sample_dicts)

            # Save to Parquet with LZ4 compression
            df.to_parquet(filepath, compression="lz4", index=False)

            logger.info(f"Saved {len(samples)} training samples to {filepath}")
            return str(filepath)

        except Exception as e:
            raise StorageError(f"Failed to save training samples to {filepath}: {e}")

    def load_samples(
        self, filepath: str | Path, limit: int | None = None
    ) -> list[TrainingSample]:
        """Load training samples from Parquet file.

        Args:
            filepath: Path to Parquet file
            limit: Optional limit on number of samples to load

        Returns:
            List of training samples
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileFormatError(f"Training data file not found: {filepath}")

        try:
            df = pd.read_parquet(filepath)

            if limit:
                df = df.head(limit)

            samples = [
                TrainingSample.from_dict(row.to_dict()) for _, row in df.iterrows()
            ]

            logger.info(f"Loaded {len(samples)} training samples from {filepath}")
            return samples

        except Exception as e:
            raise FileFormatError(
                f"Failed to load training samples from {filepath}: {e}"
            )

    def append_samples(self, samples: list[TrainingSample], filename: str) -> None:
        """Append samples to existing Parquet file.

        Args:
            samples: Samples to append
            filename: Existing filename
        """
        filepath = self.training_dir / filename

        if filepath.exists():
            # Load existing samples
            existing_samples = self.load_samples(filepath)
            samples = existing_samples + samples

        self.save_samples(samples, filename)

    def get_sample_count(self, filepath: str | Path) -> int:
        """Get number of samples in file without loading all data."""
        try:
            df = pd.read_parquet(filepath, columns=["state_hash"])
            return len(df)
        except Exception as e:
            raise FileFormatError(f"Failed to count samples in {filepath}: {e}")

    def list_training_files(self) -> list[Path]:
        """List all training data files."""
        return list(self.training_dir.glob("*.parquet"))


# ============================================================================
# Model Checkpoint Storage (PyTorch + SQLite metadata)
# ============================================================================


class ModelCheckpointStorage:
    """Model checkpoint storage using PyTorch format and SQLite metadata."""

    def __init__(self, base_dir: str | Path):
        """Initialize checkpoint storage.

        Args:
            base_dir: Base directory for storage
        """
        if not TORCH_AVAILABLE:
            raise DependencyError(
                "torch", "PyTorch is required for model checkpoint storage"
            )

        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.base_dir / "models"
        self.models_dir.mkdir(exist_ok=True)
        self.metadata_db = self.base_dir / "checkpoints.db"

        self._init_metadata_db()

    def _init_metadata_db(self) -> None:
        """Initialize SQLite database for checkpoint metadata."""
        try:
            with sqlite3.connect(self.metadata_db) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        model_version TEXT UNIQUE NOT NULL,
                        model_path TEXT NOT NULL,
                        training_step INTEGER NOT NULL,
                        training_loss REAL NOT NULL,
                        validation_loss REAL,
                        performance_metrics TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        training_config TEXT NOT NULL,
                        data_hash TEXT,
                        model_info TEXT NOT NULL
                    )
                """
                )
                conn.commit()
        except Exception as e:
            raise StorageError(f"Failed to initialize metadata database: {e}")

    def save_checkpoint(self, model: nn.Module, checkpoint: ModelCheckpoint) -> str:
        """Save model checkpoint with metadata.

        Args:
            model: PyTorch model to save
            checkpoint: Checkpoint metadata

        Returns:
            Path to saved model file
        """
        try:
            # Save PyTorch model
            model_filename = f"{checkpoint.model_version}.pth"
            model_path = self.models_dir / model_filename

            # Save model state dict and additional info
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_info": checkpoint.model_info,
                    "training_step": checkpoint.training_step,
                    "timestamp": checkpoint.timestamp.isoformat(),
                },
                model_path,
            )

            # Save metadata to SQLite
            with sqlite3.connect(self.metadata_db) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints
                    (model_version, model_path, training_step, training_loss, validation_loss,
                     performance_metrics, timestamp, training_config, data_hash, model_info)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        checkpoint.model_version,
                        str(model_path),
                        checkpoint.training_step,
                        checkpoint.training_loss,
                        checkpoint.validation_loss,
                        json.dumps(checkpoint.performance_metrics),
                        checkpoint.timestamp.isoformat(),
                        json.dumps(checkpoint.training_config),
                        checkpoint.data_hash,
                        json.dumps(checkpoint.model_info),
                    ),
                )
                conn.commit()

            logger.info(
                f"Saved model checkpoint {checkpoint.model_version} to {model_path}"
            )
            return str(model_path)

        except Exception as e:
            raise StorageError(
                f"Failed to save checkpoint {checkpoint.model_version}: {e}"
            )

    def load_checkpoint(self, model_version: str) -> tuple[nn.Module, ModelCheckpoint]:
        """Load model checkpoint.

        Args:
            model_version: Version identifier of model to load

        Returns:
            Tuple of (model, checkpoint metadata)
        """
        try:
            # Get metadata from SQLite
            with sqlite3.connect(self.metadata_db) as conn:
                cursor = conn.execute(
                    """
                    SELECT model_path, training_step, training_loss, validation_loss,
                           performance_metrics, timestamp, training_config, data_hash, model_info
                    FROM checkpoints WHERE model_version = ?
                """,
                    (model_version,),
                )
                row = cursor.fetchone()

                if row is None:
                    raise FileFormatError(
                        f"Checkpoint {model_version} not found in metadata database"
                    )

                (
                    model_path,
                    training_step,
                    training_loss,
                    validation_loss,
                    performance_metrics,
                    timestamp,
                    training_config,
                    data_hash,
                    model_info,
                ) = row

                # Load PyTorch model
                checkpoint_data = torch.load(model_path, map_location="cpu")

                # Create checkpoint metadata
                checkpoint = ModelCheckpoint(
                    model_path=model_path,
                    model_info=json.loads(model_info),
                    training_step=training_step,
                    training_loss=training_loss,
                    validation_loss=validation_loss,
                    performance_metrics=json.loads(performance_metrics),
                    timestamp=datetime.fromisoformat(timestamp),
                    model_version=model_version,
                    training_config=json.loads(training_config),
                    data_hash=data_hash,
                )

                # Note: We can't reconstruct the model architecture here,
                # so we return the state dict which should be loaded into the correct model
                logger.info(f"Loaded checkpoint {model_version} from {model_path}")
                return checkpoint_data["model_state_dict"], checkpoint

        except Exception as e:
            raise StorageError(f"Failed to load checkpoint {model_version}: {e}")

    def list_checkpoints(self) -> list[ModelCheckpoint]:
        """List all available checkpoints."""
        try:
            with sqlite3.connect(self.metadata_db) as conn:
                cursor = conn.execute(
                    """
                    SELECT model_version, model_path, training_step, training_loss, validation_loss,
                           performance_metrics, timestamp, training_config, data_hash, model_info
                    FROM checkpoints ORDER BY training_step DESC
                """
                )

                checkpoints = []
                for row in cursor.fetchall():
                    (
                        model_version,
                        model_path,
                        training_step,
                        training_loss,
                        validation_loss,
                        performance_metrics,
                        timestamp,
                        training_config,
                        data_hash,
                        model_info,
                    ) = row

                    checkpoints.append(
                        ModelCheckpoint(
                            model_path=model_path,
                            model_info=json.loads(model_info),
                            training_step=training_step,
                            training_loss=training_loss,
                            validation_loss=validation_loss,
                            performance_metrics=json.loads(performance_metrics),
                            timestamp=datetime.fromisoformat(timestamp),
                            model_version=model_version,
                            training_config=json.loads(training_config),
                            data_hash=data_hash,
                        )
                    )

                return checkpoints

        except Exception as e:
            raise StorageError(f"Failed to list checkpoints: {e}")

    def get_latest_checkpoint(self) -> ModelCheckpoint | None:
        """Get the most recent checkpoint."""
        checkpoints = self.list_checkpoints()
        return checkpoints[0] if checkpoints else None

    def delete_checkpoint(self, model_version: str) -> None:
        """Delete a checkpoint."""
        try:
            # Get metadata
            with sqlite3.connect(self.metadata_db) as conn:
                cursor = conn.execute(
                    "SELECT model_path FROM checkpoints WHERE model_version = ?",
                    (model_version,),
                )
                row = cursor.fetchone()

                if row is None:
                    raise FileFormatError(f"Checkpoint {model_version} not found")

                model_path = Path(row[0])

            # Delete model file
            if model_path.exists():
                model_path.unlink()

            # Delete metadata
            with sqlite3.connect(self.metadata_db) as conn:
                conn.execute(
                    "DELETE FROM checkpoints WHERE model_version = ?", (model_version,)
                )
                conn.commit()

            logger.info(f"Deleted checkpoint {model_version}")

        except Exception as e:
            raise StorageError(f"Failed to delete checkpoint {model_version}: {e}")


# ============================================================================
# Game Records Storage (SQLite)
# ============================================================================


class GameRecordsStorage:
    """Game records storage using SQLite database."""

    def __init__(self, base_dir: str | Path):
        """Initialize game records storage.

        Args:
            base_dir: Base directory for storage
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "game_records.db"

        self._init_database()

    def _init_database(self) -> None:
        """Initialize SQLite database for game records."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS game_records (
                        game_id TEXT PRIMARY KEY,
                        start_time TEXT NOT NULL,
                        end_time TEXT NOT NULL,
                        players TEXT NOT NULL,
                        final_scores TEXT NOT NULL,
                        winner INTEGER,
                        num_moves INTEGER NOT NULL,
                        final_state_bytes BLOB NOT NULL,
                        final_state_shape TEXT NOT NULL,
                        move_history TEXT NOT NULL,
                        model_versions TEXT NOT NULL,
                        training_samples TEXT NOT NULL,
                        metadata TEXT NOT NULL
                    )
                """
                )

                # Create indexes for common queries
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_start_time ON game_records(start_time)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_num_moves ON game_records(num_moves)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_winner ON game_records(winner)"
                )

                conn.commit()
        except Exception as e:
            raise StorageError(f"Failed to initialize game records database: {e}")

    def save_game_record(self, record: GameRecord) -> None:
        """Save game record to database.

        Args:
            record: Game record to save
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO game_records
                    (game_id, start_time, end_time, players, final_scores, winner, num_moves,
                     final_state_bytes, final_state_shape, move_history, model_versions,
                     training_samples, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        record.game_id,
                        record.start_time.isoformat(),
                        record.end_time.isoformat(),
                        json.dumps(record.players),
                        json.dumps(record.final_scores),
                        record.winner,
                        record.num_moves,
                        record.final_state.tobytes(),
                        json.dumps(record.final_state.shape),
                        json.dumps(record.move_history),
                        json.dumps(record.model_versions),
                        json.dumps(record.training_samples),
                        json.dumps(record.metadata),
                    ),
                )
                conn.commit()

            logger.info(f"Saved game record {record.game_id}")

        except Exception as e:
            raise StorageError(f"Failed to save game record {record.game_id}: {e}")

    def load_game_record(self, game_id: str) -> GameRecord:
        """Load game record by ID.

        Args:
            game_id: Game identifier

        Returns:
            Game record
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT start_time, end_time, players, final_scores, winner, num_moves,
                           final_state_bytes, final_state_shape, move_history, model_versions,
                           training_samples, metadata
                    FROM game_records WHERE game_id = ?
                """,
                    (game_id,),
                )
                row = cursor.fetchone()

                if row is None:
                    raise FileFormatError(f"Game record {game_id} not found")

                final_state = np.frombuffer(row[6], dtype=np.float32)
                final_state = final_state.reshape(json.loads(row[7]))

                record = GameRecord(
                    game_id=game_id,
                    start_time=datetime.fromisoformat(row[0]),
                    end_time=datetime.fromisoformat(row[1]),
                    players=json.loads(row[2]),
                    final_scores=json.loads(row[3]),
                    winner=row[4],
                    num_moves=row[5],
                    final_state=final_state,
                    move_history=json.loads(row[8]),
                    model_versions=json.loads(row[9]),
                    training_samples=json.loads(row[10]),
                    metadata=json.loads(row[11]),
                )

                logger.info(f"Loaded game record {game_id}")
                return record

        except Exception as e:
            raise StorageError(f"Failed to load game record {game_id}: {e}")

    def list_game_records(
        self,
        limit: int | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[GameRecord]:
        """List game records with optional filtering.

        Args:
            limit: Optional limit on number of records
            start_time: Optional start time filter
            end_time: Optional end time filter

        Returns:
            List of game records
        """
        try:
            query = "SELECT game_id FROM game_records WHERE 1=1"
            params = []

            if start_time:
                query += " AND start_time >= ?"
                params.append(start_time.isoformat())

            if end_time:
                query += " AND end_time <= ?"
                params.append(end_time.isoformat())

            query += " ORDER BY start_time DESC"

            if limit:
                query += " LIMIT ?"
                params.append(limit)

            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(query, params)
                game_ids = [row[0] for row in cursor.fetchall()]

            records = [self.load_game_record(game_id) for game_id in game_ids]
            return records

        except Exception as e:
            raise StorageError(f"Failed to list game records: {e}")

    def get_game_statistics(self) -> dict[str, Any]:
        """Get statistics about stored games."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("SELECT COUNT(*) FROM game_records")
                total_games = cursor.fetchone()[0]

                cursor = conn.execute(
                    "SELECT AVG(num_moves), MIN(num_moves), MAX(num_moves) FROM game_records"
                )
                avg_moves, min_moves, max_moves = cursor.fetchone()

                cursor = conn.execute(
                    "SELECT winner, COUNT(*) FROM game_records WHERE winner IS NOT NULL GROUP BY winner"
                )
                wins_by_player = dict(cursor.fetchall())

                cursor = conn.execute(
                    "SELECT MIN(start_time), MAX(start_time) FROM game_records"
                )
                first_game, last_game = cursor.fetchone()

                return {
                    "total_games": total_games,
                    "average_moves_per_game": avg_moves,
                    "shortest_game": min_moves,
                    "longest_game": max_moves,
                    "wins_by_player": wins_by_player,
                    "first_game": first_game,
                    "last_game": last_game,
                }

        except Exception as e:
            raise StorageError(f"Failed to get game statistics: {e}")


# ============================================================================
# Unified Storage Manager
# ============================================================================


class UnifiedStorage(StorageInterface):
    """Unified storage manager combining all storage types."""

    def __init__(self, base_dir: str | Path = "data"):
        """Initialize unified storage.

        Args:
            base_dir: Base directory for all storage
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Initialize storage components
        self.training_storage = ParquetTrainingDataStorage(self.base_dir)
        self.checkpoint_storage = ModelCheckpointStorage(self.base_dir)
        self.game_records_storage = GameRecordsStorage(self.base_dir)

        logger.info(f"Initialized unified storage at {self.base_dir}")

    # Training data methods
    def save_training_data(
        self, data: list[tuple[BoardArray, PolicyArray, float]], filepath: str
    ) -> None:
        """Save training data to file."""
        samples = []
        for i, (state, policy, value) in enumerate(data):
            sample = TrainingSample(
                state_hash=hash(state.tobytes()),
                state=state,
                policy=policy,
                value=value,
                game_id=f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                move_number=i,
                player=0,  # Would need to be determined from context
                timestamp=datetime.now(),
            )
            samples.append(sample)

        self.training_storage.save_samples(samples, Path(filepath).name)

    def load_training_data(
        self, filepath: str
    ) -> list[tuple[BoardArray, PolicyArray, float]]:
        """Load training data from file."""
        samples = self.training_storage.load_samples(filepath)
        return [(sample.state, sample.policy, sample.value) for sample in samples]

    # Model checkpoint methods
    def save_model_checkpoint(
        self, model: NeuralNetworkInterface, metrics: dict[str, Any], filepath: str
    ) -> None:
        """Save model checkpoint with metadata."""
        if not TORCH_AVAILABLE:
            raise DependencyError(
                "torch", "PyTorch is required for model checkpointing"
            )

        # This would need to be adapted based on the actual neural network implementation
        checkpoint = ModelCheckpoint(
            model_path=filepath,
            model_info=(
                model.get_model_info() if hasattr(model, "get_model_info") else {}
            ),
            training_step=metrics.get("training_step", 0),
            training_loss=metrics.get("training_loss", 0.0),
            validation_loss=metrics.get("validation_loss"),
            performance_metrics=metrics.get("performance_metrics", {}),
            timestamp=datetime.now(),
            model_version=metrics.get("model_version", "unknown"),
            training_config=metrics.get("training_config", {}),
        )

        # Note: This would need the actual PyTorch model
        # self.checkpoint_storage.save_checkpoint(model, checkpoint)

    def load_model_checkpoint(
        self, filepath: str
    ) -> tuple[NeuralNetworkInterface, dict[str, Any]]:
        """Load model checkpoint with metadata."""
        if not TORCH_AVAILABLE:
            raise DependencyError(
                "torch", "PyTorch is required for model checkpointing"
            )

        # This would need to be adapted based on the actual neural network implementation
        raise NotImplementedError(
            "Model checkpoint loading requires concrete neural network implementation"
        )

    # Game records methods
    def save_game_records(self, games: list[dict[str, Any]], filepath: str) -> None:
        """Save game records to file."""
        for game_data in games:
            # Convert dict to GameRecord if needed
            if isinstance(game_data, dict):
                # This would need proper conversion based on the actual data structure
                pass
            elif isinstance(game_data, GameRecord):
                self.game_records_storage.save_game_record(game_data)

    def load_game_records(self, filepath: str) -> list[dict[str, Any]]:
        """Load game records from file."""
        # filepath here would be game_id for the database
        record = self.game_records_storage.load_game_record(filepath)
        return [record.to_dict()]

    def get_storage_info(self) -> dict[str, Any]:
        """Get information about storage usage."""
        return {
            "base_dir": str(self.base_dir),
            "training_files": len(self.training_storage.list_training_files()),
            "checkpoints": len(self.checkpoint_storage.list_checkpoints()),
            "game_stats": self.game_records_storage.get_game_statistics(),
        }


# Export public API
__all__ = [
    # Data structures
    "TrainingSample",
    "GameRecord",
    "ModelCheckpoint",
    # Storage classes
    "ParquetTrainingDataStorage",
    "ModelCheckpointStorage",
    "GameRecordsStorage",
    "UnifiedStorage",
    # Utility functions
]
