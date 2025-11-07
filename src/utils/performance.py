"""
Performance monitoring and resource tracking utilities for Blokus RL AI

This module provides comprehensive performance monitoring including system resources,
training metrics, MCTS performance, and game statistics.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psutil

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from .exceptions import PerformanceError

logger = logging.getLogger(__name__)


# ============================================================================
# Performance Data Structures
# ============================================================================


@dataclass
class ResourceMetrics:
    """System resource utilization metrics."""

    timestamp: datetime
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    disk_usage_percent: float
    gpu_utilization: float | None = None
    gpu_memory_used_mb: float | None = None
    gpu_memory_total_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "memory_used_mb": self.memory_used_mb,
            "memory_available_mb": self.memory_available_mb,
            "disk_usage_percent": self.disk_usage_percent,
            "gpu_utilization": self.gpu_utilization,
            "gpu_memory_used_mb": self.gpu_memory_used_mb,
            "gpu_memory_total_mb": self.gpu_memory_total_mb,
        }


@dataclass
class TrainingMetrics:
    """Training performance metrics."""

    step: int
    epoch: int
    loss: float
    policy_loss: float
    value_loss: float
    learning_rate: float
    batch_time: float
    throughput_samples_per_sec: float
    model_size_mb: float | None = None
    gradient_norm: float | None = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "step": self.step,
            "epoch": self.epoch,
            "loss": self.loss,
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
            "learning_rate": self.learning_rate,
            "batch_time": self.batch_time,
            "throughput_samples_per_sec": self.throughput_samples_per_sec,
            "model_size_mb": self.model_size_mb,
            "gradient_norm": self.gradient_norm,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class MCTSMetrics:
    """MCTS performance metrics."""

    num_simulations: int
    search_time_seconds: float
    simulations_per_second: float
    tree_depth: float
    tree_size: int
    exploration_ratio: float
    best_action_confidence: float
    cache_hit_rate: float | None = None
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "num_simulations": self.num_simulations,
            "search_time_seconds": self.search_time_seconds,
            "simulations_per_second": self.simulations_per_second,
            "tree_depth": self.tree_depth,
            "tree_size": self.tree_size,
            "exploration_ratio": self.exploration_ratio,
            "best_action_confidence": self.best_action_confidence,
            "cache_hit_rate": self.cache_hit_rate,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class GameMetrics:
    """Game performance metrics."""

    game_id: str
    total_moves: int
    game_duration_seconds: float
    avg_move_time_seconds: float
    avg_branching_factor: float
    final_scores: list[int]
    winner: int | None
    pieces_placed_per_player: list[int]
    board_coverage_percent: float
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "game_id": self.game_id,
            "total_moves": self.total_moves,
            "game_duration_seconds": self.game_duration_seconds,
            "avg_move_time_seconds": self.avg_move_time_seconds,
            "avg_branching_factor": self.avg_branching_factor,
            "final_scores": self.final_scores,
            "winner": self.winner,
            "pieces_placed_per_player": self.pieces_placed_per_player,
            "board_coverage_percent": self.board_coverage_percent,
            "timestamp": self.timestamp.isoformat(),
        }


# ============================================================================
# Resource Monitor
# ============================================================================


class ResourceMonitor:
    """Monitor system resources in real-time."""

    def __init__(self, sampling_interval: float = 1.0, max_samples: int = 1000):
        """Initialize resource monitor.

        Args:
            sampling_interval: Seconds between samples
            max_samples: Maximum number of samples to keep in memory
        """
        self.sampling_interval = sampling_interval
        self.max_samples = max_samples
        self.metrics_buffer = deque(maxlen=max_samples)
        self._monitoring = False
        self._monitor_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def start_monitoring(self) -> None:
        """Start resource monitoring in background thread."""
        if self._monitoring:
            logger.warning("Resource monitoring already started")
            return

        self._monitoring = True
        self._stop_event.clear()
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("Started resource monitoring")

    def stop_monitoring(self) -> None:
        """Stop resource monitoring."""
        if not self._monitoring:
            return

        self._monitoring = False
        self._stop_event.set()
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=5.0)
        logger.info("Stopped resource monitoring")

    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while self._monitoring and not self._stop_event.is_set():
            try:
                metrics = self._collect_metrics()
                self.metrics_buffer.append(metrics)
            except Exception as e:
                logger.error(f"Error collecting resource metrics: {e}")

            # Sleep until next sample
            self._stop_event.wait(self.sampling_interval)

    def _collect_metrics(self) -> ResourceMetrics:
        """Collect current resource metrics."""
        # CPU and memory
        cpu_percent = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        # GPU metrics (if available)
        gpu_utilization = None
        gpu_memory_used_mb = None
        gpu_memory_total_mb = None

        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_utilization = torch.cuda.utilization()
            gpu_memory_used_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_memory_total_mb = torch.cuda.get_device_properties(0).total_memory / (
                1024 * 1024
            )

        return ResourceMetrics(
            timestamp=datetime.now(),
            cpu_percent=cpu_percent,
            memory_percent=memory.percent,
            memory_used_mb=memory.used / (1024 * 1024),
            memory_available_mb=memory.available / (1024 * 1024),
            disk_usage_percent=disk.percent,
            gpu_utilization=gpu_utilization,
            gpu_memory_used_mb=gpu_memory_used_mb,
            gpu_memory_total_mb=gpu_memory_total_mb,
        )

    def get_current_metrics(self) -> ResourceMetrics | None:
        """Get most recent metrics."""
        return self.metrics_buffer[-1] if self.metrics_buffer else None

    def get_metrics_history(
        self, duration_minutes: float | None = None
    ) -> list[ResourceMetrics]:
        """Get metrics history.

        Args:
            duration_minutes: Optional time window in minutes

        Returns:
            List of metrics within time window
        """
        if not duration_minutes:
            return list(self.metrics_buffer)

        cutoff_time = datetime.now() - timedelta(minutes=duration_minutes)
        return [m for m in self.metrics_buffer if m.timestamp >= cutoff_time]

    def get_average_metrics(
        self, duration_minutes: float = 5.0
    ) -> dict[str, float] | None:
        """Get average metrics over time window.

        Args:
            duration_minutes: Time window in minutes

        Returns:
            Dictionary of average metrics
        """
        recent_metrics = self.get_metrics_history(duration_minutes)
        if not recent_metrics:
            return None

        avg_metrics = {
            "cpu_percent": sum(m.cpu_percent for m in recent_metrics)
            / len(recent_metrics),
            "memory_percent": sum(m.memory_percent for m in recent_metrics)
            / len(recent_metrics),
            "memory_used_mb": sum(m.memory_used_mb for m in recent_metrics)
            / len(recent_metrics),
            "disk_usage_percent": recent_metrics[
                -1
            ].disk_usage_percent,  # Disk usage doesn't change much
        }

        # GPU metrics if available
        gpu_utils = [
            m.gpu_utilization for m in recent_metrics if m.gpu_utilization is not None
        ]
        if gpu_utils:
            avg_metrics["gpu_utilization"] = sum(gpu_utils) / len(gpu_utils)

        gpu_memory = [
            m.gpu_memory_used_mb
            for m in recent_metrics
            if m.gpu_memory_used_mb is not None
        ]
        if gpu_memory:
            avg_metrics["gpu_memory_used_mb"] = sum(gpu_memory) / len(gpu_memory)

        return avg_metrics

    def check_resource_limits(
        self, max_cpu: float = 90.0, max_memory: float = 90.0
    ) -> dict[str, bool]:
        """Check if resource usage exceeds limits.

        Args:
            max_cpu: Maximum CPU usage percentage
            max_memory: Maximum memory usage percentage

        Returns:
            Dictionary indicating which limits are exceeded
        """
        current = self.get_current_metrics()
        if not current:
            return {}

        return {
            "cpu_exceeded": current.cpu_percent > max_cpu,
            "memory_exceeded": current.memory_percent > max_memory,
            "disk_exceeded": current.disk_usage_percent
            > 95.0,  # High threshold for disk
        }


# ============================================================================
# Performance Profiler
# ============================================================================


class PerformanceProfiler:
    """Context manager for profiling performance of code blocks."""

    def __init__(self, name: str, detailed: bool = False):
        """Initialize profiler.

        Args:
            name: Name of the profiled operation
            detailed: Whether to collect detailed metrics
        """
        self.name = name
        self.detailed = detailed
        self.start_time: float | None = None
        self.end_time: float | None = None
        self.start_memory: float | None = None
        self.end_memory: float | None = None
        self.metrics: dict[str, Any] = {}

    def __enter__(self) -> PerformanceProfiler:
        """Enter context manager."""
        self.start_time = time.time()
        self.start_memory = psutil.Process().memory_info().rss / (1024 * 1024)  # MB

        if self.detailed:
            # Collect detailed start metrics
            self.metrics["start_cpu"] = psutil.cpu_percent(interval=None)
            if TORCH_AVAILABLE and torch.cuda.is_available():
                self.metrics["start_gpu_memory"] = torch.cuda.memory_allocated() / (
                    1024 * 1024
                )

        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit context manager."""
        self.end_time = time.time()
        self.end_memory = psutil.Process().memory_info().rss / (1024 * 1024)  # MB

        # Calculate basic metrics
        duration = self.end_time - self.start_time
        memory_delta = self.end_memory - self.start_memory

        self.metrics.update(
            {
                "name": self.name,
                "duration_seconds": duration,
                "memory_delta_mb": memory_delta,
                "start_memory_mb": self.start_memory,
                "end_memory_mb": self.end_memory,
                "timestamp": datetime.now().isoformat(),
            }
        )

        if self.detailed:
            # Collect detailed end metrics
            self.metrics["end_cpu"] = psutil.cpu_percent(interval=None)
            if TORCH_AVAILABLE and torch.cuda.is_available():
                self.metrics["end_gpu_memory"] = torch.cuda.memory_allocated() / (
                    1024 * 1024
                )
                self.metrics["gpu_memory_delta_mb"] = self.metrics[
                    "end_gpu_memory"
                ] - self.metrics.get("start_gpu_memory", 0)

        # Log results
        logger.info(
            f"Performance profile [{self.name}]: {duration:.3f}s, {memory_delta:+.1f}MB"
        )

    def get_metrics(self) -> dict[str, Any]:
        """Get collected metrics."""
        return self.metrics.copy()


# ============================================================================
# Metrics Collector
# ============================================================================


class MetricsCollector:
    """Centralized metrics collection and aggregation."""

    def __init__(self, storage_dir: str | Path | None = None):
        """Initialize metrics collector.

        Args:
            storage_dir: Directory to store metrics logs
        """
        self.storage_dir = Path(storage_dir) if storage_dir else Path("logs/metrics")
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.training_metrics: list[TrainingMetrics] = []
        self.mcts_metrics: list[MCTSMetrics] = []
        self.game_metrics: list[GameMetrics] = []
        self.custom_metrics: dict[str, list[Any]] = defaultdict(list)

        # Performance targets from research
        self.performance_targets = {
            "mcts_simulations_per_second": 1000,
            "self_play_games_per_hour": 1000,
            "max_move_time_seconds": 1.0,
            "max_memory_usage_mb": 8192,  # 8GB
        }

    def record_training_metrics(self, metrics: TrainingMetrics) -> None:
        """Record training metrics."""
        self.training_metrics.append(metrics)
        self._check_training_performance(metrics)

    def record_mcts_metrics(self, metrics: MCTSMetrics) -> None:
        """Record MCTS metrics."""
        self.mcts_metrics.append(metrics)
        self._check_mcts_performance(metrics)

    def record_game_metrics(self, metrics: GameMetrics) -> None:
        """Record game metrics."""
        self.game_metrics.append(metrics)

    def record_custom_metric(
        self, name: str, value: Any, timestamp: datetime | None = None
    ) -> None:
        """Record custom metric.

        Args:
            name: Metric name
            value: Metric value
            timestamp: Optional timestamp
        """
        metric_data = {
            "value": value,
            "timestamp": (timestamp or datetime.now()).isoformat(),
        }
        self.custom_metrics[name].append(metric_data)

    def _check_training_performance(self, metrics: TrainingMetrics) -> None:
        """Check if training meets performance targets."""
        if metrics.throughput_samples_per_sec < 100:  # Arbitrary threshold
            logger.warning(
                f"Low training throughput: {metrics.throughput_samples_per_sec:.1f} samples/sec"
            )

    def _check_mcts_performance(self, metrics: MCTSMetrics) -> None:
        """Check if MCTS meets performance targets."""
        target_sim_per_sec = self.performance_targets["mcts_simulations_per_second"]
        if metrics.simulations_per_second < target_sim_per_sec:
            logger.warning(
                f"MCTS below target: {metrics.simulations_per_second:.1f} < {target_sim_per_sec} sim/sec"
            )

    def get_performance_summary(self) -> dict[str, Any]:
        """Get comprehensive performance summary."""
        summary = {
            "timestamp": datetime.now().isoformat(),
            "performance_targets": self.performance_targets,
        }

        # Training summary
        if self.training_metrics:
            recent_training = self.training_metrics[-100:]  # Last 100 metrics
            summary["training"] = {
                "total_steps": len(self.training_metrics),
                "recent_avg_loss": sum(m.loss for m in recent_training)
                / len(recent_training),
                "recent_avg_throughput": sum(
                    m.throughput_samples_per_sec for m in recent_training
                )
                / len(recent_training),
                "latest_step": self.training_metrics[-1].step,
                "latest_lr": self.training_metrics[-1].learning_rate,
            }

        # MCTS summary
        if self.mcts_metrics:
            recent_mcts = self.mcts_metrics[-100:]  # Last 100 metrics
            summary["mcts"] = {
                "total_searches": len(self.mcts_metrics),
                "recent_avg_simulations_per_sec": sum(
                    m.simulations_per_second for m in recent_mcts
                )
                / len(recent_mcts),
                "recent_avg_search_time": sum(
                    m.search_time_seconds for m in recent_mcts
                )
                / len(recent_mcts),
                "target_met": recent_mcts[-1].simulations_per_second
                >= self.performance_targets["mcts_simulations_per_second"],
            }

        # Game summary
        if self.game_metrics:
            recent_games = self.game_metrics[-50:]  # Last 50 games
            summary["games"] = {
                "total_games": len(self.game_metrics),
                "recent_avg_moves": sum(m.total_moves for m in recent_games)
                / len(recent_games),
                "recent_avg_duration": sum(
                    m.game_duration_seconds for m in recent_games
                )
                / len(recent_games),
                "recent_avg_coverage": sum(
                    m.board_coverage_percent for m in recent_games
                )
                / len(recent_games),
            }

        # Custom metrics summary
        if self.custom_metrics:
            summary["custom_metrics"] = {
                name: len(values) for name, values in self.custom_metrics.items()
            }

        return summary

    def save_metrics(self, filename: str | None = None) -> str:
        """Save all metrics to JSON file.

        Args:
            filename: Optional filename (auto-generated if not provided)

        Returns:
            Path to saved file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"metrics_{timestamp}.json"

        filepath = self.storage_dir / filename

        metrics_data = {
            "summary": self.get_performance_summary(),
            "training_metrics": [
                m.to_dict() for m in self.training_metrics[-1000:]
            ],  # Last 1000
            "mcts_metrics": [
                m.to_dict() for m in self.mcts_metrics[-1000:]
            ],  # Last 1000
            "game_metrics": [m.to_dict() for m in self.game_metrics[-500:]],  # Last 500
            "custom_metrics": dict(self.custom_metrics),
        }

        try:
            with open(filepath, "w") as f:
                json.dump(metrics_data, f, indent=2)

            logger.info(f"Saved metrics to {filepath}")
            return str(filepath)

        except Exception as e:
            raise PerformanceError(f"Failed to save metrics to {filepath}: {e}")

    def clear_metrics(self, keep_recent: int = 100) -> None:
        """Clear old metrics, keeping recent ones.

        Args:
            keep_recent: Number of recent metrics to keep
        """
        self.training_metrics = (
            self.training_metrics[-keep_recent:] if self.training_metrics else []
        )
        self.mcts_metrics = (
            self.mcts_metrics[-keep_recent:] if self.mcts_metrics else []
        )
        self.game_metrics = (
            self.game_metrics[-keep_recent:] if self.game_metrics else []
        )

        for name in self.custom_metrics:
            if len(self.custom_metrics[name]) > keep_recent:
                self.custom_metrics[name] = self.custom_metrics[name][-keep_recent:]

        logger.info(f"Cleared old metrics, keeping last {keep_recent} of each type")


# ============================================================================
# Utility Functions
# ============================================================================


def profile_performance(name: str, detailed: bool = False) -> Callable:
    """Decorator for profiling function performance.

    Args:
        name: Name for the profile
        detailed: Whether to collect detailed metrics

    Returns:
        Decorated function
    """

    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            with PerformanceProfiler(f"{name}.{func.__name__}", detailed) as profiler:
                return func(*args, **kwargs)

        return wrapper

    return decorator


def check_memory_usage(threshold_mb: float = 8192) -> dict[str, float]:
    """Check current memory usage.

    Args:
        threshold_mb: Memory threshold in MB

    Returns:
        Dictionary with memory information
    """
    memory = psutil.virtual_memory()
    process = psutil.Process()
    process_memory = process.memory_info()

    memory_info = {
        "system_total_mb": memory.total / (1024 * 1024),
        "system_available_mb": memory.available / (1024 * 1024),
        "system_used_mb": memory.used / (1024 * 1024),
        "system_percent": memory.percent,
        "process_rss_mb": process_memory.rss / (1024 * 1024),
        "process_vms_mb": process_memory.vms / (1024 * 1024),
        "threshold_mb": threshold_mb,
        "threshold_exceeded": memory.percent > (threshold_mb / memory.total * 100),
    }

    # GPU memory if available
    if TORCH_AVAILABLE and torch.cuda.is_available():
        memory_info.update(
            {
                "gpu_allocated_mb": torch.cuda.memory_allocated() / (1024 * 1024),
                "gpu_reserved_mb": torch.cuda.memory_reserved() / (1024 * 1024),
                "gpu_total_mb": torch.cuda.get_device_properties(0).total_memory
                / (1024 * 1024),
            }
        )

    return memory_info


def time_function_call(func: Callable, *args, **kwargs) -> Tuple[Any, float]:
    """Time a function call.

    Args:
        func: Function to time
        *args: Function arguments
        **kwargs: Function keyword arguments

    Returns:
        Tuple of (result, duration_seconds)
    """
    start_time = time.time()
    result = func(*args, **kwargs)
    duration = time.time() - start_time
    return result, duration


# Export public API
__all__ = [
    # Data structures
    "ResourceMetrics",
    "TrainingMetrics",
    "MCTSMetrics",
    "GameMetrics",
    # Monitoring classes
    "ResourceMonitor",
    "PerformanceProfiler",
    "MetricsCollector",
    # Utility functions
    "profile_performance",
    "check_memory_usage",
    "time_function_call",
]
