# Tasks: Blokus Reinforcement Learning AI

**Input**: Design documents from `/specs/001-blokus-ai/`
**Prerequisites**: plan.md (required), spec.md (required for user stories), research.md, data-model.md, contracts/
**Project Management**: uv for Python dependency and environment management

**Tests**: Comprehensive testing strategy included (pytest + hypothesis + performance testing as specified in research.md)

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3, US4)
- Include exact file paths in descriptions

## Path Conventions

- **Single ML project**: `src/`, `tests/` at repository root
- **uv project**: Uses `pyproject.toml` for dependency management
- **ML/AI structure**: Game, neural network, MCTS, training, evaluation modules

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization with uv and basic ML/AI structure

- [X] T001 Initialize uv project with Python 3.11 and create pyproject.toml
- [X] T002 [P] Create directory structure per implementation plan
- [X] T003 [P] Configure pytest, hypothesis, and pytest-benchmark in pyproject.toml
- [X] T004 [P] Setup MLflow and TensorBoard logging configuration
- [X] T005 [P] Create requirements/base.txt, requirements/dev.txt, requirements/gpu.txt
- [X] T006 [P] Configure pre-commit hooks for code quality (black, ruff, mypy)
- [X] T007 [P] Create data/ directory structure for models, training data, and evaluation results
- [X] T008 [P] Setup configs/ directory with YAML configuration templates

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core ML/AI infrastructure that MUST be complete before ANY user story can be implemented

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T009 [P] Implement base data structures and enums in src/utils/
- [X] T010 [P] Create exception hierarchy for Blokus AI system in src/utils/
- [X] T011 [P] Setup logging infrastructure in src/utils/logging.py
- [X] T012 [P] Create configuration management system in src/utils/config.py
- [X] T013 [P] Implement base classes for all components (interfaces from contracts/)
- [X] T014 [P] Setup data storage utilities for Parquet/SQLite/PyTorch formats in src/utils/storage.py
- [X] T015 [P] Create performance monitoring and resource tracking utilities

**Checkpoint**: Foundation ready - user story implementation can now begin in parallel

---

## Phase 3: User Story 1 - Blokus Game Environment Implementation (Priority: P1) 🎯 MVP

**Goal**: Fully functional 4-player Blokus game environment with standard rules, legal move validation, and state management

**Independent Test**: Run automated game simulations that validate rule compliance, move legality checking, and proper game termination conditions

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T016 [P] [US1] Unit test for Blokus piece definitions in tests/unit/test_game.py
- [ ] T017 [P] [US1] Unit test for game state management in tests/unit/test_game.py
- [ ] T018 [P] [US1] Property-based test for game state invariants using hypothesis in tests/unit/test_game.py
- [ ] T019 [P] [US1] Integration test for complete game flow in tests/integration/test_game.py
- [ ] T020 [P] [US1] Performance test for move validation in tests/performance/test_mcts_speed.py

### Implementation for User Story 1

- [ ] T021 [P] [US1] Create Blokus piece definitions and shapes in src/game/pieces.py
- [ ] T022 [P] [US1] Implement game rules and validation logic in src/game/rules.py
- [ ] T023 [P] [US1] Create game state management system in src/game/state.py
- [ ] T024 [US1] Implement main BlokusGame class in src/game/blokus_game.py (depends on T021, T022, T023)
- [ ] T025 [US1] Add move validation and legal move generation in src/game/blokus_game.py
- [ ] T026 [US1] Implement score calculation and game termination logic in src/game/blokus_game.py
- [ ] T027 [US1] Add comprehensive error handling for game state violations
- [ ] T028 [US1] Add logging for all game operations and state changes

**Checkpoint**: At this point, User Story 1 should be fully functional and testable independently

---

## Phase 4: User Story 2 - AlphaZero Training Pipeline (Priority: P1)

**Goal**: AlphaZero-style training pipeline combining neural network policy/value prediction with Monte Carlo Tree Search

**Independent Test**: Run short training sessions on simplified game states and verify that neural network prediction accuracy and game performance improve over time

### Tests for User Story 2

- [ ] T029 [P] [US2] Unit test for neural network architecture in tests/unit/test_neural_network.py
- [ ] T030 [P] [US2] Unit test for MCTS node operations in tests/unit/test_mcts.py
- [ ] T031 [P] [US2] Integration test for MCTS + neural network interaction in tests/integration/test_mcts_network.py
- [ ] T032 [P] [US2] Performance test for MCTS search speed in tests/performance/test_mcts_speed.py
- [ ] T033 [P] [US2] Integration test for complete training pipeline in tests/integration/test_training_pipeline.py

### Implementation for User Story 2

- [ ] T034 [P] [US2] Create ResidualBlock implementation in src/neural_network/model.py
- [ ] T035 [P] [US2] Implement BlokusNet AlphaZero architecture in src/neural_network/model.py (depends on T034)
- [ ] T036 [P] [US2] Create neural network trainer with loss functions in src/neural_network/trainer.py
- [ ] T037 [P] [US2] Implement custom optimizer and learning rate scheduling in src/neural_network/optimizer.py
- [ ] T038 [P] [US2] Create neural network utilities in src/neural_network/utils.py
- [ ] T039 [P] [US2] Implement MCTSNode class with UCB1 calculations in src/mcts/node.py
- [ ] T040 [P] [US2] Create MCTS search implementation in src/mcts/mcts.py (depends on T039)
- [ ] T041 [P] [US2] Implement search algorithms and tree expansion in src/mcts/search.py
- [ ] T042 [US2] Create self-play game generation in src/training/self_play.py (depends on T024, T035, T040)
- [ ] T043 [US2] Implement training data buffer management in src/training/data_buffer.py
- [ ] T044 [US2] Create model checkpointing and persistence in src/training/checkpoint.py
- [ ] T045 [US2] Implement main training pipeline in src/training/pipeline.py (depends on T042, T043, T044)
- [ ] T046 [US2] Add training configuration management and hyperparameter handling
- [ ] T047 [US2] Add comprehensive error handling for training failures and recovery
- [ ] T048 [US2] Add logging and monitoring for training progress and metrics

**Checkpoint**: At this point, User Stories 1 AND 2 should both work independently and together

---

## Phase 5: User Story 3 - Multi-Player Game Management (Priority: P2)

**Goal**: Support for 4-player simultaneous gameplay with proper turn management and score tracking

**Independent Test**: Run games with multiple AI agents and verify proper turn rotation, score calculation, and game state consistency across all players

### Tests for User Story 3

- [ ] T049 [P] [US3] Unit test for 4-player turn management in tests/unit/test_game.py
- [ ] T050 [P] [US3] Integration test for multiplayer game flow in tests/integration/test_game.py
- [ ] T051 [P] [US3] Performance test for concurrent game simulations in tests/performance/test_training_throughput.py

### Implementation for User Story 3

- [ ] T052 [P] [US3] Enhance BlokusGame class for 4-player turn management in src/game/blokus_game.py
- [ ] T053 [US3] Implement pass move handling for players with no legal moves in src/game/blokus_game.py
- [ ] T054 [US3] Add concurrent game state tracking for all 4 players in src/game/state.py
- [ ] T055 [US3] Create multiplayer score calculation and final scoring logic in src/game/blokus_game.py
- [ ] T056 [US3] Integrate multiplayer support with MCTS for 4-player dynamics in src/mcts/mcts.py
- [ ] T057 [US3] Add support for 4-player self-play games in src/training/self_play.py
- [ ] T058 [US3] Add logging and monitoring for multiplayer game statistics

**Checkpoint**: All user stories should now be independently functional with multiplayer support

---

## Phase 6: User Story 4 - AI Model Evaluation and Benchmarking (Priority: P2)

**Goal**: Comprehensive evaluation tools to measure AI playing strength against baselines and track performance improvements

**Independent Test**: Run benchmark matches against known baseline strategies (random play, greedy algorithms, simple heuristics) and verify that performance metrics are correctly calculated and reported

### Tests for User Story 4

- [ ] T059 [P] [US4] Unit test for baseline agents in tests/unit/test_evaluation.py
- [ ] T060 [P] [US4] Integration test for evaluation framework in tests/integration/test_evaluation.py
- [ ] T061 [P] [US4] Performance test for evaluation throughput in tests/performance/test_memory_usage.py

### Implementation for User Story 4

- [ ] T062 [P] [US4] Create baseline agents (random, greedy, minimax) in src/evaluation/baselines.py
- [ ] T063 [P] [US4] Implement evaluation framework and game runner in src/evaluation/evaluator.py
- [ ] T064 [P] [US4] Create performance metrics and statistics calculation in src/evaluation/metrics.py
- [ ] T065 [P] [US4] Implement Elo rating system and statistical significance testing in src/evaluation/evaluator.py
- [ ] T066 [P] [US4] Add tournament management and round-robin scheduling in src/evaluation/evaluator.py
- [ ] T067 [P] [US4] Create visualization tools for evaluation results in src/utils/visualization.py
- [ ] T068 [P] [US4] Add evaluation result storage and tracking in src/utils/storage.py
- [ ] T069 [P] [US4] Add comprehensive logging for evaluation sessions and results

**Checkpoint**: All user stories should now be independently functional with full evaluation capabilities

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect multiple user stories and final production readiness

- [ ] T070 [P] Create comprehensive documentation in docs/ (API docs, user guide, developer guide)
- [ ] T071 [P] Implement main training script with CLI interface in scripts/train.py
- [ ] T072 [P] Create evaluation script with CLI interface in scripts/evaluate.py
- [ ] T073 [P] Add visualization and analysis script in scripts/visualize.py
- [ ] T074 [P] Create performance testing script in scripts/performance_test.py
- [ ] T075 [P] Add data migration and utilities script in scripts/data_migration.py
- [ ] T076 [P] Code cleanup, refactoring, and optimization across all modules
- [ ] T077 [P] Performance optimization for MCTS speed and memory usage
- [ ] T078 [P] Add additional unit tests for edge cases and error conditions
- [ ] T079 [P] Add integration tests for complete workflows
- [ ] T080 [P] Security hardening and input validation
- [ ] T081 [P] Run quickstart.md validation and update documentation
- [ ] T082 [P] Add GPU optimization and memory management improvements
- [ ] T083 [P] Create deployment and production configuration
- [ ] T084 [P] Add monitoring and alerting for production training runs

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion - BLOCKS all user stories
- **User Stories (Phase 3-6)**: All depend on Foundational phase completion
  - User stories can then proceed in parallel (if staffed)
  - Or sequentially in priority order (US1/US2 → US3/US4)
- **Polish (Phase 7)**: Depends on all desired user stories being complete

### User Story Dependencies

- **User Story 1 (P1)**: Can start after Foundational (Phase 2) - No dependencies on other stories
- **User Story 2 (P1)**: Can start after Foundational (Phase 2) - Integrates with US1 but independently testable
- **User Story 3 (P2)**: Can start after US1 completion - Enhances multiplayer aspects of existing game
- **User Story 4 (P2)**: Can start after US2 completion - Evaluates trained models from US2

### Within Each User Story

- Tests MUST be written and FAIL before implementation
- Game models before neural network components
- Neural network components before MCTS integration
- Core implementation before training pipeline
- Story complete before moving to next priority

### Parallel Opportunities

- All Setup tasks marked [P] can run in parallel
- All Foundational tasks marked [P] can run in parallel (within Phase 2)
- Once Foundational phase completes, US1 and US2 can start in parallel (if team capacity allows)
- All tests for a user story marked [P] can run in parallel
- Components within a story marked [P] can run in parallel
- Different user stories can be worked on in parallel by different team members

---

## Parallel Example: User Story 1 + User Story 2

```bash
# Launch all tests for User Story 1 together:
Task: "Unit test for Blokus piece definitions in tests/unit/test_game.py"
Task: "Unit test for game state management in tests/unit/test_game.py"
Task: "Property-based test for game state invariants using hypothesis in tests/unit/test_game.py"

# Launch all tests for User Story 2 together:
Task: "Unit test for neural network architecture in tests/unit/test_neural_network.py"
Task: "Unit test for MCTS node operations in tests/unit/test_mcts.py"
Task: "Integration test for MCTS + neural network interaction in tests/integration/test_mcts_network.py"

# Launch all game components together:
Task: "Create Blokus piece definitions and shapes in src/game/pieces.py"
Task: "Implement game rules and validation logic in src/game/rules.py"
Task: "Create game state management system in src/game/state.py"

# Launch all neural network components together:
Task: "Create ResidualBlock implementation in src/neural_network/model.py"
Task: "Create neural network trainer with loss functions in src/neural_network/trainer.py"
Task: "Implement custom optimizer and learning rate scheduling in src/neural_network/optimizer.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 + User Story 2)

1. Complete Phase 1: Setup with uv project management
2. Complete Phase 2: Foundational ML/AI infrastructure (CRITICAL - blocks all stories)
3. Complete Phase 3: User Story 1 (Blokus Game Environment)
4. Complete Phase 4: User Story 2 (AlphaZero Training Pipeline)
5. **STOP and VALIDATE**: Test basic training pipeline with simple game states
6. Deploy/demo if ready

### Incremental Delivery

1. Complete Setup + Foundational → Foundation ready
2. Add User Story 1 → Test independently → Game environment ready
3. Add User Story 2 → Test independently → Training pipeline ready (MVP!)
4. Add User Story 3 → Test independently → Multiplayer support ready
5. Add User Story 4 → Test independently → Evaluation framework ready
6. Complete Phase 7 → Production-ready system

### Parallel Team Strategy

With multiple developers:

1. Team completes Setup + Foundational together (1-2 days)
2. Once Foundational is done:
   - Developer A: User Story 1 (Game Environment)
   - Developer B: User Story 2 (Training Pipeline)
3. After US1/US2 complete:
   - Developer A: User Story 3 (Multiplayer)
   - Developer B: User Story 4 (Evaluation)
4. Team completes Phase 7 together (Polish & Production)

### uv Integration Strategy

The project uses uv for modern Python dependency management:

```bash
# Project initialization
uv init blokus-rl-ai
cd blokus-rl-ai

# Add dependencies
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
uv add numpy gymnasium pyarrow fastparquet
uv add --dev pytest pytest-benchmark hypothesis mlflow tensorboard

# Development workflow
uv run python scripts/train.py --config configs/training/basic.yaml
uv run pytest tests/unit/ -v
uv run python -m pytest tests/performance/ --benchmark-only
```

---

## Notes

- [P] tasks = different files, no dependencies
- [Story] label maps task to specific user story for traceability
- Each user story should be independently completable and testable
- Tests use pytest + hypothesis + performance testing as specified in research.md
- Storage uses Parquet + LZ4 + SQLite + PyTorch format as researched
- uv manages all Python dependencies and environments
- Verify tests fail before implementing (TDD approach)
- Commit after each task or logical group
- Stop at any checkpoint to validate story independently
- GPU optimization and memory management are critical for ML training performance
- MCTS performance target: 1000 simulations/second
- Training throughput target: 1000 self-play games/hour
