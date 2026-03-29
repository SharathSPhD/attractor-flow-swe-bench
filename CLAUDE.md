# attractor-flow-swe-bench

## What This Is

A SWE-bench Verified evaluation harness that wraps [SWE-agent](https://github.com/princeton-nlp/SWE-agent) with [AttractorFlow](https://github.com/SharathSPhD/attractor-flow) MCP trajectory guidance.

**Research hypothesis:** AttractorFlow regime-aware policies (perturbation on STUCK, checkpoint restore on DIVERGING, parallel agents on PITCHFORK bifurcation) improve Claude Sonnet 4.6's pass@1 on SWE-bench Verified compared to a vanilla SWE-agent baseline.

## Repo Structure

```
swebench_af/
├── types.py          # ALL shared dataclasses and enums — import from here
├── constants.py      # FTLE thresholds, regime names, hook cadences
├── agent/
│   ├── agent_hook.py       # AgentHook ABC — interface for SWE-agent integration
│   ├── swe_agent_wrapper.py # Wraps SWE-agent loop, fires hooks at each step
│   ├── state_formatter.py  # Encodes step context → state_text for AttractorFlow
│   └── metrics_tracker.py  # Accumulates per-step metrics (files, tools, test results)
├── attractor/
│   ├── client.py           # AttractorFlowClient — async MCP wrapper
│   ├── session_manager.py  # Per-instance session scoping (ATTRACTORFLOW_SESSION_ID)
│   ├── regime_policy.py    # RegimePolicy: regime → PolicyAction decision table
│   └── hook_impl.py        # AttractorFlowHook — concrete AgentHook using AF client
├── parallel/
│   ├── manager.py          # ParallelManager: PITCHFORK → 2 agents → best patch
│   ├── subagent.py         # AttractorSubAgent: isolated agent for parallel branch
│   └── patch_scorer.py     # PatchScorer: run FAIL_TO_PASS tests, pick winner
└── harness/
    ├── instance_loader.py  # Load SWE-bench Verified from HuggingFace, stratified
    ├── evaluator.py        # Apply patch in Docker, run tests, return TestResults
    └── results.py          # Write predictions.jsonl + metrics.json

scripts/
├── run_eval.py         # Main CLI entry point
├── stratified_sample.py
└── compare_runs.py
configs/               # YAML config files (default, baseline, attractor)
tests/
├── unit/              # test_types, test_instance_loader, test_regime_policy, ...
├── integration/       # test_agent_hook_flow, test_end_to_end
└── mocks/             # MockAttractorClient, MockSWEAgent, MockDocker
```

## Key Types (swebench_af/types.py)

All packages import shared types from here — never define duplicates:

| Type | Purpose |
|------|---------|
| `SWEbenchInstance` | One SWE-bench task (instance_id, repo, fail_to_pass, pass_to_pass, ...) |
| `TestResults` | Outcome of running tests (fail_to_pass_passed/failed, grade) |
| `ScoreResult` | Lightweight scoring for parallel branch selection |
| `PatchResult` | Full result of one evaluation run (patch, mode, resolution, regimes) |
| `MetricsSnapshot` | Per-step metrics snapshot for StateTextFormatter |
| `AgentState` | Live agent state (step, checkpoint, temperature, consecutive_stuck_steps) |
| `Regime` | Enum: STUCK, DIVERGING, CONVERGING, OSCILLATING, EXPLORING, PLATEAU, CYCLING |
| `PolicyAction` | Enum: INJECT_PERTURBATION, RESTORE_CHECKPOINT, CHECKPOINT, SPAWN_PARALLEL, ... |
| `ResolutionGrade` | Enum: FULL, PARTIAL, NO, ERROR |

## Key Constants (swebench_af/constants.py)

```python
FTLE_CONVERGING = -0.05          # λ < this → converging
FTLE_STRONG_CONVERGING = -0.2    # λ < this → strong convergence, save checkpoint
FTLE_DIVERGING = 0.25            # λ > this → restore checkpoint
REGIME_CHECK_EVERY_N_STEPS = 3   # call get_regime() every N steps
BIFURCATION_CHECK_EVERY_N_STEPS = 10  # call detect_bifurcation() every N steps
PITCHFORK_MAX_STEPS_PER_BRANCH = 15   # max steps per parallel branch
STUCK_CONFIDENCE_THRESHOLD = 0.8
STUCK_CONSECUTIVE_STEPS = 3
ATTRACTORFLOW_SESSION_ID_ENV = "ATTRACTORFLOW_SESSION_ID"
```

## Regime Policy Decision Table

| Regime | Condition | Action |
|--------|-----------|--------|
| STUCK | confidence > 0.8, ≥3 consecutive steps | `INJECT_PERTURBATION(0.5)` → prepend hint to prompt |
| DIVERGING | λ > 0.25 AND step > 5 | `RESTORE_CHECKPOINT` → rollback agent context |
| OSCILLATING | autocorr[1] < −0.6 | `REDUCE_TEMPERATURE` (lower model temp) |
| CONVERGING | λ < −0.2 | `CHECKPOINT` → save recovery point |
| EXPLORING | 0.05 < λ < 0.25, early step | `CONTINUE` |
| PLATEAU | distance_trend < 0.001 | `NUDGE` (scope-narrowing constraint) |
| PITCHFORK detected | bifurc["detected"] == True | `SPAWN_PARALLEL` → ParallelManager |

## AttractorFlow Hook Cadence

- `on_instance_start`: Set `ATTRACTORFLOW_SESSION_ID=<episode_id>_<instance_id>`, call `record_state` with goal
- `on_step_end` (every step): call `record_state(state_text)`
- `on_step_end` (every 3 steps): call `get_regime()` + `get_lyapunov()` → apply RegimePolicy
- `on_step_end` (every 10 steps): call `detect_bifurcation()` → check PITCHFORK → ParallelManager
- `on_instance_end`: cleanup session file, log final regime trajectory

## Session Namespacing

Each SWE-bench instance gets an isolated AttractorFlow session to prevent cross-task trajectory contamination:

```python
os.environ['ATTRACTORFLOW_SESSION_ID'] = f"{episode_id}_{instance_id}"
# AttractorFlow saves to ~/.attractorflow/sessions/{session_id}.json
```

## PITCHFORK Parallel Manager Flow

1. `detect_bifurcation()` returns `{"detected": True, "bifurcation_type": "PITCHFORK", "decomposition_hint": "..."}`
2. Fork current `AgentState` checkpoint into 2 `AttractorSubAgent` instances
3. Each gets a different semantic hint (cluster A vs cluster B from `decomposition_hint`)
4. Both run concurrently via `asyncio.gather()` in **separate Docker containers**
5. `PatchScorer.score(patch, instance)` scores both by FAIL_TO_PASS test count
6. Best patch returned (still pass@1 output)

## State Text Format

`StateTextFormatter.format(step, observation, metrics, instance)` produces:
```
Step 7: Code Evolution Progress

Phase: EXPLORING
Test Progress: 2/8 FAIL_TO_PASS tests passing
Error Summary: ImportError: cannot import name 'parse_datetime_with_tz'
Files Modified: 3 (utils/parsing.py, tests/test_parsing.py, conf.py)
Total Tool Calls: 14
Recent Action: Applied str_replace_editor to add timezone handling...
```

## Running Tests

```bash
# Unit tests (no external dependencies required)
pytest tests/unit/ -v

# Integration tests (requires Docker)
pytest tests/integration/ -v

# All tests with coverage
pytest --cov=swebench_af tests/ -v
```

## Running Evaluation

```bash
# Smoke test (1 instance, both modes)
python scripts/run_eval.py --mode both --instances 1 --max-steps 15 --output results/smoke/

# Full 30-instance run
python scripts/run_eval.py \
  --mode both --instances 30 --stratify balanced \
  --model claude-sonnet-4-6 --max-steps 30 --seed 42 \
  --output results/run_$(date +%Y%m%d)/

# Compare baseline vs attractor
python scripts/compare_runs.py results/run_YYYYMMDD/baseline/ results/run_YYYYMMDD/attractor/
```

## Output Format

- `results/{run}/predictions.jsonl` — SWE-bench standard: `{"instance_id": "...", "model_patch": "...", "model_name_or_path": "..."}`
- `results/{run}/metrics.json` — `{"total": N, "by_mode": {"baseline": {"pass_rate": 0.XX}, "attractor": {...}}, "regime_distribution": {...}}`
- `results/{run}/regimes.jsonl` — per-instance regime trajectory logs

## Dependencies

Key packages: `swe-agent>=0.2.0`, `datasets>=2.14.0`, `docker>=7.0.0`, `mcp>=1.0.0`, `anthropic>=0.28.0`

Install: `pip install -e ".[dev]"` (once `pyproject.toml` is complete in Task 4)

## Related Repos

- Plugin: https://github.com/SharathSPhD/attractor-flow
- Synthetic bench: https://github.com/SharathSPhD/attractor-flow-plugin-bench
- SWE-agent: https://github.com/princeton-nlp/SWE-agent
- SWE-bench: https://github.com/SWE-bench/SWE-bench

## Implementation Status

| Task | Status | Commit |
|------|--------|--------|
| Repo setup | Done | d669329 |
| Task 1: Harness & Types | Done | ade2917 |
| Task 2: AttractorFlow Integration | Pending | — |
| Task 3: SWE-agent Wrapper + Parallel | Pending | — |
| Task 4: Orchestration, Scripts, Tests | Pending | — |
