---
name: cannbench-operator-workflow
description: Use for CANNBot-assisted Ascend operator development, CANNBench package validation, authorized submission, job diagnosis, or leaderboard comparison. Use a different skill for ordinary kernel work that does not target the CANNBench contract.
metadata:
  short-description: Develop, validate, submit, and analyze Ascend operators with CANNBot and CANNBench
---

# CANNBot and CANNBench operator workflow

Use this skill when the requested outcome includes a CANNBench-compatible operator, a CANNBot generation or optimization loop, a benchmark submission, a remote job result, or a same-scope leaderboard comparison.

The deliverable is an auditable chain from task contract to implementation, local evidence, package, remote job, and decision. Keep code changes, benchmark evidence, and submission metadata separate so a failed measurement never becomes an implementation claim.

## Choose the operating mode

Select the narrowest mode that satisfies the request.

| Mode | Work allowed | External side effects |
| --- | --- | --- |
| Local development | Read the task, edit the operator, build, test, profile, and prepare a package | No upload or remote job unless separately authorized |
| Authorized submission | Do local development, upload one package, poll the job, and download results | Requires explicit scope for benchmark, hardware, operators, privacy, tag, and aggregation code |
| Read-only comparison | Query metadata, inspect prior results, compare compatible jobs or public schemes | No code mutation, upload, rerun, or leaderboard mutation |

Do not infer authorization for an upload, a paid or quota-consuming evaluation, a public submission, a rerun, or a change to an aggregation scheme from authorization to edit code.

## Non-negotiable boundaries

1. Treat the current project `AGENTS.md`, the shared superpod `AGENTS.md`, the task files, and the live CANNBench `submission_rules` as the sources of truth. A skill reference is a workflow aid, not a replacement for those sources.
2. Do not claim NPU validation, CANNBench success, a score, a speedup, a `job_id`, or a rank without the corresponding command output or service response. Label each result as static, local CPU, local NPU, or remote Runner evidence.
3. Never change `desc.md`, `proto.yaml`, `cases.yaml`, `golden.py`, hidden-case settings, or platform scoring to make an implementation pass. Fix the implementation or record the unsupported contract.
4. Keep credentials in environment variables or the configured secret store. Never write tokens, authorization headers, cookies, or unredacted service responses into source, ZIP files, committed logs, or run records.
5. Preserve the user's existing work. Inspect the target tree before plugin initialization, use a temporary staging directory for generated packages, and keep a rollback point before an optimization pass.
6. Do not start an NPU process until the project and shared resource rules have been followed. For every launch or retry, read the shared superpod rules, run the required mode and scope checks, use the queue protocol, verify the assigned resources, and release them after the work. Never choose a host from a dashboard snapshot or kill a process whose ownership is uncertain.
7. A successful ZIP validation proves archive shape only. A successful build proves installation only. Correctness and performance require their own evidence.

## Workflow

### 1. Establish scope and environment

Read the repository `AGENTS.md`, the coding style, and the relevant project documentation before editing. Decide whether the task is local-only, an authorized submission, or a read-only comparison. Record the repository commit, branch, Python, PyTorch, `torch_npu`, CANN Toolkit, compiler, backend versions, device model, and target hardware. Query live service metadata before using a remote benchmark, because benchmark versions, accepted versions, runners, quotas, rules, and score profiles change.

For an NPU run, follow the shared superpod protocol exactly. A failed mode or scope query, an unknown queue state, an account mismatch, a missing container, or an unverified device assignment is a stop condition. For a remote-only workflow, query the current benchmark, runner, and MCP metadata through the configured service or the documented read-only API before preparing submission fields.

### 2. Lock the task contract

For a local task, read `kernelbench/official-tasks/<level>/<operator>/desc.md`, `proto.yaml`, `cases.yaml`, and `golden.py`. For a different benchmark, obtain the equivalent contract from the benchmark service or its checked-out source. Write a short contract record before implementation with the following fields:

- public function name, parameter names, order, defaults, and return structure;
- input and output dtypes, dtype relationships, shape rules, layout, device, and mutation behavior;
- formula, branch semantics, value ranges, and error behavior;
- every public case, including dtype, shape, attributes, and boundary category;
- precision tolerances and the independent reference used to compute them;
- selected operator names and the exact benchmark version.

Reject duplicate aliases and names outside the selected benchmark. If a contract is missing or ambiguous, stop at contract clarification instead of guessing a schema.

### 3. Choose the implementation route

Select the smallest suitable route and state why it fits the operator and target Runner.

| Need | Preferred route | Required adaptation |
| --- | --- | --- |
| Ascend C direct kernel | `ops-direct-invoke` | Build the host and kernel, then export the schema function through `cann_bench` |
| Fast Ascend C prototype | `ops-direct-invoke-flash` | Treat generated code as a prototype and review tiling, dtype promotion, boundaries, and synchronization |
| ACLNN or GEIR registration | `ops-registry-invoke` | Keep the registration CMake layout and provide the `cann_bench` adapter |
| Triton-Ascend | `triton-op-generator` | Keep the package self-contained and verify Runner-side Triton availability |
| TileLang | `tilelang-op-orchestrator` | Verify TileLang and CANN compatibility on the target Runner |
| Matrix or attention with CATLASS | `catlass-op-generator` | Control build time, generated artifacts, and package size |
| Existing correct implementation | `ops-perf-optimize` | Preserve the public contract and prove each optimization against the baseline |

Use the CANNBot installer or plugin source only after checking the current official instructions. Do not copy a frozen or deleted plugin directory as if it were a stable API. Read [the toolkit reference](references/cannbot-toolkit.md) only for the route you selected.

### 4. Implement and adapt the public interface

Keep `cann_bench` as the package name at the normalized ZIP root. Export each selected function from `cann_bench/__init__.py` with a top-level definition or an explicit `from .module import name`. Match the contract exactly, including parameter names, default values, output structure, dtype propagation, and mutation semantics. Do not expose a private function as the selected operator and do not depend on source paths outside the package.

For this repository, keep all CANNBench-specific source, tests, benchmarks, and packaging tools under `kernelbench/`. The level 1 and level 2 baseline lives in `kernelbench/cannbench_submission/`, its contract tests live in `kernelbench/tests/test_level1_level2.py`, the smoke benchmark is `kernelbench/tools/benchmark_level1_level2.py`, and the clean archive builder is `kernelbench/tools/build_cannbench_submission.py`. Do not place CANNBench implementation or evidence files in the root `tests/`, `benchmarks/`, or `scripts/` directories.

`kernelbench/` is isolated from the main repository at runtime. A CANNBench module must not import `ascendkernel`, read files from the main repository, or rely on a symlink or copied source outside `kernelbench/`. Ascend C sources, TileLang programs, Triton kernels, launchers, and optional dependency probes belong inside the package tree. Validate the package from a clean staging directory so hidden repository imports are detected before submission.

Before tuning, make the simplest correct path pass one representative case. Then add boundary handling, non-aligned dimensions, supported dtypes, and large cases. Keep backend-specific imports in backend-specific modules and report unsupported combinations explicitly.

### 5. Run local gates before packaging

Run the gates in this order and stop at the first failure.

1. **Static gate**. Check Python syntax, imports, formatting, shell syntax, and the project checks required by `AGENTS.md`.
2. **Build gate**. Execute `bash build.sh` in the target environment, install the produced wheel into a clean environment, and verify `import cann_bench` plus the exact exported signatures.
3. **Correctness gate**. Run every public case against `golden.py` or an independent PyTorch reference. Include non-aligned dimensions, small and large shapes, extreme and zero values, all supported dtypes, and every branch in the contract. Check shape, dtype, finite values, device, mutation, and gradients when applicable.
4. **Performance gate**. Warm up separately from measured iterations. Synchronize the NPU before reading results and before stopping a timer. Separate compilation, allocation, host dispatch, kernel execution, and synchronization when the task permits. Repeat enough times to identify unstable cases and keep the raw per-case measurements.
5. **Package gate**. Build the ZIP in a temporary directory, run the package validator, inspect the normalized tree, and compute the ZIP SHA-256. Do not upload a package that has not passed all earlier gates.

Use `python scripts/validate_submission.py submission.zip` from this skill for deterministic archive checks. Read [the delivery reference](references/cannbench-delivery.md) for the current layouts, rule identifiers, and scoring fields.

Run `python .agents/skills/cannbench-operator-workflow/scripts/validate_skill.py` before committing changes to this skill. It checks the skill metadata, local references, executable checker, and valid or invalid ZIP fixtures without contacting CANNBench. Run the same command with `--archive submission.zip` before uploading a package.

The repository baseline package can be checked with the following commands. They create the ZIP outside Git and keep build caches out of the archive:

```bash
python kernelbench/tools/build_cannbench_submission.py --output /tmp/cannbench-level1-level2.zip
python .agents/skills/cannbench-operator-workflow/scripts/validate_submission.py /tmp/cannbench-level1-level2.zip
python .agents/skills/cannbench-operator-workflow/scripts/validate_skill.py --archive /tmp/cannbench-level1-level2.zip
pytest -q kernelbench/tests/test_level1_level2.py
python kernelbench/tools/benchmark_level1_level2.py --device cpu
```

### 6. Create an auditable run record

Keep run records outside the source package and do not commit them by default. A useful record contains `environment.json`, `task.json`, `source.json`, `build.log`, `correctness.json`, `performance.json`, `benchmark-meta.json`, `job.json`, `logs.json`, `artifacts.json`, and `decision.md`. Redact secrets and user data before saving. Preserve the input contract, source commit, package hash, command lines, failed cases, and the reason for keeping or rejecting the result.

If the repository policy excludes JSON, CSV, or logs from Git, keep them in the local run directory and summarize only the decision and reproducibility details in Markdown.

### 7. Submit only when authorized

Before an external submission, confirm the benchmark slug and accepted version, target hardware, selected operator names, job tag, privacy setting, aggregation code, and quota impact. Prefer a private submission while validating a new pipeline. Use the configured CLI or MCP integration, not an invented endpoint or an old leaderboard API. Send credentials only through the documented authentication mechanism.

Record the real response, including `job_id`, package SHA-256, selected fields, and submission time. Do not retry a submission merely because the response is slow. First query the job and current quota. If the service returns a validation error, fix the archive or fields. If it returns a build or correctness error, reproduce the failing stage locally before changing performance code.

### 8. Poll, diagnose, and close the job

Poll the job at a bounded interval until a documented terminal state. Treat `succeeded`, `validation_failed`, `prepare_failed`, `compile_failed`, `correctness_failed`, `performance_failed`, `archive_failed`, `timed_out`, `infra_error`, `canceled`, `cancelled`, and `failed` as terminal states. Save the job summary, logs, artifacts index, stage summary, score configuration, and per-operator results. Do not call a queued job successful and do not infer a score from a partial log.

Diagnose by stage. Archive or schema failures belong to packaging and contract adaptation. Prepare or compile failures belong to dependencies, toolchain, or build layout. Correctness failures belong to the contract, reference, dtype, shape, or synchronization path. Performance failures belong to measurement conditions, slow cases, host dispatch, tiling, memory movement, or an unsuitable route. Keep failed evidence and do not replace it with a later passing result without explaining the change.

### 9. Compare results and decide the next change

Compare only jobs with the same benchmark slug, accepted version line, target hardware, operator, case set, and compatible score profile. Read precision pass rate before performance. Use the exact `perf_metric`, hardware baseline, equation variant, weights, caps, and score fields from the job metadata. A CANNBench performance score is not the same as a raw speedup, and an aggregate scheme score is not an operator score.

For a new optimization, change one meaningful variable where practical, keep the previous package available, and compare per-case latency, tail latency, correctness, memory, build time, and package size. Keep a regression when it exposes a scheduling or measurement issue. Use the next experiment to distinguish host overhead, kernel time, layout cost, synchronization, and input-shape sensitivity instead of optimizing an aggregate number blindly.

## References

- [CANNBot toolkit and local validation](references/cannbot-toolkit.md) for plugin selection, Knowledge retrieval, environment checks, and run-record contents.
- [CANNBench delivery and scoring](references/cannbench-delivery.md) for ZIP rules, submission fields, terminal states, score interpretation, and comparison rules.
- [Project CANNBench workflow guide](../../../kernelbench/docs/cannbench_workflow_guide.md) for the repository's detailed examples.
- [Project CANNBench CLI guide](../../../kernelbench/docs/cannbench_cli_guide.md) for the current CLI examples.
- [Project CANNBench submission validation](../../../kernelbench/docs/cannbench_submission_validation.md) for the platform's archive checks.
