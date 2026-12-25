# Coding style

This document describes the coding style for human contributors and AI agents working on Triton, TileLang, and CATLASS kernels for Ascend NPUs.

## Principles

Write clean, professional, maintainable code. Match the surrounding codebase's conventions
where they exist; where they don't, follow these rules.

The overriding goal is simplicity: fewer, smaller files and fewer functions. Avoid
speculative generality.

Naming clarity is part of that bar, not a polish pass. A reader must know the
unit of every name without opening the function body. Field jargon and short
forms do not meet it. The NAMING section below is the rule.

Imports are part of that bar too. A name used by a module is imported at
module scope, where a reader can see it. An import inside a function is not
a way to defer a heavy dependency or to paper over a cycle. The IMPORTS
section below is the rule.

## SIMPLICITY & NON-DUPLICATION

- Introduce a helper, wrapper, or abstraction layer only when it is used at least
  twice (≥2 call sites) now and genuinely clarifies the call site.
- Don't reinvent what stdlib or an already-imported dep provides (`itertools`, `functools`,
  `collections`, `pathlib`, `dataclasses`, `pydantic`, `torch.nn.functional`). A 3-line
  wrapper around `lru_cache` is noise.
- Don't pre-extract `_helper`/`_impl` for "cleaner main flow" unless it's reused at
  least twice (≥2 call sites) or too long to read in one screen. A 60-line
  top-to-bottom function beats three 20-line `_step_one/_two/_three` called once each.
- Don't add interfaces/base classes/registries/plugin systems before a second concrete
  implementation exists. Two cases first, then abstract.
- Reuse alone is not enough to justify a trivial helper: inline a short operation
  used only once (1 call site) when extraction adds indirection without clarity.
  Keep nested callbacks local when their scope or captured state requires it.

## LANGUAGE & COMMENTS

- English only: comments, docstrings, log strings, CLI help. (User-facing translatable
  strings go through i18n — not this rule's concern.) If the repo is non-English, match it.
- A prose paragraph is one line. Break the line only when the paragraph ends, including in Markdown documentation. Do not wrap in the middle of a sentence.
- Comments sparse, one-line, only for the genuinely non-obvious. Restating code is noise.
- Comments must be self-contained and explain _why_, not _how_ or _what_. Don't narrate
  what a code block does or how it does it — the code already shows that. But only document
  the "why" when specific codes are hard to understand without the context of the comments.
  Avoid verbose "why" rationale in comments.
- Preserve license/copyright notices and concise upstream attribution.
- Sign non-obvious/note comments with the author's name: `# note (name): ...`.
- No backticks in Python comments or docstrings. Identifiers stay in plain
  text: `"""Valid frame counts after the encoder's stride-2 conv2."""`
  is correct; wrapping the name in double backticks is not.
- NO process markers: no ★, `# P1`, `# [FIX]`, `# TODO` without a ticket, `# === SECTION ===`
  banners.
- NO provenance leakage: never name other repos/upstream/"the closed source" in source.
- Docstrings: Google-style, 1-3 lines. Args/Returns only when non-obvious. One short module
  docstring per file.
- Do not add opening comment blocks or lengthy explanations after class definitions.
  Use the short module docstring and brief explanations where needed.
- A long-term workaround gets a one-line comment naming the constraint.
- `# noqa: <code>` allowed with a reason; bare `# noqa` is not.

## NAMING

- Classes PascalCase; functions/variables snake_case; constants UPPER_SNAKE.
  Preserve language-defined special methods such as `__init__`.
- **Do not prefix names with `_` by default.** A leading underscore is the
  exception, not a habit or a "this is internal" badge. It is not a marker
  for "used only in this class", "used only in this file", "set in
  `__init__`", or "not part of the HTTP API". Use `_` only when the name
  must stay invisible to every caller outside its defining class or module
  — a helper that would be a mistake to call from anywhere else.
  Attributes other methods of the same class read are public: `is_ragged`,
  never `_is_ragged`. Module-level constants are public UPPER_SNAKE:
  `FA3_PAGE_SIZE`, never `_FA3_PAGE_SIZE`. Boolean names already start
  with `is_` / `has_` / `should_` / `can_`; do not add a second underscore
  in front. Public functions, variables, and constants must not have a
  leading underscore.
- **Name the unit, in full words. This is a hard requirement.** Every
  parameter, local variable, function, method, class, and type alias must
  say which physical unit it is. A reader must know that unit without
  reading the body, a comment, or another file. A name that is only clear
  after you already know the algorithm is the wrong name. Familiar field
  shorthand is not an exception: if the short form hides the unit, expand
  it. The same value keeps one name at every function it passes through.
- Write the full word. Do not clip a word, glue an initialism together, or
  use a generic role when the unit is known.
  Wrong: `op`, `SessionOp`, `rid`, `seq`, `cmd`, `ctx`, `req`, `fn`, `cb`,
  `tmp`, `data`, `info`, `item`, `obj`, `handler`, `manager`, `cu_seqlens`,
  `spks`, `cond`, `token_len`, `token_lens`, `prompt_feat`, `feat`, `dev`,
  `key`, `args`, `h`, `c`.
  Right: `operation`, `SessionOperation`, `request_id`, `sequence`,
  `session_operation`, `session_context`, `request`, `request_compute`,
  `session_hooks`, `cumulative_sequence_lengths`, `speaker_embeddings`,
  `mel_conditioning`, `token_lengths`, `prompt_mel`, `predicted_mel`,
  `resolved_device`, `reference_key`, `angles`, `hidden_states`,
  `timestep_embedding`.
  `cu_seqlens` is the prefix sum of per-sequence lengths, so it is
  `cumulative_sequence_lengths`. `spks` is `speaker_embeddings`. `cond` is
  not a unit: mel prompt features are `mel_conditioning`, and the AdaLN
  input is `timestep_embedding`. `token_len` / `token_lens` are
  `token_lengths`. A cache key for a speaker reference is `reference_key`,
  not `key`.
- Single letters only for loop indices (`i`, `j`) or math symbols that are
  the quantity (`x`, `y`, `t`, and established symbols such as `mu`, `q`,
  `k`, `v`, `dt`). A letter that stands for a role (`h` for hidden states,
  `c` for conditioning) is not math. Do not append `T` to invent a type name.
- Do not rename a name that is the external contract. Keep a checkpoint or
  YAML constructor key (`inference_cfg_rate`, `spk_embed_dim`), a state-dict
  module attribute, and a callee's parameter when you only pass it
  (`speech_feat=`). Rename your own local and your own parameter.

## TYPING & SIGNATURES

- Full type hints on every function, method, and attribute. Annotate parameters
  and return types. One syntax only: `X | Y`, `list[int]`, `dict[str, int]`,
  `X | None`. Do not introduce `Optional` or `Union`.
- Either `requires-python >= 3.10` (native `X | Y`) or `from __future__ import annotations`.
  A quoted annotation is only a forward reference inside the same class
  (`"ModelConfig"`). Do not quote a name to avoid importing it.
- Do not use `if TYPE_CHECKING:`. It hides imports from runtime and from
  pre-commit. Import the name at module level. If that import would be
  circular, define the dataclass in the module that constructs the value
  and import it from there. Do not add a module whose only job is to hold
  that type, and do not replace it with an anonymous tuple of the fields.
- Closed value sets → `Literal[...]` or `Enum`, not bare strings in comparisons.
- No mutable function defaults: `def f(x=[])`/`= {}` are bugs. Use a `None` sentinel.
- Every annotation names a concrete type: a dataclass, TypedDict, NamedTuple,
  Enum, `Literal`, or a union of those. A reader must be able to see the
  fields, the element types, and the return type. Parameterize every
  container (`dict[str, int]`, `list[TokenId]`, `tuple[torch.Tensor, torch.Tensor]`).
  This includes model and decoder types, structured values, and resource handles.
- Vague types are banned in annotations, aliases, and casts. They disable
  checking and hide the real contract. Do not write any of these, including
  under `typing` or `collections.abc`:
  `Any`, `AnyStr`, `object`, `Callable`, `TypeVar`, `Generic`, `ParamSpec`,
  `Concatenate`, `TypeVarTuple`, `cast`, `Optional`, `Union`,
  `dict[str, Any]`, `list[Any]`, `tuple[Any, ...]`, `Sequence[Any]`,
  `Mapping[str, Any]`, `Iterable[Any]`, `Coroutine[Any, Any, T]`, `type[Any]`.
  Bare `dict`, `list`, `tuple`, `set`, `Mapping`, `Sequence`, `Iterable`,
  `Iterator`, and `Collection` are the same failure. A coroutine that does
  not yield is `Coroutine[None, None, Concrete]`, with `Concrete` named.
  Wrong: `def append(self, state: object, emit: Callable[[TimedChunk], None]) -> Any`.
  Right: `emit` is a `ChunkEmitter` Protocol whose `__call__` takes `TimedChunk`
  and returns `None`, and `append` returns `StagePayload`.
- A callback is a `Protocol` whose `__call__` names each parameter and the
  return type. Do not recover an erased signature with `*args` or `**kwargs`.
  If two wrapped functions do not share one parameter list, write each one
  separately and name its parameters. Do not use `TypeVar` to connect a
  stored value to a later parameter. If callers do not share one type, the
  code that creates the value keeps it and names that type. The shared
  signature does not accept it.
- The only `object` exception is an untrusted boundary: decoded JSON, a wire
  dict, or a raw request body. That parameter may be `object` or
  `Mapping[str, object]`. The next use narrows it with `isinstance` before
  reading a field, and does not pass the `object` onward. Do not use `cast`
  or `# type: ignore` in place of that narrowing.
- Do not accept a parameter only to immediately delete it to silence type or lint
  checks, such as starting a function with `del request_id`. Remove unnecessary
  parameters and update callers. If an established interface requires an unused
  parameter, preserve the contract and make that constraint explicit rather than
  pretending the parameter is used.

## DATA STRUCTURES

- Internal value objects (config, messages, state): `@dataclass`, prefer `kw_only=True`;
  mutable defaults via `field(default_factory=...)`.
- Cross-boundary schemas (API req/resp, untrusted input, needs validation): `pydantic.BaseModel`.
  Don't hand-roll validators pydantic gives free.
- Don't mix the two for one concept. Pick per role, not per mood.
- Remove a mapping entry with `mapping.pop(key)`. Do not write `del mapping[key]`.
  `del` also deletes names and attributes, so the statement does not say that
  an entry is leaving a mapping. `pop` names the mapping and the key.

## FILE STRUCTURE

- File > ~400 lines → extract a module. But a 30-line file holding one `_helper` called once
  is also wrong — merge it. Related functions belong together; one concern per file
  does not mean one function per file.
- One entry-point mechanism per repo (hydra/argparse/fire/`[project.scripts]`). `if __name__
== "__main__"` only in entry-point modules, never library modules.
- Module-level side effects (env mutation, global state, `setup_root`, resolver registration)
  only in entry-point modules. Library imports must be side-effect-free.
- No dead code: unreachable branches, commented-out blocks, stale TODOs,
  "kept for later" stubs.

## ERROR HANDLING & MATURITY

- `assert` for internal invariants (shapes, device, dtype, preconditions you control) — fail
  fast, loud, consistently across sibling modules.
- `raise ValueError/RuntimeError/FileNotFoundError` for user input / environment errors.
- No bare `except:`. No `except Exception as e: pass`. Catch specific exceptions; if broad,
  log with a reason or re-raise.
- Maturity progression — this matters:
  - Prototyping: try/except around the call you don't yet trust is fine.
  - Mature: remove debugging-only guards and workarounds once the contract is
    established. Keep necessary error handling, trust internal invariants, and
    let unexpected failures surface as stack traces.
  - Review: every try/except and defensive `if` must answer "what breaks if I delete this?"
    If the answer is "nothing, it was for debugging" — delete it.
- Do not wrap large blocks in `try/except` to guard against speculative, extremely
  unlikely failures. Handle errors that realistically occur on the main execution
  path; let unexpected failures surface.
- Do not turn execution failures into fabricated successful outputs. When a
  function guarantees a return type, use its result directly instead of adding
  impossible `None` checks or redundant type coercion. Validate genuinely untrusted
  results at their boundary instead of weakening an established internal contract.
- Access fields on known types directly. Do not use `getattr` defaults or `hasattr`
  probes to hide missing required attributes, or catch attribute errors for
  operations guaranteed by the interface. Missing required attributes should fail
  visibly rather than trigger a search for alternate fields or fallback defaults.

## CONTROL FLOW

- Validate inputs and preconditions before the main logic. Organize conditions
  into mutually exclusive if/elif/else branches where appropriate.
- Prefer clear branches and early returns over deeply nested code. Do not add a
  redundant `else` or `else: pass` when the other branch has no work to do.

## LOGGING

- This repo uses stdlib `logging`. Configure once; don't introduce a second logging library.
- One logger per module: `logging.getLogger(__name__)`.
- Keep messages terse. No manual `[Info]`, `[Warn]`, or `[step N]` prefixes;
  use the logger's level and context fields.
- `print` only for CLI output the end user reads (`--help`, visualization, `__main__` demo).
  Runtime info — even debug — goes through the logger.
- Always use f-strings, including in log calls. Do not use %-style interpolation:
  `logger.info(f"Loading {repo_id} config={config_name} split={split}")`.

## CONFIG & MAGIC VALUES

- No hardcoded URLs, absolute paths, or hostnames. Required deployment values must
  come from validated configuration, without embedded machine-specific defaults.
- Replace unexplained magic numbers with named constants at module scope.
- Empirical constants named + provenance comment: `DECODE_TOKS_PER_SEC = 6.7  # measured on H20`.
- Use one config mechanism, following the repository's existing choice (Hydra /
  argparse+yaml / dataclass / env). If none exists, pick the lightest that fits.
  Do not stack config dataclasses,
  YAML loaders, validators, and CLI overrides when argparse + dict would do.
- Do not ship a YAML file that is "documentation only" and never loaded.
- Define a constant used by only one module in that module; do not create a
  cross-file import solely for it.
- Parameters flow top-down. A default owned by the public kernel wrapper or its
  configuration is written once and passed down. Do not re-declare the same
  value in the wrapper, autotune configuration, and kernel implementation.
  Tuning parameters should have one clear owner and remain reproducible.

## IMPORTS

- Group: stdlib / third-party / local, blank-line separated, alphabetical within group.
- Manage import paths consistently at the project level. Don’t patch sys.path ad hoc in individual files.
- Import at module scope by default. Do not import inside a function merely to
  hide a circular dependency. Lazy imports are acceptable for optional hardware
  backends such as torch_npu, Triton, TileLang, and CATLASS, provided a missing
  dependency produces a clear error when that backend is used.
- If two modules would import each other, break the cycle so both imports
  stay at the top of the file. Do not move one of them into a function, and
  do not park one after a class: the other import order still fails while
  that module is half-initialized. Put a dataclass in the module that
  constructs it, and return that type. The higher module imports the
  dataclass. It does not define the dataclass in a module the lower one
  would have to import. Do not use `if TYPE_CHECKING:` to keep an import
  "type-only" or to silence pre-commit.
- For repository-internal imports, import from the defining module using the full
  package path, such as `from xxx.yy.zzz import kkk`, rather than through
  `__init__.py`. Keep package re-exports minimal and define an explicit
  `__all__`; no wildcard imports. For third-party libraries, prefer their
  documented public import paths (e.g. `from pydantic import BaseModel`).
- Keep backend-specific imports inside `ascendkernel/triton/`,
  `ascendkernel/tilelang/`, and `ascendkernel/catlass/`. Importing the top-level
  package must not require every optional backend. Share utilities only when
  they are genuinely backend-independent.

## ASCEND KERNEL CONTRACTS

Every public kernel wrapper must document or make explicit:

- Supported shapes, dimension constraints, dtypes, layouts, and device requirements.
- Whether inputs may be mutated and whether outputs are newly allocated.
- Alignment, contiguity, broadcasting, and accumulation-precision assumptions.
- Backend and CANN version requirements when they affect compatibility.

Validate unsupported user inputs at the Python boundary with clear exceptions.
Use assertions for internal kernel invariants, not user-input validation. Keep
validation that affects hot-path performance outside the inner kernel. Do not
silently substitute a CPU implementation when an NPU backend is unavailable.

## NUMERICAL CORRECTNESS

- Compare against an independent reference implementation, normally PyTorch
  with a well-defined accumulation dtype.
- Use tolerances appropriate to dtype, operation, accumulation order, and input
  scale. Never copy tolerances between kernels without justification.
- Test small, boundary, and representative shapes, including dimensions not
  divisible by block or tile sizes.
- Cover every advertised dtype and layout. Explicitly test rejection of
  unsupported cases.
- Include non-finite or denormal inputs only when their behavior is part of the
  contract.
- Seed random inputs when reproducibility matters. Avoid expected values that
  duplicate the implementation formula.
- Synchronize the device before transferring or comparing outputs.

## PERFORMANCE AND BENCHMARKING

- Benchmark through the same public wrapper users call, and state any excluded
  setup or allocation costs.
- Warm up compilation and caches before measuring. Do not include first-call
  JIT compilation in steady-state timings unless cold-start latency is the
  metric.
- Synchronize the NPU before stopping host timers, or use device events
  correctly. Asynchronous launches without final synchronization do not produce
  a valid timing result.
- Report backend, Ascend device, CANN and framework versions, shape, dtype,
  layout, tuning parameters, warmup count, and iteration count.
- Use fixed inputs and sufficient repetitions. Report a robust statistic such
  as median, and include variability when results are noisy.
- Compare against a meaningful baseline at identical shapes and dtypes. Never
  claim a speedup from unsynchronized or differently configured runs.
- Keep benchmark thresholds out of ordinary correctness tests. Performance
  regressions need controlled, repeatable measurements.

## BACKEND GUIDANCE

### Triton

- Keep tensor indexing, masking, and boundary handling explicit. Test partial
  tiles.
- Name meta-parameters consistently and keep autotuning search spaces bounded
  and reproducible.
- Ensure autotune keys include every shape or layout property that changes
  specialization.
- Avoid unsupported implicit dtype conversions; make accumulation and output
  dtypes explicit.

### TileLang

- Keep tile sizes, pipeline stages, memory scopes, and synchronization
  assumptions visible in the implementation.
- Document layout transformations and alignment requirements.
- Validate both compilation and execution for every advertised TileLang and
  CANN combination.

### CATLASS and C++

- Follow the surrounding CATLASS style for templates, namespaces, formatting,
  and build integration.
- Prefer standard C++ and CATLASS primitives over duplicate local utilities.
- Keep host/device boundaries, tensor descriptors, alignment, and workspace
  ownership explicit.
- Do not add generated binaries, profiler output, or build directories to
  version control.

## TOOLING

- This repository already configures linting, formatting, and other checks in
  [.pre-commit-config.yaml](../../../.pre-commit-config.yaml). Run
  `pre-commit run --all-files` before completing a change, together with the
  relevant `ruff` and `pytest` checks.
- Run NPU correctness tests and benchmarks on the target device when available.
  If hardware or a backend is unavailable, state that limitation explicitly
  instead of treating static checks as kernel validation.

## TESTS

- Every test case answers "which future diff turns this red?" If the only
  answer is an edit to the test itself, delete the case.
- A case exists for one of three reasons: a bug that happened (it fails on
  the pre-fix code, and its docstring states the bug in black-box terms), a
  derived property (boundary math, an invariant, ordering, round-trip, graph
  output equal to eager), or bookkeeping that is easy to forget (registry
  completeness, a field's lifecycle, a branch that must not fire, a value
  copied from an outside spec).
- These do not belong: a default or constant read back with no consumer, an
  expected value that restates the code's formula, library or Python
  behavior, a case that exercises only its own fake, and a check whose
  failure cannot be traced to one diff, such as a speed claim or a stress
  loop. A race case forces the interleaving deterministically (an event, a
  barrier, `sleep(0)` scheduling), never with a timed wait.
- Mock an external or slow boundary only when the assertion still checks a
  result, a state change, an output or an error. Counting calls to a real
  operation, wrapped rather than replaced, is fine when skipping that work
  is the contract.
- One strong case beats several weak ones. Fold repetitive cases into one
  parametrized case, and keep a row only if it guards a failure no other row
  guards. A case is redundant only when another case makes the same
  assertions on the same input; running the same lines is not enough.
  Before deleting a case, name the regression it would let through.
- Do not weaken a case to make it pass or run faster: no dropped assertion,
  no stubbed code under test. A changed contract gets a rewritten case, and a
  tolerance widens only after the inputs are seeded, from a measured
  distribution.
- Fakes and fixtures that several test files share live in
  `tests/fixtures/`; a test file never imports another test file.
- Test the public contract (inputs → outputs), not internal layout.
  Do not snapshot helper tuples, page tables, prefix sums, or other
  encodings that can change without changing behavior. A representation
  refactor that preserves the caller's result should not break tests.
- Do not add a new test file for one case that belongs next to the
  existing suite. Put NPU or optional-backend cases on the same module
  with a marker; skip only when that backend is genuinely unavailable. A case
  that needs Ascend hardware carries `pytest.mark.npu`, or no CI lane runs it.
  Performance benchmarks carry `pytest.mark.benchmark` and are not correctness
  tests.
- Test actual failure contracts and supported fallback paths;
  do not add tests solely to preserve speculative recovery scaffolding.
