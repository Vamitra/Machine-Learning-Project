# Project Guidelines & Conventions

## Code Quality & Architecture
- **Avoid Redundant Defensive Checks**: Do not add defensive `None` checks, fallbacks, or redundant conditionals when the methodology or pipeline architecture guarantees a value is always computed and passed. Rely on invariants established by the calling code rather than introducing clutter.
- **Group Similar Functions**: When modifying a file, group similar or related functions together to maintain logical organization and readability.
- **Fail-Fast Domain Validation**: Validate critical mathematical or domain preconditions early with explicit exceptions (e.g., `raise ValueError(f"Temperature tau must be positive, got {tau}")`) rather than letting invalid data propagate silently.
- **No Hardcoded Magic Numbers**: Avoid magic numbers or hardcoded report filenames in mathematical and evaluation logic; configure parameters and filenames in `config.py` and reference them via `C.<PARAM>` (including as default parameter values).
- **Prefer Third-Party Implementations**: Prefer functions from major third-party libraries over custom implementations when available, unless a project-specific implementation detail warrants a custom implementation.
- **Minimal Signatures & Delayed Computation**: Keep function signatures minimal by passing configuration or report containers (e.g., `AuditConfig`, raw loaded dicts/DataFrames) rather than unpacking them into multiple scalar arguments, and delay loading or deriving variables until the deepest function where they are needed.
- **No Unused Return Values**: Omit return values (annotate `-> None`) on functions whose results are not used by callers (e.g., `run_*` orchestrators and `save_*_reports` helpers).

## Vertical Spacing & Empty Line Placement
- **Top-Level Definitions**: Maintain exactly two blank lines between top-level classes and functions (PEP 8 standard).
- **Import Block Separation**: Place exactly one blank line between import groups, and exactly two blank lines after the final import block before code definitions.
- **Section Comment Banners**: Precede major functional section comments (e.g., `# Section Name`) with two blank lines, and place zero blank lines between the banner and the following function definition.
- **Pre-Return Empty Line**: In multi-statement functions, place a single blank line immediately before the final `return` statement to visually detach the return payload from computation.
- **Internal Semantic Paragraphing**: Separate distinct algorithmic phases inside functions with a single blank line (e.g., input extraction -> array transformations -> metrics calculation -> payload construction).
- **Pre-Block Separation**: Place a blank line before indented blocks (`if` statements, loops, `with` contexts) when preceded by another statement at the same indentation level.
- **Post-Block Separation**: Place a blank line after multi-line indented blocks (loops, `with` contexts, optimizer iterations) when followed by another statement at the same indentation level.
- **Multi-Line Collection Separation**: Place a blank line before and after multi-line dictionary and array/list constructions when preceded or followed by another statement at the same indentation level (no leading/trailing blank line at the start or end of a block or function).

## Formatting, Wrapping & Delimiters
- **Trailing Commas**: Always use trailing commas on multi-line function parameters, argument lists, dictionary literals, lists, and tuples to minimize git diff churn.
- **Closing Delimiters**: Place closing brackets, braces, and parentheses (`]`, `}`, `)`) on a new line matching the indentation of the initiating statement.
- **Multi-Line Comprehensions**: When comprehensions exceed standard line width, split the mapping expression and iteration clause across separate lines with 4-space indentation.
- **Compound Conditionals**: Enclose multi-line boolean conditions in parentheses with operators (`and`, `or`) placed at the start of continued lines.
- **Compact Positional Calls**: When passing variables whose names match the callee's parameter names in order (e.g., `fn(cfg, candidates)` instead of `fn(cfg=cfg, candidates=candidates)`), pass them positionally on a single line rather than wrapping redundant keyword arguments across multiple lines.

## Imports & Module Layout
- **Import Grouping**: Group imports in standard PEP 8 order separated by single blank lines:
  1. Standard library (`argparse`, `dataclasses`, `pathlib`, `typing`, `pickle`)
  2. Third-party packages (`numpy`, `pandas`, `sklearn`, `scipy`, `torch`)
  3. Local project imports (`import config as C`, `wbcommon`, `dataset`, `eval`)
- **Config Alias**: Always import the project configuration module as `import config as C`.
- **Clean Project Imports**: Enclose multiline imports from project modules in parentheses, formatted cleanly across lines.

## Type Annotations & Data Modeling
- **Type Hints**: Annotate function arguments and return types in pipeline scripts (using `typing` primitives such as `Dict`, `List`, `Tuple`, `Any`, and NumPy types like `np.ndarray`).
- **Context Dataclasses**: Bundle related evaluation splits, mappings, environments, and feature dictionaries into `@dataclass` containers (e.g., `ValidationContext`, `HeldOutContext`, `ProbeConfig`, `AuditConfig`) to avoid passing long parameter lists between functions. Use `@dataclass(frozen=True)` for immutable configurations.
- **Docstrings**: Provide concise, single-line docstrings in triple double quotes (`"""..."""`) for functions and dataclasses describing their core intent.

## Naming & Domain Terminology
- **Naming Style**: Functions and variables use `snake_case`. Private or internal helper functions should be prefixed with a leading underscore (e.g., `_build_candidate_rows`, `_binarize_environment_assignments`).
- **Constants & Hyperparameters**: Global constants and hyperparameters should be uppercase (`UPPER_SNAKE_CASE`) or referenced via `C.<PARAM>`.
- **Domain Variable Abbreviations**: Follow standard project abbreviations across scripts:
  - `wga`: Worst-group accuracy
  - `bal_acc` / `acc_bal`: Balanced accuracy
  - `acc`: Standard accuracy
  - `cand` / `candidates`: Candidate probe head dictionary or list of dictionaries
  - `rep`: Representation name (e.g., `"final"`, `"intermediate"`)
  - `sel` / `selections`: Model selectors or selection records
  - `ref` / `f_star`: Reference candidate / oracle model
  - `ctx`: Context dataclass instance
  - `feats`: Features container or `EvalFeatures` object
  - `orig` / `swap`: Original vs. swapped (counterfactual) features or predictions
  - `sflip`, `sjs`: Spurious flip rate and spurious Jensen-Shannon divergence

## Pipeline Structure & CLI Conventions
- **Lifecycle Organization**: Structure pipeline scripts in a standard lifecycle order:
  1. Low-level calculation and metric helper functions
  2. Context and data preparation (`build_<phase>_context`)
  3. Evaluation and candidate processing (`evaluate_*`, `collect_*`, `select_*`)
  4. Reporting and persistence (`save_<phase>_reports`)
  5. Top-level pipeline orchestrator (`run_<phase>`)
  6. CLI execution wrapper (`main()` guarded by `if __name__ == "__main__": main()`)
- **CLI Standard**: Use `argparse.ArgumentParser` with kebab-case arguments (`--encoder`, `--val-split`, `--audit-mask-type`). Restrict arguments using `choices` tied to shared constants (e.g., `ENCODERS`, `VAL_SPLITS`) and pull defaults directly from `C.<CONFIG_NAME>`.
- **Selective CLI Arguments**: Only add command line arguments for major variables based on what the function is trying to study or generate. Avoid adding command line arguments for parameter values that would probably be encoded in the configuration file. If unsure, ask.

## Performance, Vectorization & Determinism
- **Vectorized Operations**: Prefer NumPy vectorized computations and broadcasting over iterative Python loops for evaluation metrics and resampling (e.g., vectorized stratified bootstrap resampling).
- **Single-Pass Inference**: Minimize model forward passes by running `predict_proba` once on feature matrices and reusing probabilities to compute predictions and audit metrics.
- **In-Memory Evaluation Caching**: Cache repeated evaluation calls on the same candidate and split using in-memory dictionary caches (e.g., `e2_eval_cache`).
- **Deterministic Tie-Breaking**: When selecting candidates using `max()` or `min()`, include index tie-breakers in the key (e.g., `key=lambda i: (metric[i], -i)`) to guarantee deterministic results.
- **Explicit Random Seeds**: Pass explicit random seeds via `C.<SEED>` to `np.random.default_rng(seed)` or `torch.manual_seed(seed)` to ensure reproducibility.

## Reporting, Persistence & Serialization
- **Configuration Output Folders**: Separate outputs by configuration using nested folders (e.g., `C.REPORT_DIR / cfg.encoder / cfg.val_split / cfg.audit_mask_type` via `dataset.report_dir_path(cfg)`), and reference report filenames via `config.py` constants (`C.CANDIDATES_FILENAME`, `C.SELECTIONS_FILENAME`, `C.EVAL_SUMMARY_FILENAME`, `C.CONTROLS_FILENAME`).
- **Common Report I/O Helpers**: Use generic `dataset.py` helpers (`save_report_json`, `save_report_csv`, `load_report_json`, `load_report_csv`) backed by `wbcommon.write_json` and `wbcommon.write_csv` (which assume `pd.DataFrame` for CSVs and create parent directories automatically). Keep report loaders raw (returning dicts or `pd.DataFrame` as-is) and perform any task-specific extraction in the calling script.
- **Avoid Redundant Data Export**: Avoid exporting the same data from different files in the pipeline, unless they are needed for identification purposes (i.e. a string/number identifier or a unique configuration). Use `asdict(cfg)` for `"config"` payloads in serialized reports.
- **Native Scalar Serialization**: Explicitly cast NumPy scalar types to Python native types (`float(...)`, `int(...)`, `str(...)`) before storing in dictionaries for JSON serialization.
