# Development Guide

Use this guide for authorized development work alongside applicable `AGENTS.md` instructions. Read it at the start of a development task; design discussions alone do not authorize implementation.

- [Collaboration and Workflow](#collaboration-and-workflow)
- [Architecture and Design](#architecture-and-design)
- [Implementation](#implementation)
- [Testing and Verification](#testing-and-verification)
- [Git and Delivery](#git-and-delivery)

## Collaboration and Workflow

### Working Principles

- Use repository test entry points and application-owned test APIs for automated verification. Record native interactions that require manual verification as unexecuted until observed.
- Think from first principles: start from real requirements, code facts and verification results. Discuss an unclear goal with the user before implementing it.
- Use checked-out code and verification results to establish what exists; use confirmed requirements and architecture decisions to establish what should exist. Documentation does not prove implementation, and existing code does not override agreed requirements.
- For investigation requests, diagnose before making unauthorized changes. Use code, logs and runtime evidence to separate confirmed causes from hypotheses. An implementation or fix request authorizes changes within its scope.
- Keep changes focused, preserve unrelated local modifications and do not independently restore removed modules or internal dependencies.
- Read Markdown when relevant to the task, including applicable instructions, requirements and architecture decisions. Describe only existing functionality, commands and files as implemented; label planned behaviour as requirements.
- Read target files in full before editing and check current constraints. For broad changes, investigations and audits, inspect relevant files and interacting paths, not just search snippets. Follow applicable ancestor `AGENTS.md` files and the nearest guidance.
- 以后修改该文件前，先说明拟改内容和理由，经我同意后再改。
- PR 标题、分支名、commit 标题、文件名和函数名均应按其实际功能或定位命名，不应以版本号命名。

### Conversational Style

- Explain non-trivial designs and problems as: problem, concrete example or short trace, then solution. Explain why the solution is necessary and distinguish it from optional complexity.
- Prefer concrete behaviour and small illustrations over abstract summaries, dense terminology or unexplained lists of changes.

### Change Workflow

1. **Inspect.** In a Git repository, check status, configured remotes and recent changes.
2. **Clarify unresolved plans.** Before implementing a development task, review its task card, requirements and architecture decisions for unresolved solution questions. If any remain, explicitly present them to the user, explain the relevant options, trade-offs and recommendation, and discuss and confirm the decisions before starting the task's implementation. A request to start development does not resolve unspecified choices; do not silently fill them in or write them into the spec as agreed decisions. Read-only investigation may continue to support the discussion. Reuse decisions already confirmed by the user without asking again.
3. **Check the spec.** Update new or changed contracts before implementation: product rules, state owners, interfaces and acceptance scenarios. Follow existing documentation conventions when creating directories within scope. Restoring specified behaviour requires regression verification; edit the spec only if missing or ambiguous. Discuss requirement changes rather than rewriting the spec to justify existing code.
4. **Explain the design.** Follow existing boundaries and local patterns. Explain design and compatibility impacts before changing public APIs, architecture, storage or security boundaries.
5. **Implement together.** Update affected contracts, meaningful tests and guides with the code. Update `AGENTS.md` only for changes to development commands, module boundaries or lasting constraints, not as a change log. Remove obsolete instruction and skill references when removing functionality.
6. **Verify and report.** Run appropriate checks and review the final diff. Report commands, results, failures and untested environments accurately. Follow [Git and Delivery](#git-and-delivery) authorization rules.

When the user explicitly chooses implementation first with verification at a stage boundary, that workflow overrides per-task test execution and verification timing for the named stage. Per task, clarify unresolved decisions, refine owning contracts, and implement production code together with meaningful contract tests, required fixtures and maintained test entry points. Defer test execution, test-driven diagnosis and fixes, regression execution, traceability mapping and evidence preparation to stage closeout; test writing is not deferred. Do not initiate build/typecheck/test runs as substitute per-task verification. Preserve existing tests and evidence. Keep a brief task status and known gaps in the existing plan, marking code and tests as implemented but unverified rather than accepted. Downstream implementation may consume an available, agreed interface before its prerequisite is verified; show implementation availability separately from verified prerequisite counts. Resolve implementation-blocking design or integration issues as needed, but do not start a deferred test/debug cycle. At closeout, execute the prepared tests, diagnose and fix failures, run the affected checks and regressions, and complete traceability and acceptance records. Stage closeout does not authorize full-repository testing without the user's explicit request. Existing accepted tasks and historical results remain unchanged.

After completing a task or a delivery segment, update the development plan's task overview in the same change: record its verified status, refresh prerequisite completion and remaining blockers for affected downstream rows, and identify tasks whose prerequisites are now satisfied. Derive these entries from the owning task cards, segment contracts and verification records; partial delivery does not complete the parent task. Keep prerequisite Feature counts separate from prerequisite task completion. The listed development order is a priority order, not an extra dependency: independent ready tasks may be considered for parallel development, with unresolved design decisions clarified before implementation and shared-file/interface conflicts coordinated first.

The task overview is the project-wide progress view, not a report of the current branch alone. Before updating or reporting progress, inspect registered worktrees, relevant branches, commits, task cards and verification records. Maintain the unified overview in the integration branch working tree, and synchronize that overview into the working tree delivering the update. Record verified delivery separately from commit/merge availability: identify the source branch and commit (or uncommitted state), keep completed work visible across branches, and list missing integration as a separate blocker even when prerequisite delivery counts are satisfied. Do not relabel delivered work as unstarted because it is absent from the current checkout, or treat cross-branch delivery as locally available code. Re-read shared progress files before writing and preserve concurrent edits. Progress bookkeeping does not authorize merging branches or rewriting historical verification records.

## Architecture and Design

### Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked or unrequested flexibility. Do not introduce abstractions for hypothetical reuse. A single-use function is appropriate when its name clarifies a responsibility or it isolates a complex boundary. Config keys and feature flags need a concrete, current use case.
- Add the smallest useful implementation and tests at the real behaviour boundary.
- Do not handle impossible scenarios. Preserve handling for real external failures and failure paths required by confirmed contracts.
- Before adding complexity for a speculative or extremely unlikely race or security edge case, explain the failure mode, likelihood and complexity cost, and obtain user agreement. Do not expand scope for theoretical robustness.
- If 200 lines could be 50 while preserving required behaviour and readability, rewrite them. Ask: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### Runtime and State Ownership

- Apply the same authorization and execution controls to every execution path.
- Session facts and authorization decisions belong to their owning backend modules. Clients render projections and request operations through supported interfaces.
- Preserve fail-closed behaviour, lifecycle cleanup, cancellation and recovery semantics. Exercise refusal and failure paths when changing them.

### Single Source of Truth

Before adding a TypeScript field, config entry, schema field, runtime cache or parallel lookup table, identify the canonical source:

1. If the field creates the fact, state that explicitly.
2. If the fact already exists, resolve it from that source at use time rather than maintaining another independently writable copy.

- Define the single owner, supported interfaces, dependency direction, event ordering and idempotency boundaries. Avoid parallel write paths for the same fact and verify the owning contract. Do not hide synchronization problems with longer timeouts.
- SQLite indexes, state snapshots and client projections are approved derived representations. Track their source and history position or version, with explicit refresh, invalidation or rebuild behaviour. A stale projection must never override authoritative execution or authorization state.

### Prompt Caching and Effective Configuration

- Keep stable instructions and tool definitions consistently ordered, with changing context in dynamic sections. Do not mutate recorded history for cache reuse.

## Implementation

### Compatibility and Dependencies

- Ask before removing intentional-looking functionality or code unless removal was already explicitly requested or approved.
- Do not preserve backward compatibility or add compatibility layers without a user requirement. Existing confirmed API, protocol and storage compatibility contracts count as such requirements. Do not sacrifice code quality for external compatibility without an agreed trade-off, or silently drop required support.
- Never remove or downgrade valid implementation or weaken types to accommodate outdated dependencies. Confirm the cause and prefer a supported dependency upgrade, subject to the dependency rules below.
- Do not add heavy dependencies for minor convenience or speculative abstractions.
- External dependencies use exact versions or ranges with a finite upper bound; avoid `*`, `latest` and unbounded lower-only ranges. Internal workspace references follow the workspace convention.
- Keep manifests and lockfiles consistent. Upgrades beyond supported ranges and changes to confirmed dependency choices require deliberate review, the corresponding decision and validation.

### Types, Validation and Permission Checks

- Validate unknown inputs once at their owning boundary, then pass typed values inward. Do not repeat `typeof` or property checks for values already guaranteed by a schema, constructor or internal type.
- No `any` unless absolutely necessary. Prefer `unknown` and boundary validation; explain narrowly scoped exceptions.
- Credential validation and permission checks must evaluate actual inputs and configured policy. Do not hardcode secrets, magic values, fixture-specific branches or forced success outcomes.

### Code Structure and Error Handling

- Keep related logic together unless composition, reuse, a clear responsibility or a complex boundary warrants separation. Prefer inlining single-line helpers with one call site when their names add no useful meaning; apply Simplicity First before introducing abstractions.
- Do not add flags without supported callers, dead branches or unused fallback paths. Production behaviour must be reachable through its intended caller and verified at its contract or integration boundary; changes spanning desktop, CLI and tools need corresponding end-to-end evidence.
- Avoid unnecessary `try/catch`, wrappers and empty `catch` blocks. Catch real failures only where they can be handled meaningfully; never swallow errors or fabricate success.
- Comments explain WHY, not WHAT.

### Size and Complexity Limits

| Unit | Limit |
| --- | --- |
| New function cyclomatic complexity (CC) | ≤ 20 |
| New function length | ≤ 300 lines |
| New function nesting depth | ≤ 6 |
| File length | ≤ 2,000 lines |

Apply limits per unit:

- For units already over a limit, keep over-limit measurements unchanged or lower for focused fixes. Any necessary increase requires explanation and agreement first.
- Reduce existing excess through explicitly scoped refactoring; do not force unrelated restructuring into a small fix.
- When splitting is warranted, move behaviour into an appropriate sibling module or test file. Do not add forwarding facades merely to hide size.

## Testing and Verification

**Test the exposed contract, not the easiest internal detail to assert. Grow the suite only where behaviour grows.**

### Test Design and Maintenance

- Each new test must identify an observable contract and the consumer-visible failure it prevents: behaviour, output shape, persisted state, transition, event, error mapping or parsing boundary. Without that contract, do not add the test.
- Use test-driven development: features and bug fixes ship with meaningful contract tests. Tiny low-risk changes do not need additional tests unless they protect a real contract or regression-prone edge case.
- For stateful and lifecycle code, prefer one test per invariant or transition over separate tests checking individual fields of the same transition.
- Extend the component's existing tests where possible, using a parameterized row or stronger assertion for regressions. Confirm failure before the fix and success afterward. Add tests for uncovered behaviour; split files when needed without duplicating coverage.
- When an intentional user change invalidates a test, check the current contract first. Update obsolete expectations rather than reverting valid implementation; fix implementation for real bugs. Never weaken assertions or rebaseline failures merely to pass.
- Delete tests with the code they cover. Remove or merge redundant tests in the same change and name the covering test in the commit message when committing.

### Assertion Quality

- **Transformation:** a fixture may prove parse, render, normalize, encode or resolve behaviour when output is computed rather than echoed.
- **Meaningful preservation:** assert `fn(x) === x` only when preserving valid input or identity is a consumer contract the operation could violate. Fixture echoes alone prove nothing.
- **Branches and boundaries:** distinct inputs, empty values, malformed input, version/provider routing and transitions must prove their corresponding distinct outcomes.
- **Precedence and negative contracts:** retain explicit `false`, override-wins and required-absence assertions only when preventing a documented leak, downgrade, HTTP 400 or incompatible wire field.
- **Regressions and errors:** trigger the actual prior failure path and assert the corrected surfaced result. Direct error-class construction or internal metadata inspection does not replace exercising the failing operation.
- **External formats:** exact bytes or shapes may be asserted when a provider, parser, protocol or persisted consumer depends on them, including a defined prompt prefix or Session event format. Otherwise assert semantic content rather than incidental strings, ordering or formatting.
- **No static echo:** do not test that a constructor or builder copied a fixture or constant into an in-memory config or metadata field.
- **No unsupported wording/default checks:** do not assert boilerplate, default literals, object existence, non-empty output or length growth without a consumer contract.
- **No redundant rows:** each row protects a distinct contract, boundary case or failure mode. Shared code paths can still need separate cases, such as different malicious inputs. Remove rows with no distinct protection.
- No placeholders, tautologies, "the code ran" assertions or source-grep tests. Do not read implementation source to assert symbols, strings or patterns instead of executing behaviour.
- Do not pin private helpers, internal call counts or incidental ordering unless they are an explicit consumer contract.

### Platform Fidelity and Isolation

- Verify Windows-specific paths, filesystem behaviour, process cancellation, PTY and sandbox behaviour on native Windows. Do not fake `process.platform` and claim host validation. Pure platform-selection logic may use explicit dependency injection; actual host behaviour needs host integration tests.
- Use temporary workspaces, explicit test profiles, storage and credential directories, and synthetic accounts. Tests must not access real user data, Session histories, approvals, credentials or private traces, or modify real `APPDATA`, `LOCALAPPDATA` or user-home contents. Define test overrides before enabling persistence tests.

### Verification Commands

- Start the local workbench with `scripts/dev-workbench.ps1 -Offline` and stop both services with Ctrl+C.
- Frontend checks run through `scripts/check.ps1 web-typecheck`, `scripts/check.ps1 web-build` and `scripts/check.ps1 web-test`.
- During development, run only checks and tests relevant to the changed modules, contracts and affected consumers. Do not run full-repository tests unless the user explicitly requests full testing. Starting or completing a task, preparing a commit, or encountering an unrelated failure does not authorize a full run. Prefer package-local scripts; report the tested scope and leave broader verification explicitly unrun.
- Use checked-in scripts for the affected package and repository checks. Inspect actual CI configuration first; do not bypass the configured environment with ad hoc runner calls. Follow local test guides when they exist and apply.
- Write ad hoc multi-line scripts to a temporary file under the Windows temporary directory (`os.tmpdir()` or the configured path). Run with the appropriate interpreter, edit if needed and remove when done. Do not embed multi-line scripts in Shell command strings.
- If a test file changes, run the affected tests and iterate until they pass. Prefer focused package-local checks, expanding to affected consumers, integration and end-to-end checks when contracts cross those boundaries.
- If scripts, infrastructure, environment or external dependencies block verification, report the exact blocker and mark the result unverified. Do not invent commands, skip required checks or weaken assertions to claim success.

## Git and Delivery

### Authorization and Repository Contents

- Never commit unless the user asks. Push and publish only within the user's or maintainer's explicit authorization.
- Do not commit throwaway scratch files, exploratory files or temporary scripts. Retain reproductions and fixtures only when they have an explicit maintained purpose.
- Keep credentials, customer data, private traces, machine-specific configuration and private project records out of the repository. Shared requirements and architecture decisions belong in the repository.
- Do not add co-author attribution or agent names, model names or agent self-attribution to commit messages, PR descriptions or explanatory change summaries.
- Do not submit vague AI-generated PR text. Explain the concrete problem, resulting behaviour, edge cases, approach and verification. The human author must understand the code and why the approach fits this repository.

### Branch Names

Use at most three words separated by hyphens, with no slashes or type prefixes such as `feat/` or `fix/`.

Examples: `session-recovery`, `fix-scroll-state`, `regenerate-sdk`.

### Commit Messages and PR Titles

提交标题必须使用英文，提交正文必须使用中文；命令、路径、标识符和必要的技术术语可保留原文。

Use `type(scope): summary`. Allowed types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`. Scope is optional and names an actual package or area, such as `runtime`, `session`, `tools`, `cli`, `desktop`, `sdk` or `plugin`.

Examples: `fix(desktop): preserve scroll position`, `docs: update contributing guide`, `chore(sdk): regenerate types`.

### GitHub Operations

- Use `gh` for GitHub issues, PRs, comments, CI checks, releases and API calls. Prefer `gh issue view`, `gh pr view`, `gh pr checks`, `gh run view` and `gh api` over web fetches or manual REST calls. Tool choice does not expand authorization.
- Before posting a GitHub comment or creating an issue, show the target and proposed text and obtain user confirmation. An explicit instruction to post supplied text to a specified target already counts as confirmation.
