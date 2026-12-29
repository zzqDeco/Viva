# Contributing to Viva

Before modifying architecture or crate contracts, read:
- [`AGENTS.md`](AGENTS.md) — non-negotiable architectural & GitButler parallel invariants
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — full 8-crate acyclic DAG, Route-C compositor, 328-effect pipeline, and 46-model Apple CoreAI runtime

---

## 1. Local Verification Matrix

Run all checks before finalizing any GitButler virtual branch or opening a PR:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p viva-cli -- doctor
```

---

## 2. Trunk-Based GitButler Workflow (Parallel Virtual Branches)

1. **`main` Trunk**:
   - `main` is the single trunk branch. Every change lands via focused Conventional Commit branches (`feat/*`, `fix/*`, `perf/*`, `refactor/*`, `test/*`, `docs/*`, `chore/*`).
2. **GitButler Native Virtual Branches (`gitbutler/workspace`)**:
   - Use `but commit -b <branch> -m "<type>(<scope>): <subject>" <paths>` for independent parallel lanes.
   - Use `but branch new <child> --above <parent>` or `but move <child> --above <parent>` when stacking dependent work.
   - Never run raw `git add`, `git commit`, `git checkout`, `git rebase`, or `git stash`.
   - Parallel subagents must commit **only** their explicitly owned crate/directory paths—never bare `but commit`, `but absorb`, or `but discard @`.
3. **Immutable Releases**:
   - `release/vX.Y.Z` branches and `vX.Y.Z` tags are permanent immutable archives cut strictly from verified `main`.
