# Contributing to Physalis

The Cargo workspace has seven crates under `crates/`. Keep math, BSDF,
MaterialX, scene, and rendering code in their respective libraries. The CLI and
desktop crates are entry points. See [the architecture](docs/architecture.md)
for the dependency graph.

- Keep the core pure Rust and free of C or C++ build dependencies.
- Write public documentation, rustdoc, comments, and commit messages in English.
- Keep committed Markdown limited to `README.md`, `AGENTS.md`, and
  `docs/architecture.md`. Keep scratch plans and task logs out of the repository.
- Preserve the `MIT OR Apache-2.0` license for workspace crates and contributions.

Run these checks from the workspace root before submitting a change.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
