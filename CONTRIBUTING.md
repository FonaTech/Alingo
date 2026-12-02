# Contributing

Open an issue describing the expected behavior, actual behavior, installation profile, and relevant configuration. Include a short synthetic recording or a publicly shareable fixture for audio bugs. Keep local databases, keys, and meeting recordings outside the repository.

## Checks

Python 3.11, uv, Node.js 24, and pnpm 11.18.0 are sufficient for unit tests. Runtime audio models are installed separately by the macOS setup script.

```sh
uv sync --locked --python 3.11 --extra test
uv run --locked --extra test pytest -q
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
pnpm --dir frontend test
```

Add an isolated regression test for a behavior change. Report hardware, model revisions, sample counts, and timing boundaries for benchmarks. Use the [implementation guide](docs/README.md) to place accompanying documentation.

Contributions to the project code and original documentation are accepted under [Apache-2.0](LICENSE). Preserve attribution for third-party artifacts. [Third-party notices](THIRD_PARTY_NOTICES.md)
