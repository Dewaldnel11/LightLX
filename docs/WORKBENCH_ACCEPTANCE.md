# Workbench acceptance matrix

This is the release gate for replacing the terminal entrypoint. A row is only
accepted when its clean-user packaged journey has been run on Apple Silicon.

The repeatable repository-side gate is `scripts/source_acceptance.sh`. It runs
the Python suite, worker help/compile checks, Swift typecheck and XCTest, and
both worker acceptance fixtures.

| Journey | Current evidence | Gate |
|---|---|---|
| Worker starts without system Python | `scripts/acceptance_worker.py` passes against the repository runtime | Re-run with bundled runtime |
| Framed bootstrap/state exchange | Python worker subprocess test and smoke script pass | Passed in source tree |
| Swift transport and shell type-check | `scripts/typecheck_macos.sh` passes | Run on the release host |
| Swift host ↔ Python worker | `scripts/worker_client_smoke.swift` passes against the real worker | Passed in source tree |
| Restore workspace/session/layout | atomic `RestorationStore` and migration tests pass | Run packaged relaunch test |
| Local MLX activation | worker validates model directories | Run with a real model |
| Hugging Face acquisition | existing Hub service tests plus worker job surface | Run with network and model storage |
| Ollama / LM Studio / custom endpoint | catalog probes and remote activation surface | Run against each endpoint |
| Ask/Auto tool trust | Python trust and worker permission tests pass | Run interactive permission journey |
| Cancellation/recovery | cooperative token and worker lifecycle code present | Kill/restart packaged worker |
| Sign/notarize | `scripts/package_macos.sh` scaffolding present | Requires developer identity/notary credentials |
| Remove terminal CLI | intentionally not attempted | Only after every row above passes |

The terminal CLI remains available until all release-gate rows are green. The
repository-side checks are intentionally separate from the packaged-artifact
checks: a local typecheck or source-tree worker run cannot prove that the
bundled runtime, model storage, signing, or notarization path works.

Run `scripts/release_preflight.sh` before packaging. This repository pins the
release dependency set in `packaging/requirements-arm64-py312.lock`. The local
machine has a suitable arm64 Python 3.12 runtime, but network access is
disabled, no wheelhouse is present, and no signing identity is installed, so
the notarized artifact gate is intentionally still open.

On a networked Apple Silicon release host, create the locked wheelhouse first:

```sh
LIGHTLX_PYTHON_RUNTIME=/path/to/python scripts/build_wheelhouse.sh
LIGHTLX_PYTHON_RUNTIME=/path/to/python \
  LIGHTLX_WHEELHOUSE=dist/wheelhouse-arm64-py312 \
  LIGHTLX_SIGNING_IDENTITY="Developer ID Application: …" \
  scripts/release_preflight.sh
```
