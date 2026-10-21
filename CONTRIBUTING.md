# Contributing

ULMvis is a local developer handoff. The project owner, contributors and university/supervisor must agree on software publication rights before a public release. A private team repository is the suggested first destination after that decision.

Use `main` for reviewed stable code and short-lived `feature/...`, `fix/...` and `docs/...` branches. Open a pull request with the concrete problem, changed behaviour, relevant tests and scientific/display implications. Do not commit directly to the stable branch. No remote repository, commit or push is created by the preparation scripts.

| Working area | Primary modules | Review concerns |
|---|---|---|
| Team A: data and algorithms | `src/ulmvis/data`, `analysis`, `flow` | Units, source identities, gaps, speed definitions, deterministic motion |
| Team B: visualisation | `src/ulmvis/rendering`, `spatial`, `export` | Owned GPU buffers, fixed colours/camera, depth semantics, measured performance |
| Team C: application | `src/ulmvis/app`, presets and CLI | Bounded cache IO, main-thread graphics, control state, user errors |

These are review boundaries, not exclusive ownership. Do not add fictitious accounts to CODEOWNERS; assign actual team reviewers when known. Coordinate public data contracts across teams before changing them.

Install with `python -m pip install -e ".[dev,viewer,video]"` in a project virtual environment. Run `python -m pytest tests_modular`; this default suite is CPU-only. The developer guide documents opt-in rendering and Qt checks. New algorithms need analytical fixtures or independent reference results, not tests that only reproduce their implementation. Changes to shared formats require a schema version and explicit compatibility behaviour.

Preserve original data and historical experiments. Never silently repair, sort or join measured trajectories. A source segment is not an anatomical vessel. Synthetic representative-flow IDs are not measured microbubble identities. Configuration and input hashes belong in generated manifests; large caches, raw data, personal paths and credentials do not belong in Git.

Before proposing a release, run `python scripts/audit_release.py --output outputs/release-audit` and inspect the resulting candidate list. The root ignore policy is deliberately restrictive. Add new deliverable paths to both the release policy and `.gitignore` intentionally. Do not use `git add -f` to bypass the policy. Public publication requires resolving the items in `docs/licensing.md`.
