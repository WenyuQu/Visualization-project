# Candidate-file audit

The publication candidate is an explicit allowlist, not the complete research workspace. `scripts/release_policy.py` selects stable source, configuration, tests, CI and listed documents. `scripts/audit_release.py` writes the complete path/size/SHA256 inventory to its unique output directory; run it again after any changes.

The scanner checks recognizable credential/private-key patterns, personal home/workspace paths and oversized files. Runtime UUID names and intentionally invalid path test fixtures are not credentials. Manual review of the selected file classes is still required; a pattern scan is not proof that every possible secret is absent.

Excluded: original ZIP/MAT/MATLAB/PNG/downloads, all research caches and output media, virtual environments, previous package/experiments/tests/configurations, historical reports, local active configuration, desktop session telemetry and local AGENTS instructions. Existing legacy documentation contains local workspace paths; it is preserved locally and excluded rather than blindly added to Git history.

Included images are two small derived rendering screenshots, with creator/DOI/CC BY 4.0 attribution and an explicit description of the modifications. No raw source trajectories or unreviewed laboratory data are bundled. There are no fabricated GitHub credentials or team account names.

Software publication authority and project-wide licensing remain release blockers. The audit and local archive do not stage files, create a remote, commit or push. The final handoff report records the exact candidate count, total size and archive checksum for the delivered revision.
