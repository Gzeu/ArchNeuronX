# CI audit — ArchNeuronX

Last detected failure: deploy-web: ERROR: docker: 'docker buildx build' requires 1 argument · build-gpu: #34 1.866     c++: error: unrecognized command-line option '-mavx2' · test: [command]/usr/bin/git submodule foreach --recursive git config --local --show-origin --name-only --get-regexp remote.origin.url

## Verification checklist
- `permissions: contents: read` in workflow
- `cache:` only when a lockfile is committed (npm / pnpm / yarn / pip / Cargo.lock)
- Build and test commands match the detected stack (C++)
- No secrets in env; no dependency upgrade before CI is green

## Local reproduction
```
docker compose up --build
```
