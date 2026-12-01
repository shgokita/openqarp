# OQTOPUS SSE execution for VQE

**Status:** Planned
**Author:** TBD (+ GitHub Copilot)
**Date:** 2026-12-01
**Tier:** Structural (remote algorithm execution across the engine boundary)
**Branch:** `feature/oqtopus-integration`
**Green-lit:**
**Scope:**

- `src/qarp/engines/_oqtopus/_engine.py`, `_transport.py`, and private SSE support
  under `src/qarp/engines/_oqtopus/`.
- `src/qarp/algorithms/_composite/vqa.py` and private VQE SSE encoding and
  reconstruction under `src/qarp/algorithms/_composite/`.
- `tests/test_engines/test_oqtopus_engine.py`, a new
  `tests/test_engines/test_oqtopus_sse.py`, and
  `tests/test_engines/test_oqtopus_live.py` for opt-in integration checks.
- `docs/source/engines.rst`, `examples/engines/mwe_oqtopus.ipynb`, this plan,
  and the contribution-plan index.
- `docs/contracts/qarp_conventions.md` only if review determines a deliberate
  contract change is needed; no such change is assumed here.

---

## Why

The existing OQTOPUS integration runs VQE and its primitives on the client and
submits sampling jobs remotely. Running the program in SSE has been verified
separately, but currently requires an explicit SSE submission and a transport
provided by a draft container image. The existing OQTOPUS plan explicitly
excludes SSE submission.

The requested interface selects SSE on `OqtopusEngine` while preserving the
ordinary VQE `build()` / `run()` calls. The first scope is built-in VQE with
`PauliAveraging` and a supported built-in optimizer, not arbitrary Python code.

## Design

- Keep the existing client-side execution as the default. In SSE mode, delegate
  the VQE execution as a whole; merely changing `Engine.run()` would leave the
  optimizer and repeated objective evaluations on the client.
- Transfer a versioned, validated description of the supported VQE inputs,
  reconstruct them in SSE, and run the optimizer and `PauliAveraging` there.
  Verify that the representation preserves parameter expressions, canonical
  symbol ordering, circuit semantics, operator coefficients, optimizer options,
  and gradient selection. Reject unsupported inputs before submission; do not
  silently substitute a different algorithm, circuit, or execution mode.
- Defer compilation requiring the SSE execution context during `build()` as
  needed. Do not change the default build and run behavior or the existing
  parameter and result contracts in `qarp_conventions.md` sections 13, 14,
  and 17. Restore VQE result attributes and its final bound state consistently
  with the normal path, or reject a feature that cannot yet be preserved.
- Keep the engine independent of algorithm imports and keep SDK access lazy
  behind the remote engine transport, per section 15 and the layering test.
  The SSE-side transport must use the SDK's in-container sampling path and
  receive the real device topology. It must not depend on the previously
  preserved image-only helper or silently invent an all-to-all topology.
- Submit one SSE parent job and preserve its failure, timeout, and cancellation
  semantics. Use a structured, validated result for the VQE return value; do
  not mistake the parent job's last sampling result for the VQE result. Never
  embed credentials in the submitted program or use pickle for wire data.
- The SSE image must contain compatible OpenQARP and SDK versions. Packaging
  and deployment outside this repository require coordination; this plan does
  not authorize changes to other repositories.

### Open decisions for review

1. Choose and prove the symbolic circuit wire representation, including its
   supported block and gate subset. QASM round-trip support for all symbolic
   expressions must not be assumed.
2. Choose how topology and the structured result travel through the existing
   single-entry SSE input and output contracts, including size limits and
   error handling. The current example prints results to logs only.
3. Fix the initial supported optimizer, gradient, and result-attribute subset,
   including whether energy history and callbacks are supported or rejected.
4. Define cancellation and timeout behavior for SSE's sequential in-flight
   sampling calls, which the current draft transport cannot interrupt.
5. Confirm whether extending the remote transport is sufficient under section
   15 or whether a deliberate convention change needs review.

## API sketch

```python
engine = OqtopusEngine("qulacs", execution="sse", n_shots=4000)
vqe = VQE(operator=operator, ket=ket, primitive=PauliAveraging(), engine=engine)
vqe.build()
energy, parameters = vqe.run()
```

Omitting `execution` retains the current client-side behavior. Names for the
default mode and the supported option values are review decisions. The code
above is a proposed upstream API, currently available only in the prototype.

## Test plan

| Test | Oracle | Location |
|---|---|---|
| One-qubit `Z0` VQE with `Ry(theta)` in SSE | Analytic minimum energy `-1`, theta modulo `2*pi` near `pi`; shot-aware tolerance | `tests/test_engines/test_oqtopus_sse.py`; opt-in live test |
| Multi-symbol parameter mapping through SSE | Analytic expectation with distinct named angles and deliberately permuted input order | `tests/test_engines/test_oqtopus_sse.py` |
| Built-in gradient selection in SSE, if supported | Parameter-shift gradient `-sin(theta)` for `Z0` / `Ry(theta)` | `tests/test_engines/test_oqtopus_sse.py` |
| Default execution remains client-side | Existing client transport submissions and VQE return contract | `tests/test_engines/test_oqtopus_engine.py` |
| Unsupported input, invalid wire data, failed job, timeout, and cancellation | Explicit error and job-state contracts; no silent fallback or extra submission | `tests/test_engines/test_oqtopus_sse.py` |
| Layering and optional dependencies | Existing engine import boundary and lazy SDK contract | `tests/test_engines/test_layering.py` |

## Phases

### Phase 1 - Contract and feasibility

- [ ] Resolve the open decisions and validate serialization and result transport.
- [ ] Obtain the required Draft PR design green-light before implementation.

### Phase 2 - Implementation

- [ ] Implement the SSE option, VQE delegation, and SSE-side transport.
- [ ] Preserve default behavior and reject unsupported inputs explicitly.
- [ ] Add focused tests and update the engine documentation and example.

### Phase 3 - Integration

- [ ] Run the analytic VQE oracle through Cloud, SSE, and local Qulacs.
- [ ] Record deployment prerequisites, test results, and remaining limitations.

## Deviations log

- At the user's request, a prototype and tests were developed locally before
  a Draft PR or design green-light. This does not constitute contribution approval.
- The prototype transfers the result through a marked SSE log line and cannot
  interrupt an in-flight sampling call. A compatible SSE image is still required.
- At the user's request, the local prototype also supports direct finite-shot
  `Sampler` and `PauliAveraging` SSE jobs. Other sampling primitives and direct
  batch/gradient calls remain out of scope until their contracts are reviewed.