# D8-B CPU and synthetic preparation

[Issue #138](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/138) implements the [reviewed D8-A design](../D8_RESEARCH_DESIGN.md). The two research arms have distinct run IDs and use the same model-only Step2472 start, ordered D7 samples, FP32 and unweighted CE. A uses constant LR and B uses cosine decay. One shared assessment at step 0 and sealed boundaries at 824 and 1,648 preserve the comparators. The provider baseline is commit `7a6201df2ed98eb78c77729d2cd2252a26441c0c`.

| Component | Responsibility |
| --- | --- |
| [D8 trainer](../../scripts/d8b_train.py) | Fixed pair plan, shared order pin, model-only seed from the existing [manifest](../../config/ouem_canopy_poc_v0.1.json), fresh AdamW and RNG, exact global LR, shared step 0, and one full scheduled boundary per call. It reuses the D7 bundle and schedule readers, official update and evaluator, D6 checkpoint/RNG/strict restore, and sealed receipt/relay. |
| [D8 comparison](../../scripts/d8b_eval.py) | Verified same-cohort, same-step comparison and window diagnostics. It reuses the metric reducer and applies the reviewed percentage-point thresholds with exact ratios of integer counts. A numerical pass is marked for paired-window review. Undefined required metrics and incomplete pairs have explicit dispositions. |
| [D8 runtime](../../scripts/d8b_runtime.py) | Isolated profile preflight, actual loaded CUDA library ownership and SHA verification, and fresh child logs with #129's bounded head/tail capture. |

The initial checkout and the D7 bundle have separate code provenance. Use the original, verified D7 bundle and its retained bytes and control SHA. The D8 plan pins the current reviewed code, original bundle, seed, both arms and common order. D8 continuation restores D8 model, optimizer, RNG and schedule only from a verified D8 parent. It does not restage the D7 payload. The first and last cosine values use the exact reviewed endpoints. The boundary records the last applied and next LR and binds the shared step-0 receipt.

OUEM's Kunitachi supported-subset PoC provides downstream context. Its evidence retains possible canopy omissions and different sensitivities for irradiance and view metrics. Keep the PoC v0.1 exchange contract as the reference and use the D8 fixed cohorts for this comparison. [OUEM #294](https://github.com/iwamoto31206803-max/open-urban-environment-model/issues/294)

## Candidate runtime lock

- **Interpreter.** Astral CPython **3.12.16+20261215**, `x86_64-unknown-linux-gnu-install_only_stripped` archive, SHA-256 `482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad`. This is the upstream asset digest. Retain the verified archive identity and actual executable hash. [Astral release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215)
- **Wheels.** The [52-wheel lock](../../config/d8-linux-cu126.lock) uses x86-64 Linux wheels compatible with CPython 3.12 and glibc 2.28 or later. Static resolution used wheel metadata, Linux/CPython markers, and published SHA-256s. The D8 CLI imports `d6a3_produce`, whose `m1_5b_pilot` helper imports `pyarrow.parquet`. The lock pins PyArrow 18.1.0 at the same version as the existing Windows CPU environment. The selected CPython 3.12 wheel has no active non-extra dependencies. Torch 2.7.1+cu126 requires wheel-owned cuDNN **9.5.1.17**. The profile includes torchvision 0.22.1+cu126, SatlasPretrain 0.3.1, NumPy 1.26.4, Pillow 11.3.0, Rasterio 1.4.3 and pyproj 3.7.1. Rasterio supplies native GDAL/PROJ and pyproj supplies its own native PROJ components. [PyArrow release files](https://pypi.org/project/pyarrow/18.1.0/#files) · [PyTorch version matrix](https://pytorch.org/get-started/previous-versions/) · [cu126 index](https://download.pytorch.org/whl/cu126/)
- **Compatibility.** The candidate is Free Colab T4 with driver ≥560.28.03, a reproducible profile across sessions and a compatible loader. The import check was exercised in a fresh process on the existing Windows CPU environment, including a simulated missing-PyArrow failure. The Windows host had no working WSL or other local Linux runtime for a disposable check. Linux installation and imports, native loader behavior, CUDA numerics, exact resource use and provider persistence remain **NOT_VERIFIED**. Treat an unavailable or changed profile as HOLD and use the environment-transition procedure in D8-A before considering a different profile. [CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html) · [cuDNN support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.5.1/reference/support-matrix.html)

## Separate approval 1 · disposable synthetic T4 smoke

The [D8-C Colab runbook](D8C_COLAB_SYNTHETIC_SMOKE.md) owns the notebook workflow and the provider-specific driver-discovery procedure. The commands below describe the default isolated D8-B profile.

1. Use a fresh, disposable Linux runtime at the reviewed code SHA with one free T4, approved storage and a fresh private directory for evidence. Measure free scratch before installing. Download the [interpreter archive](https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz) into scratch and verify the digest above before extracting. Set `D8_PYTHON` to the extracted `python/bin/python3.12` and `D8_VENV` to a fresh isolated path. The candidate avoids system-site packages and inherited Python/CUDA library overrides.

   ```bash
   "$D8_PYTHON" -I -m venv "$D8_VENV"
   D8_PY="$D8_VENV/bin/python"
   env -u PYTHONPATH -u LD_PRELOAD -u LD_LIBRARY_PATH "$D8_PY" -m pip install \
     --require-hashes --no-deps --only-binary=:all: -r config/d8-linux-cu126.lock
   env -u PYTHONPATH -u LD_PRELOAD -u LD_LIBRARY_PATH "$D8_PY" -m pip check
   ```

2. With the same clean environment, run the fresh-process probe **before staging model or data**. Use the operator's fresh runtime marker, record provider/reset evidence, and use a new attempt folder on each call. After checking the isolated wheel inventory, the probe imports the actual trainer CLI, comparison, bundle reader, relay and Satlas package before the device query or seeded FP32 convolution forward/backward. An import failure leaves the module marker and traceback in `child.log`, a failed `result.json` and no completed profile. On success, the profile records the import check, observed versions and CUDA/cuDNN/cuBLAS mappings verified against wheel RECORD. The trainer repeats the mapping check after Satlas operations and seals the result. Retain the attempt folder and the profile SHA independently.

   ```bash
   env -u PYTHONPATH -u LD_PRELOAD -u LD_LIBRARY_PATH "$D8_PY" -B scripts/d8b_runtime.py probe \
     --approved-gpu --runtime-id "$RUNTIME_ID" --scratch "$SCRATCH" --attempt "$PROBE_ATTEMPT"
   sha256sum "$PROBE_ATTEMPT/profile.json"
   ```

3. Run `d8b_train.py smoke-step-zero`, then `smoke-segment` twice, using the trainer-attempt wrapper below each time. The smoke initializes the official Satlas topology from a deterministic synthetic state, creates two synthetic Train windows and two separate Val windows, and performs two updates (one per session). It uses a separate smoke campaign, a two-update schedule and new output paths. Set `D8_CAMPAIGN` to one fresh private path used across the smoke sessions; put its plan and claims on persistent storage. Stage no D7 weights or Train/Val assets. Save the emitted plan and step-0 receipt pins and verify the relay copies from fresh readback directories. Supply the pinned profile and unique output/backup paths on every command.

   ```bash
   # Define a fresh attempt and destinations per command.
   env -u PYTHONPATH -u LD_PRELOAD -u LD_LIBRARY_PATH "$D8_PY" -B scripts/d8b_runtime.py \
     trainer-attempt --approved-gpu --attempt "$ATTEMPT" -- \
     smoke-step-zero --approved-gpu --runtime-id "$RUNTIME_ID" --scratch "$SCRATCH" \
     --profile "$PROBE_ATTEMPT/profile.json" --profile-sha256 "$PROFILE_SHA" \
     --campaign "$D8_CAMPAIGN" --output "$SEGMENT_OUT" --backup "$RELAY_OUT"
   ```

   For `smoke-segment`, supply the same common arguments and add `--plan-sha256`, `--step-zero`, `--step-zero-sha256` and a unique `--session`. After the first smoke checkpoint has independent readback, disconnect/delete the first runtime and confirm scratch is gone. Recreate and probe a fresh runtime with the same profile, restage the small pinned records and the verified smoke parent, and add `--resume` and `--receipt-sha256` for the second update. Verify step 1→2, restored fingerprints, last/next LR, finite losses and actual runtime evidence. Retain the attempt wrappers and independent receipt pins. Present this evidence before requesting real-run authorization.

## Separate approval 2 · matched real run

The [D8-D preparation and operator runbook](D8D_MATCHED_RUN_PREPARATION.md) records the verified private input and plan, live capacity HOLD and future approval sequence. This section defines the trainer and receipt contract.

1. After accepted smoke and scoped authorization for the two arms and private staging, prepare one persistent D8 campaign path. Use the existing [D7 unpack and readback command](D7B_PORTABLE_TRAINING.md#preserve-pack-and-verify-locally) for a fresh extraction of the original pinned bundle. Use `d8b_train.py plan --approved-real-inputs --bundle … --bundle-sha256 … --campaign … --run-a … --run-b …` from the clean reviewed D8 checkout. Record pair SHA and common order SHA. Keep the single campaign registry and the original inputs separately. Never create a second campaign to continue an existing arm.
2. Run the same fresh-process preflight before any payload transfer on each GPU session. Verify the retained plan, bundle, source receipt and payload pins. With the same wrapper, use `step-zero` and the common GPU arguments shown for the smoke, plus `--plan-sha256`, `--bundle`, `--bundle-sha256`, `--seed-checkpoint` and `--drive-free-bytes`. Independently read back the sealed assessment. Review the included comparison to the archived Step2472 micro values and investigate any material discrepancy before approving the shared step-0 receipt for real updates. Use that same pin across both arms.
3. Use `segment` with the common GPU, plan, bundle and capacity arguments, plus `--arm A` or `--arm B`, `--step-zero`, `--step-zero-sha256`, `--reviewed-step-zero-sha256` and a unique `--session`. The initial segment also uses `--seed-checkpoint`. For the second segment of each arm, deliberately cold-reset, use a fresh recorded runtime identity and the same pinned profile, and substitute `--resume` and `--receipt-sha256` for the seed argument. Report runtime markers and operator reset evidence, plus the matched sample/LR logs at both boundaries. Run one active GPU session and one continuation per parent. Keep the campaign ledger in one operator-controlled persistent location with reliable exclusive directory creation. A cloud mount's behavior across independent clients is unverified.
4. Transfer and independently verify each completed record using the [D6 Drive API readback and archive procedure](D6B_SEGMENTED_TRAINING.md#run-remote-read-back-and-cold-restore) and the [D7 retry notebook's readback pattern](../../notebooks/OUEM_D7_Session_E_Retry.ipynb). Copy the remote bytes into fresh scratch using provider API IDs and retained pins. The mount-side receipt is written last and is distinct from independent remote readback. Use [d6b_relay.py](../../scripts/d6b_relay.py) to check the downloaded record and copy it to fresh GEEKOM and HDD folders. Verify both copies incrementally against the same pin. No cleanup is assumed. Retain the pinned input/control, run/authority, step-0 and boundary evidence, failure diagnostics and separate phase timings.
5. Use `d8b_train.py compare --campaign … --plan-sha256 … --step-zero … --step-zero-sha256 … --arm-a … --arm-a-sha256 … --arm-b … --arm-b-sha256 … --output …` on independently verified folders at matched steps 824 and 1,648. The output identifies the verified pair, shared step-0 receipt, and run ID and verified receipt SHA for each supplied arm. Its disposition is `INCOMPLETE` with either arm missing, `INTERMEDIATE` for the matched 824 boundary, or `FINAL` for the matched 1,648 boundary. Apply the reviewed margins only at the final comparison. Publish counts and differences, review paired sparse positives and background windows, and record the next research question. Keep Formal R1 0/150 HOLD. M1/M2, GSI accuracy and production acceptance require separate evidence.

| Capacity check | Planning value |
| --- | --- |
| Process and accelerator | 1,800 s per segment, with 300 s reserve and a 12 GiB peak CUDA-reserved ceiling. Start updates and scheduled evaluation before 1,500 s. The reserve is available to finish a started operation and publish its checkpoint. After evaluation, check the 1,800 s cap before checkpoint preparation and again before serialization. After sealing locally, start the relay only if time remains. These checks govern the start of operations. A started local publication or relay is allowed to finish. |
| Scratch | At least 8 GiB free after environment setup and after input staging. |
| Drive | 15 GB total planning constraint. Measure actual free space. About 9 GB free at start to retain all checkpoints and staged support, and 4 GB free at segment preflight. |
| Durable copies | Allow 6–7 GB free on each of GEEKOM and HDD for the matched experiment. Measure actual sizes, phase times and quota before continuation. |

The claim's `local-result.json` records elapsed time through the final relay decision or copy, relay duration and status, and seconds beyond the cap. If sealing uses the remaining time, `LOCAL_CHECKPOINT_ONLY` keeps the verified local boundary available for a later relay. If a relay crosses the cap and succeeds, keep both copies and the recorded overrun. If a relay fails, `error.json` records elapsed time, relay duration and the sealed local receipt pin. In each case verify and complete independent readback under the existing policy before continuing. A valid sealed checkpoint can be relayed to a fresh destination without repeating its updates.

If a segment fails before its scheduled checkpoint, preserve `pending`, `error.json`, the child log and its claim. Partial updates have no committed continuation boundary. A duplicate or unresolved claim stops a new attempt. Only after separately reviewed reconciliation of the prior process, local and remote evidence, and the last independently verified boundary may the owner archive an abandoned claim and authorize retry from that boundary. Keep all failed evidence and the old pin. A new runtime profile needs a separate compatibility decision. See the [D8-A resource estimates](../D8_RESEARCH_DESIGN.md#5-execution-design-and-resource-bounds).

## CPU verification

Use the existing Windows Python with CPU Torch and ordinary filesystem permissions for the repository's checkpoint hard links. Use a fresh, short temporary root for the full suite so the existing D7 bundle extraction fixture stays within the host's Windows path limit.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_d8b.py tests/test_d8b_runtime.py tests/test_d6b.py tests/test_research_cuda.py tests/test_d7_retry_notebook.py
$d8RegressionRoot = Join-Path ([IO.Path]::GetTempPath()) ('d8r' + [guid]::NewGuid().ToString('N').Substring(0,6))
if (Test-Path -LiteralPath $d8RegressionRoot) { throw 'Expected a new pytest temp directory' }
.\.venv\Scripts\python.exe -m pytest -q -rs --basetemp $d8RegressionRoot
```

The fixtures cover model-only start and exact stochastic CPU cold restore, every LR index and all 3,296 applied-LR records with stubbed training, area-error and rejection cases, receipt-last behavior and mapped-library/child-log guards. No real images, archived model deserialization, GPU runtime, Drive relay or OUEM execution is part of these checks.
