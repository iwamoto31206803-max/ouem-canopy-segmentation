# D7-B portable dataset and segmented training proposal

[Issue #126](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/126) covers local preservation and preparation. Cloud transfer, actual training and any eventual Drive cleanup need separate approval. This is a research experiment. Formal R1 remains HOLD, and GSI performance, commercial use and production acceptance remain unverified.

## Preserve, pack and verify locally

Preserve the sealed D7-A1 plan, 12 receipts, status, accounting and SHA index, plus D7-A2's roster, 30 shard plans/products/receipts, final manifest, independent readback and execution logs. Copy to fresh GEEKOM and HDD folders and verify file size/SHA against the same retained inventory. Bind existing archived A5 and Historical Val18 using their verified D6 inputs ZIP instead of duplicating it. Missing HDD verification is archive HOLD. Keep the original source trees and old archives read-only. The new ZIP uses the complete accepted D7 manifest SHA `40094dade80bb95f90d8562c1cf05d5aae82e9b7dd1d5b5a334628528dcb6fa6` and includes only the manifest graph and its products (5,019 TIFFs), and the 54 Historical Val18 TIFFs with pinned controls. Each copied manifest stays byte-identical and its recorded references resolve inside the extracted ZIP. The limit is 512 MiB uncompressed including control, 12,000 members, and 4 MiB for the bundle index. The D6 format keeps its 128 MiB and 1,536-member limits.

On the clean reviewed checkout, create a fresh private output directory outside all immutable inputs. Use a reasonably short extraction path on Windows. Record all printed SHA values independently of the ZIP and plan. The preparatory ZIP and plan are provisional before squash merge. Rebuild both from the final reviewed commit in a clean checkout, then retain the final pins before any transfer. The frozen A2 manifest and roster, crop IDs, and Historical Val18 pins stay the same.

```powershell
$py = '.\.venv\Scripts\python.exe'
$commit = git rev-parse HEAD
& $py -B scripts/d6b_bundle.py pack --d7 '<fixed D7-A2 manifest>' --v5 '<fixed v5 root>' --archive '<fresh private ZIP>' --commit $commit
& $py -B scripts/d6b_bundle.py unpack --archive '<ZIP>' --sha256 '<retained ZIP SHA>' --output '<fresh scratch directory>'
& $py -B scripts/d6b_train.py --bundle '<scratch>' --bundle-sha256 '<retained bundle.json SHA>' plan --run-id d7-a2-main6592-01 --total 6592 --save-every 824 --eval-every 824 --output '<fresh private plan.json>'
```

Require exact Train 1,648 / Fresh Val 25 / Historical Val18 and 227 distinct Train source groups. The Reader verifies each product's SHA and spatial/crop identity, with nested A5/A4/pilot relocated inside scratch. Record archive and extracted bytes, member count, pack/extract/Reader times, code commit, bundle control and run plan SHA, and schedule SHA. Keep the initializer separate. Reuse the authorized `01_pretrained/aerial_swinb_si.pth` with its pinned SHA from D6.

## Proposed run after separate approval

| Item | Proposal |
| --- | --- |
| Run | `d7-a2-main6592-01`, D7 plan and checkpoint kind. Same D6 snapshot, optimizer/RNG verification and strict restore. |
| Model | Official SatlasPretrain 0.3.1 Aerial_SwinB_SI initializer, Swin-B, pretrained FPN, fresh two-class SEGMENT. |
| Training | Seed 0, FP32 batch 1, all parameters, AdamW LR 1e-4 / WD 0.01, CE. AMP, TF32, scheduler, scaler and augmentation off. |
| Schedule | Tile-uniform seeded shuffled cycles through `r2_train.make_plan`. Four exact cycles of 1,648, upper budget 6,592. Groups with additional eligible tiles contribute additional updates. |
| Checkpoints and evaluation | Step 0 metrics, then checkpoint and separate Fresh Val25 / Historical Val18 metrics at 824, 1648, 2472, 3296, 4120, 4944, 5768, 6592. The final point includes 43 existing five-panel PNGs. An early segment boundary may add a checkpoint. |
| Segment | Initially at most 824 updates, limited further to the next scheduled boundary so a segment writes at most one new checkpoint. 1,800 s soft process budget, 300 s reserve, 12 GiB peak reserved VRAM ceiling. Tune only the segment size using measured throughput and transfer time. |

Use [the D7 Notebook](../../notebooks/OUEM_D7_Segmented_Satlas_Training.ipynb) with the existing [D6 remote-readback and restore procedure](D6B_SEGMENTED_TRAINING.md). Stage code at the reviewed commit plus the ZIP, plan JSON and existing official weights once per runtime in fresh scratch. Require a free authorized GPU, compatible runtime software, an actual Drive quota reading (or independently verified fallback), and room for both a new save and independent API readback. Initial planning floors are **4 GB free Drive** and **8 GiB free scratch**. If actual checkpoint size, transfer time, or remaining quota invalidate the allowance, stop before the next segment and keep the last confirmed point. The soft time and memory checks work at existing phase boundaries. Eviction or a long indivisible update/evaluation may leave work after the last recovery point uncommitted.

Before training, save and independently read back the runtime marker, UTC start, software/device, quota, scratch, commit/plan pins, and previous verified marker/checkpoint on resume. Retain the actual disconnect/delete and observed fresh start evidence. The recorded runtime marker and operator record support the observed reset. Independent provider-side confirmation requires provider evidence. Report per-update compute timing from the existing logs separately from segment wall time and stage/upload/API-readback timing. Use one lineage with no concurrent continuations. Independently read back each committed checkpoint, Step 0, segment summary, runtime record and final comparison via Drive API using retained receipt SHAs. A mount-path hash alone does not establish remote durability.

D7 seals one `updates.jsonl` per checkpoint interval, including intervals closed by an off-cadence save. Each line retains `step`, `image_id`, `oam_id`, `crop_xywh`, `loss`, `seconds` and `memory`. For the final audit, verify each checkpoint's receipt before streaming its JSONL with `json.loads(line)`. Follow the accepted lineage in ascending `completed` order and compare the step, IDs and crop with each successive frozen schedule entry. From the previous checkpoint's `completed + 1` through this checkpoint's `completed`, require every step exactly once, including across session boundaries. A full run must cover steps 1–6,592. Keep `pending/updates.jsonl` and `error.json` as local diagnostics when a segment fails. Audit committed updates using the verified checkpoint receipts. D6 keeps `update-*.json`.

## Rolling Drive relay and durable archive

A D6 checkpoint was about 1.07 GB. Eight scheduled checkpoints alone are about **8.5 GB**, plus early checkpoints, evaluation and runtime evidence, the compressed bundle and the existing ~504 MB initializer. Transfer time and actual D7 checkpoint sizes remain to be measured. The 15 GB account ceiling is not current free space. Keep the current and preceding independently verified recovery points until durable archival is verified. At manageable boundaries, copy scheduled and needed interruption checkpoints, metrics, update logs, evaluation panels, segment records, verified runtime evidence and receipts to fresh GEEKOM and HDD folders using `d6b_relay.py --receipt-sha256 … --archive …`. Verify both against the same separately retained pins. Keep the run plan, final ZIP and code/initializer pins with the durable record. A pause for manual archive or capacity review preserves the current lineage. Drive cleanup requires owner approval after both copies pass. There is no automatic deletion, quota workaround or paid compute in this proposal.

Compare each cohort to its own Step 0 using the existing calculations and final panels. Report technical completion and cold-restore evidence across actual new sessions. The update count and training tiles both change from D6, so changes in metrics cannot isolate the effect of additional training data. The plan has no performance gate, threshold tuning or Val-driven checkpoint selection.
