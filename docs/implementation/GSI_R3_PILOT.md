# Komae and Kunitachi GSI canopy pilot — 2026-12-13

The bounded GEEKOM CPU pilot rendered and compared all three archived checkpoints at both OUEM R3 sites. All 150 scheduled windows ran, and the six scene/candidate results passed independent raster readback and QGIS display checks. The clearest qualitative pattern was reduced visible crown coverage at D7 Step3296 relative to D7 Step2472. The two images contain no independent canopy reference. The experiment supports follow-up questions about transfer and boundary stability. Formal acceptance and model selection remain open. [Issue #132](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/132) [Approved design](../GSI_R3_PILOT_PROPOSAL.md)

## Inputs and spatial preparation

The GSI shooting-period layer resolved both source mosaics to **Digital Japan Basic Map orthophotos (電子国土基本図（オルソ画像）), June–November 2019**. Two official z11 metadata polygons covered the full native XYZ mosaic rectangles, including the interpolation halo. The period is an area-level catalogue interval. Exact exposure day, within-period season, original optical resolution and survey-level alignment remain unknown. The source was reviewed under the layer-specific GSI source-credit terms. Original bytes and metadata are retained privately, with derived credit `国土地理院の地理院タイルを加工して作成` in the raster tags and acquisition record. [Layer definitions](https://maps.gsi.go.jp/layers_txt/layers1.txt) [Tile catalogue](https://maps.gsi.go.jp/development/ichiran.html#seamlessphoto) [GSI terms](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) [Shooting-period layer description](https://cyberjapandata.gsi.go.jp/legend/seamlessphoto.pdf)

| Site | GSI z18 JPEGs fetched once | Shooting-period tile | Input NW outer corner in EPSG:6677 | Cropped NW outer corner and R3 window |
| --- | --- | --- | --- | --- |
| Komae | 16; 328,064 B; x 232712–232715, y 103261–103264 | [11/1818/806](https://maps.gsi.go.jp/xyz/seamlessphoto_spec/11/1818/806.geojson) | `(-22720, -39704)` | `(-22692, -39732)`, rows and columns `160:400` |
| Kunitachi | 12; 253,474 B; x 232618–232621, y 103212–103214 | [11/1817/806](https://maps.gsi.go.jp/xyz/seamlessphoto_spec/11/1817/806.geojson) | `(-34449, -33501)` | `(-34421, -33529)`, rows and columns `184:376` |

Acquisition ran at 19:25 JST, 28 JPEGs totaling **581,538 B**. The two z11 GeoJSON records, tile URL/time/size/SHA and coverage evidence are kept with the original tiles. The driver checked the unchanged AOIs against the local OUEM R3 configs. It assembled native RGB at 0.597164 map m/px, transformed the 0.50 m destination cell centers to the source grid, then applied bilinear interpolation over valid contributing neighbors and rounded to uint8. Scene preparation took 0.57 s for Komae and 0.40 s for Kunitachi. Each 672 × 672 input had **451,584** valid cells. Each cropped result had **313,600** valid cells, including its entire R3 AOI. The GeoTIFF affine uses positive 0.50 m column steps and negative 0.50 m row steps. [R3 footprint record](https://github.com/iwamoto31206803-max/open-urban-environment-model/blob/cb8801402f6d74aa945c70b6efac67c1c204305e/docs/experiments/R3_COMMON_E2E_20261206.md) [Spatial driver](../../scripts/gsi_r3_pilot.py)

## CPU inference and technical checks

Model inference ran at code commit `efe41194e0d853e3c43a9343fcf0c588eb159645` from base `86294ffe3f8b7a56f29ef144014f247c4ad2fc25`. GEEKOM used an AMD Ryzen 7 6800H (16 logical CPUs), Windows Python 3.11.9, PyTorch 2.7.1+cpu, torchvision 0.22.1+cpu, SatlasPretrain 0.3.1, Rasterio 1.4.3 and pyproj 3.7.1. One model ran per process with four intra-op threads, one inter-op thread and batch size one. For each, the run checked the pinned receipt, payload SHA/size, step, binding, schedule and lineage fields. The driver strict-loaded the full saved Swin-B/FPN/SEGMENT model to CPU, verified its fingerprint, and rechecked it after each scene. The archived checkpoints were used read-only. [D7 and D6 candidate identities](../PROJECT_REVIEW_20261213.md#preservation-failure-evidence-and-direct-checks) [CPU model path](../../scripts/canopy_cpu_inference.py)

| Candidate | Checkpoint verification and load | First patch | Both sites, per-candidate wall time | Peak RSS / private commit |
| --- | ---: | ---: | ---: | ---: |
| D7 Step2472 | 2.69 s | 0.244 s | 15.78 s | 1,488 / 2,440 MiB |
| D7 Step3296 | 2.67 s | 0.246 s | 15.49 s | 1,488 / 2,439 MiB |
| D6 Step700 | 2.55 s | 0.242 s | 15.46 s | 1,482 / 2,433 MiB |

The first-window estimates for the remaining 49 forwards were 11.87–12.04 s per candidate. Available RAM at those checks was about 14.9 GiB. Each candidate completed 25 windows per site and zero skips. The driver used RGB/255, 224 px windows, 112 px strides, the fixed center weights and a 56 px trim. It fused both class scores and assigned class 1 only above 0.5, with ties as background. Outputs include aligned RGB, class-1 probabilities, binary masks, validity, overlap count, the within-overlap probability range and the unchanged R3 polygon. Invalid probability and mask values have NoData `-9999.0` and `255`, plus internal validity masks. All real pixels were supported. The synthetic checks exercised missing inputs, black RGB, tie, blending and GeoTIFF mask behavior.

A separate CPU process reopened the six result sets and checked SHA, matching RGB pixels, CRS, north-up affine, exact bounds/centers, dimensions, class values, NoData, per-pixel footprint and R3 alignment. QGIS 4.2.3 opened and rendered all eight layers per site in a dedicated GUI profile. Saved QGZs use relative paths. A separate readback resolved the layer paths and checked that the mask overlay preserved the RGB background, that the probability renderer covered the scene, and that both used the same framing. QGIS recognized the declared NoData values. Actual transparency across missing imagery could only be exercised on synthetic data because both real scenes had complete coverage. The first GUI canvas capture was susceptible to asynchronous repaint. The checked QGIS render uses the same project layers and a fixed square extent with a completed render job. [QGIS review script](../../scripts/gsi_r3_qgis_review.py)

## Qualitative transfer

The owner comparison includes registered full-scene and R3-core contact sheets, identical across the three candidates, and QGIS probability and mask views. The counts below describe **predicted** pixels. These are proportions of the saved classification footprint and carry no accuracy or reference-canopy meaning.

| Site | D7 Step2472 scene / R3 | D7 Step3296 scene / R3 | D6 Step700 scene / R3 |
| --- | ---: | ---: | ---: |
| Komae | 5,875 / 1,259 | 2,619 / 656 | 3,893 / 771 |
| Kunitachi | 11,269 / 1,031 | 6,669 / 827 | 6,332 / 674 |

- **Komae.** All candidates delineated the main green crown beside the diagonal road in the northeastern part of the AOI. Step3296 produced thinner, disconnected positives along the green strip on the AOI's eastern edge. In the west context, Step2472 and Step700 retained a largely connected canopy-shaped patch where Step3296 left smaller separated pieces. The pale field to the northwest and broad roof interiors generally stayed background.
- **Kunitachi.** All candidates found the larger crown group along the southern AOI edge and the distinct crowns east of the AOI. In the eastern context, Step2472 connected more of the elongated canopy beside roofs, whereas the other two showed smaller separated patches. Within the AOI the small crowns varied across candidates, particularly under shadow and beside roofs. A few positives touch roof/vegetation edges, where the image alone leaves ambiguity. The large dark rectangular surface near the middle of the AOI generally stayed background.
- The masks showed no obvious straight break repeatedly aligned with the inference grid or source XYZ mosaic at the inspected scales. Window predictions did vary. The 95th percentile of the within-overlap probability range was 0.028–0.102 across the six outputs. This is a model/context consistency diagnostic. Some small crown gaps and edge positives could reflect image season, shadow, source resampling or model behavior.

**Next research decision.** Review the disagreement crops with OUEM, starting with narrow/shadowed crowns at the Komae east edge and the adjacent roofs and contiguous canopy in the Kunitachi east context. Use the existing probabilities and per-window overlap-range rasters to ask whether the disagreement occurs mainly at uncertain boundaries or across a whole object. If the two sites are too narrow in scene type or acquisition season to resolve that question, commission a separately scoped comparison on a small number of dated, representative scenes before proposing new labels, training or a model change. Protect official Test and GT54. The pilot supplies no basis for a threshold change, final checkpoint selection, GSI accuracy rating, commercial clearance or production acceptance. Formal R1 remains **0/150 HOLD**.

## Local execution and review

Use the existing segmentation CPU venv in an ordinary PowerShell. Supply the approved z11 metadata files under `source-metadata`, the existing OUEM R3 config directory and a private JSON mapping each candidate to its verified `folder`, `run_id`, `step`, `binding_sha256`, `receipt_sha256`, `sha256` and `size`. Keep the pin file and all artifacts outside tracked paths. Cite the original accepted receipts when preparing the pins. Reuse the archived JPEGs for the completed sites.

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = '<private evidence root>'
$r3 = '<OUEM checkout>/config/r3'
# Run acquire only when the approved payload is absent. Reuse the result on reruns.
& $py -B scripts/gsi_r3_pilot.py acquire "$root/imagery" --metadata "$root/source-metadata"
& $py -B scripts/gsi_r3_pilot.py prepare "$root/prepared" --source "$root/imagery" --metadata "$root/source-metadata" --r3 $r3
# Create predictions once, then use a fresh subdirectory per candidate.
New-Item -ItemType Directory -Path "$root/predictions" | Out-Null
foreach ($m in 'd7-2472','d7-3296','d6-0700') {
    & $py -B scripts/gsi_r3_pilot.py infer "$root/predictions/$m" --prepared "$root/prepared" --pins "$root/checkpoint-pins.json" --candidate $m
    if ($LASTEXITCODE -ne 0 -and $m -like 'd7-*') { throw 'Required D7 run held. Refer to run.json.' }
}
& $py -B scripts/gsi_r3_pilot.py compare "$root/comparison-reviewed" --prepared "$root/prepared" --predictions "$root/predictions"
```

Run each stage only after checking the preceding evidence. Preparation and comparison report a separate HOLD if one site fails. For QGIS, launch the installed application in a dedicated profile with the script. Open the saved site QGZs and toggle one mask or probability layer at a time with the RGB and R3 boundary visible.

```powershell
$env:OUEM_GSI_R3_ROOT = (Resolve-Path $root).Path
$env:OUEM_GSI_R3_QGIS_OUTPUT = Join-Path $env:OUEM_GSI_R3_ROOT 'qgis-reviewed'
$code = (Resolve-Path 'scripts/gsi_r3_qgis_review.py').Path
& '<OSGeo4W>/bin/qgis.bat' --nologo --noversioncheck --noplugins --profiles-path "$root/qgis-profile-reviewed" --code $code
```

The local evidence index links inputs, prepared scenes, run records, contact sheets and projects. The exact location, private pins and reproduction parameters are retained with that index. The checked focused tests were `tests/test_gsi_r3_pilot.py`, `tests/test_m1_2c_gsi_audit.py` and `tests/test_d6b.py` (20 passed). The D6/D7 synthetic tests require a fresh external NTFS temporary directory with hard-link support. The project-wide suite was outside this targeted validation.

**D7 ancillary preservation.** Read-only retrieval of the saved December 13 diagnostic Notebook matched the accepted 44,544 B and SHA-256. New GEEKOM and verified external HDD copies both passed readback against the same pin. The earlier failed-E and training archives remain separate. [Accepted diagnostic record](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/128#issuecomment-7666791945)
