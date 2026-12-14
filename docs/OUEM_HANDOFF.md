# OUEM model handoff

**PoC v0.1** packages D7 Step2472 for bounded, same-owner internal research after independent review. The [runnable patch contract and first integration proposal](implementation/OUEM_CANOPY_POC_V01.md) document the model pins, reference check and local handoff. The requirements below govern later integration and acceptance decisions.

## Responsibilities
This repository owns RGB segmentation model research, training, metrics, provenance, and reproducible inference settings. OUEM owns geospatial image acquisition, CRS and GSD handling, wide-area tiling, mask georeferencing, polygonization, CHM integration, simplified 3D canopy and environmental evaluation.

The [Komae/Kunitachi GSI pilot proposal](GSI_R3_PILOT_PROPOSAL.md) specifies the exchange for two bounded scenes. A spatially referenced RGB scene and validity manifest feed a CPU inference driver. Predictions retain the input grid, with a recorded crop and local GIS readback. The pilot would use OUEM's existing R3 footprints and follow the same responsibilities as eventual integration. The proposal requires a separate execution decision.

The [Issue #132 pilot record](implementation/GSI_R3_PILOT.md) shows this exchange with both R3 footprints and three archived candidates. The private QGIS projects retain the RGB, AOI, probability and mask layers on the same spatial grid. Wider orchestration, downstream integration and formal acceptance require their own evidence.

For the first PoC, OUEM can read the saved Step2472 GeoTIFFs with its existing GIS stack. For new prepared RGB, call the segmentation CPU entry in a separate process and exchange one NPZ patch at a time. OUEM owns the real grid, georeferencing, 1 m aggregation and Envelope. Segmentation owns model identity, tensor conversion, class scores and the documented reference fusion.

## Model package requirements
- Architecture, model and checkpoint revision, checksum, dependency versions, seed, experiment ID and training config.
- Dataset and annotation lineage, split grouping, source hashes, evaluation and license restrictions.
- Input: RGB order, dtype, range, dimensions, GSD assumptions, normalization, resizing and nodata policy.
- Output: logits/probability/mask semantics, class mapping, threshold, tiling, overlap, padding and postprocessing.
- Golden input/output inference fixture with checksums and documented tolerances.
- Metrics: IoU, F1, precision, recall, canopy area bias, patch and boundary performance, domain-shift failures.

## Integration acceptance
The integration must preserve the documented imagery grid, preprocessing and inference semantics. Validate tile seams, spatial transforms and downstream polygons in OUEM. Any commercial deployment of the pretrained and fine-tuned weights requires a separate rights decision. Nationwide generalization remains unproven until independent evaluation.
