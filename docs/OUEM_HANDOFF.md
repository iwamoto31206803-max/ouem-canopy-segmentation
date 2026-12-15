# OUEM model handoff

**PoC v0.1** packages D7 Step2472 for same-owner private noncommercial research. Preserve v0.1 and its [runnable patch contract](implementation/OUEM_CANOPY_POC_V01.md) as the immutable reference.

1. On 2026-12-14 JST, the provider closed #134 on handoff readiness following the merge of PR #135. [Provider-side closeout](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/134#issuecomment-7687703684)
2. Later that day, OUEM independently accepted the saved Step2472 probability, mask and validity rasters as technically eligible horizontal evidence for same-owner private noncommercial research on the two Komae/Kunitachi R3 grids. The provider recorded this acceptance as a follow-up on the closed #134. OUEM requested no provider correction and selected no 1 m occupancy threshold. Deployment of the model or CPU CLI requires its own review. [OUEM #288 independent acceptance](https://github.com/iwamoto31206803-max/open-urban-environment-model/issues/288#issuecomment-7691103408) · [Provider follow-up](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/134#issuecomment-7693885195)

## Responsibilities
This repository owns RGB segmentation model research, training, metrics, provenance, and reproducible inference settings. OUEM owns geospatial image acquisition, CRS and GSD handling, wide-area tiling, mask georeferencing, polygonization, CHM integration, simplified 3D canopy and environmental evaluation.

The [Komae/Kunitachi GSI pilot proposal](GSI_R3_PILOT_PROPOSAL.md) specifies the exchange for two bounded scenes. A spatially referenced RGB scene and validity manifest feed a CPU inference driver. Predictions retain the input grid, with a recorded crop and local GIS readback. The pilot used OUEM's existing R3 footprints.

The [Issue #132 pilot record](implementation/GSI_R3_PILOT.md) shows this exchange with both R3 footprints and three archived candidates. The private QGIS projects retain the RGB, AOI, probability and mask layers on the same spatial grid. Wider orchestration, downstream integration and formal acceptance require their own evidence.

For the first PoC, OUEM can read the saved Step2472 GeoTIFFs with its existing GIS stack. For new prepared RGB, call the segmentation CPU entry in a separate process and exchange one NPZ patch at a time. OUEM owns the real grid, georeferencing, 1 m aggregation and Envelope. Segmentation owns model identity, tensor conversion, class scores and the documented reference fusion.

[D8 segmentation research](D8_RESEARCH_DESIGN.md) proceeds independently of OUEM's point-cloud and 3D work. A later replacement requires a separately versioned candidate, reproducible comparison to v0.1 under the documented inference settings, and downstream review. The R5-E technical acceptance covers saved horizontal raster evidence for internal research. 3D validity, segmentation accuracy, and operational or commercial use require separate evidence and decisions.

## Model package requirements
- Architecture, model and checkpoint revision, checksum, dependency versions, seed, experiment ID and training config.
- Dataset and annotation lineage, split grouping, source hashes, evaluation and license restrictions.
- Input: RGB order, dtype, range, dimensions, GSD assumptions, normalization, resizing and nodata policy.
- Output: logits/probability/mask semantics, class mapping, threshold, tiling, overlap, padding and postprocessing.
- Golden input/output inference fixture with checksums and documented tolerances.
- Metrics: IoU, F1, precision, recall, canopy area bias, patch and boundary performance, domain-shift failures.

## Integration acceptance
The integration must preserve the documented imagery grid, preprocessing and inference semantics. Validate tile seams, spatial transforms and downstream polygons in OUEM. Any commercial deployment of the pretrained and fine-tuned weights requires a separate rights decision. Nationwide generalization remains unproven until independent evaluation.
