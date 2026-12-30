"""Two-branch overlay of TrafficLens: one encoder for cars, one for motorbikes, and questions about two objects
("xe máy đỏ cạnh ô tô xanh"). No original file is changed; the original processes start through these entry points:

* AI worker → ``uvicorn dualbranch_overlay.ai:app``: detection, tracking and storage stay the original ones. Each track
  also gets its boxes and turn (table ``dual_track_boxes``) and its crops in ``car_vecs`` or ``moto_vecs`` (Qdrant).
* API → ``uvicorn dualbranch_overlay.app:app``: a question "subject – relation – anchor" is answered by two parallel
  searches and a spatial-temporal pair reranker; every other question goes to the original search.

Modules without a dependency on torch or trafficlens (also imported by ../training): branches, motion, matching, text.

Sources (details, and what was adapted, in ../README.md):
  MVR    Zhang et al., PLOS ONE 2025, doi 10.1371/journal.pone.0327468: motion module, fusion, match control, pruning
  KSE    Ma et al., KSE 2025: Re-ID query matching by voting (Algorithm 1)
  MoRe   Figueiredo et al., WACV 2021: rider + motorbike crop
  HCMIU  Le et al., CVPRW 2023 (HCMIU-CVIP): dual-stream CLIP of the car branch, standardised text
"""
