"""ViCLIP-OT overlay of TrafficLens (Việc 3). No original file is changed; the original processes are started
through these entry points, exactly like scripts/milvus/milvus_overlay and scripts/eval/reid_overlay:

* AI worker → ``uvicorn viclip_overlay.ai:app``: the original AI service. ``build_engine`` is rebound so that
  - TL_VICLIP_MODE=replace: track embeddings, uploaded-image search and text queries use ViCLIP-OT
    (768-D; run with TL_VECTOR_DIM=768 and a new TL_QDRANT_COLLECTION). Colour stays on CLIP
    (TL_VICLIP_COLOR=clip) or uses ViCLIP-OT with Vietnamese colour prompts (TL_VICLIP_COLOR=viclip);
  - TL_VICLIP_MODE=rerank: the engine is the original CLIP one (index, Re-ID, colour unchanged); each indexed
    track also gets a ViCLIP-OT vector of its best-shot thumbnail in a side collection (TL_VICLIP_SIDE_COLLECTION).
  A route ``POST /v1/viclip/embed/text`` returns ViCLIP-OT text vectors (used by the API in rerank mode).
* API → ``uvicorn viclip_overlay.app:app``: the original create_app. In rerank mode Container.build gets a vector
  index that re-ranks the top-N semantic hits of CLIP with ViCLIP-OT (Vietnamese ``semantic_text``), fused by
  reciprocal rank fusion (k=60, report section 2.6.3). In replace mode the API is the original one.

The model is minhnguyent546/ViCLIP-OT (GPL-3.0) from the Hugging Face Hub, pinned by TL_VICLIP_REVISION.
"""
