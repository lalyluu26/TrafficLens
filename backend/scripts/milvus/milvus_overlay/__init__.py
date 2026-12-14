"""Milvus overlay of TrafficLens: the vector index of traffic events lives in Milvus instead of Qdrant.

Nothing of trafficlens/ or spark/ is modified. The overlay hands a ``MilvusVectorIndex`` (same methods as
trafficlens.infra.vectors.VectorIndex) to the original code at its two injection points:

* API      → ``uvicorn milvus_overlay.app:app``: the original create_app / Container.build with vectors=Milvus;
* Spark    → ``scripts/milvus/spark_milvus_job.py``: the original spark/stream_job.py with a Milvus index.

Started by docker-compose.milvus.yml; settings come from the TL_MILVUS_* environment variables (config.py).
"""
