"""Milvus vector factory for the durable AI worker; business pipeline stays unchanged."""
from trafficlens.ai import main as original
from .config import MilvusSettings
from .vectors import MilvusVectorIndex


def build_worker_vectors(settings):
    return MilvusVectorIndex.connect(MilvusSettings(), settings.vector_dim)


original.build_worker_vectors = build_worker_vectors
app = original.app
