"""Identity from ingestion-pilot-20261117/L01_V002/identity.json."""
import math
from ..core.errors import ServiceUnavailableError

EXPECTED_SHA256 = "c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033"
MODEL = "ViT-H-14-378-quickgelu"
CHECKPOINT = "dfn5b"
DIMENSION = 1024


def validate_vector(values, dim: int) -> list[float]:
    if (
        not isinstance(values, list)
        or len(values) != dim
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)
        or abs(math.hypot(*values) - 1) > 1e-3
    ):
        raise ServiceUnavailableError("Vector khung hình sai số chiều hoặc chưa chuẩn hóa L2.")
    return values


