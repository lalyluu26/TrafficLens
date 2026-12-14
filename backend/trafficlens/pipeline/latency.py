"""Wall-clock latency of an image-batch acknowledgement, excluding end markers."""
import math


def image_ack_latency(produced_at: float | None, acknowledged_at: float) -> float | None:
    if produced_at is None or not math.isfinite(produced_at) or produced_at <= 0:
        return None
    latency = acknowledged_at - produced_at
    # A clock moving backwards is not a measured zero-latency acknowledgement.
    return latency if math.isfinite(latency) and latency >= 0 else None
