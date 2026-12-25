"""Settings of the AI-fix overlay: environment variables ``TL_AIFIX_*``."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class AifixSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="TL_AIFIX_", env_file=".env", extra="ignore")

    ai_base: str = "trafficlens.ai.main"
    api_base: str = "trafficlens.api.main"
    # lỗi 1
    color_fix: bool = True
    color_min_conf: float = 0.4  # below: no colour ("không rõ màu"); calibrated on backend/data/eval/color_label
    color_margin: float = 0.0  # > 0: classify again on the centre (trims this share per side) — measured worse
    color_class_prompts: bool = False  # true: "a photo of a yellow bus" prompts — measured no better
    # lỗi 2 (+ colour voted on the winning class only)
    class_consistent: bool = True
    # lỗi 6
    strict_class_link: bool = True
    link_margin: float = 0.02  # ambiguous link (a rival within this appearance margin) → no link; 0 = off
    # motorbikes / people missing at 1–2 frames/s (ByteTrack association), and YOLO input size
    tracker_fix: bool = True
    tracker_iou_buffer: float = 0.5  # BIoU buffer ratio (0 = plain IoU)
    tracker_high_conf: float = 0.3  # original 0.5
    tracker_activation: float = 0.25  # original 0.3
    tracker_split: float = 0.8  # colour histograms less similar than this and boxes apart: another object, new track (0 = off)
    rider_fix: bool = True  # "person" boxes of riders become motorcycle / bicycle (CLIP, one more pass per person)
    detector_imgsz: int = 0  # 0 = ultralytics default (640)
    # lỗi 13: "Tìm cảnh tương tự"
    similar_same_class: bool = True
    similar_min_score: float = 0.0  # 0 = off (CLIP scores do not separate same / other vehicle, see README)
    similar_scene_seconds: float = 10.0  # same run, closer than this to the reference frame: same street scene
    similar_scene_penalty: float = 0.5
    # lỗi 5
    stopwords: str = "con"
    # semantic questions: CLIP embeds the whole question instead of the words the parser left over
    semantic_full_question: bool = True
    # "xe chở hai người", "người đi xe": the vehicle is meant, not pedestrians (questions.py)
    people_words: bool = True
    # lỗi 3: a truck track that CLIP does not see as a truck becomes "other" ("Phương tiện khác"); API: the words
    # "phương tiện khác", "jeepney", "xe van" … (others.py)
    other_vehicle: bool = True
    other_min_conf: float = 0.0  # > 0: a truck below this type confidence also becomes "other" (0 = off)
