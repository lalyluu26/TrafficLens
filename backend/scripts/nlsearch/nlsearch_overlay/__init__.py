"""Natural-language search for the default stack (Re-ID vectors, two-class detector). No original file is changed.

What the default stack (docker-compose.yml) cannot do, and what this overlay adds:

* "xe tải" finds nothing, because models/yolo_weight.pt only knows xe_may and o_to
  → detector.py adds the vehicles YOLOv8n (COCO) finds, vehicle_type.py lets CLIP decide car / truck / bus.
* "xe chở hàng phủ bạt", "có thùng màu xanh" … are not ranked, because OSNet vectors cannot be compared with text
  → textindex.py keeps a second Qdrant collection with the CLIP vector of each track's best picture;
    ranking.py ranks the attribute matches with it.
* "xe đầu kéo", "xe bồn", "xe ba gác" … are not understood as trucks → words.py.
* OSNet / MobileNetV2 are several times slower than they need to be on a CPU (denormal floats) → speed.py.

Entry points: ``uvicorn nlsearch_overlay.ai:app`` (AI worker) and ``uvicorn nlsearch_overlay.app:app`` (API).

For npm run dev:offline (CLIP vectors, YOLOv8n) only the vehicle types are used, with a more careful rule:
sure_types.py, entry point ``uvicorn nlsearch_overlay.offline_ai:app`` on top of dualbranch and aifix.
"""
