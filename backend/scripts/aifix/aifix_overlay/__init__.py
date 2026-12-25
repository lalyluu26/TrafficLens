"""AI fixes of "Báo cáo lỗi TrafficLens" (Nhóm 10, commit 26efc82) as an overlay: no original file is changed.

The original processes are started through these entry points (like scripts/milvus and scripts/viclip); each patch
can be switched off with its TL_AIFIX_* variable:

* AI worker → ``uvicorn aifix_overlay.ai:app`` (base app: TL_AIFIX_AI_BASE, default trafficlens.ai.main;
  viclip_overlay.ai to combine with ViCLIP-OT)
  - lỗi 1 (sai màu): colour re-classified on the centre of the crop (TL_AIFIX_COLOR_MARGIN trimmed on each side)
    with class-specific prompts ("a photo of a yellow bus"); below TL_AIFIX_COLOR_MIN_CONF no colour is given;
  - lỗi 2 (nhãn và ảnh khác vật thể): the best-shot thumbnail and the appearance embedding of a track are taken
    only from the frames of the class that won the vote (TL_AIFIX_CLASS_CONSISTENT);
  - lỗi 3 (xe lạ thành "xe tải"): a truck track whose appearance vector is closer to a jeepney / van / bus / car
    prompt than to the truck prompt becomes "other" (TL_AIFIX_OTHER_VEHICLE, patches.other_vehicle);
  - lỗi 6 (truy vết nối nhầm loại xe), linking side: two tracks of different classes never link, unless their
    plates match exactly (TL_AIFIX_STRICT_CLASS_LINK). TL_LINK_THRESHOLD / TL_TRACE_THRESHOLD are plain env vars.
* API → ``uvicorn aifix_overlay.app:app`` (base app: TL_AIFIX_API_BASE, default trafficlens.api.main;
  detrac_overlay.app on the UA-DETRAC stack, viclip_overlay.app with ViCLIP-OT)
  - lỗi 6, trace side: same class rule as the worker;
  - lỗi 5 ("con người" → semantic word "con"): extra stopwords TL_AIFIX_STOPWORDS (default "con");
  - lỗi 3: label, words and LLM schema entry of the type "other" (others.py); the whole question for CLIP
    (TL_AIFIX_SEMANTIC_FULL_QUESTION) and the meaning of "người" (questions.py, TL_AIFIX_PEOPLE_WORDS).
"""
