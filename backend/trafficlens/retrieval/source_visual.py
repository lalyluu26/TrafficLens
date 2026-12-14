"""Clip ranking from vr_dres_bridge_20261117/visual_search.py."""
def fuse_clip_hits(results, limit=50):
    """Rank videos by mean best match across query frames, then unique keyframes.

    Each query frame gets one vote per video. Repeated database hits cannot
    increase support. A video absent from a frame's shortlist receives zero.
    """
    per_frame = []
    unique = {}
    for frame_hits in results:
        best = {}
        for hit in frame_hits:
            entity = hit.get('entity', {})
            video = entity.get('video_id')
            if not video:
                continue
            score = float(hit['distance'])
            best[video] = max(best.get(video, -1.0), score)
            key = (video, entity.get('frame_id'))
            if key not in unique or score > float(unique[key]['distance']):
                unique[key] = hit
        per_frame.append(best)
    videos = {video for frame in per_frame for video in frame}
    support = {video:sum(frame.get(video, 0.0) for frame in per_frame)/len(per_frame) for video in videos}
    ranked = sorted(unique.values(), key=lambda hit:(support[hit['entity']['video_id']], float(hit['distance'])), reverse=True)
    return [{**h, "video_score": support[h["entity"]["video_id"]]} for h in ranked[:limit]]
