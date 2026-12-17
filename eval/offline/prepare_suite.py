"""Materialize the manually observed case definitions. No API, AI or test execution.

Refuses to replace an existing case so reviewed annotations cannot be lost.
"""
from pathlib import Path
import json
import shutil

from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    # Identifiers below are independent visual observation IDs, never AI track IDs.
    observations = {
        "b1_white_sedan": (1, 1, "car", "white", [0, 3], 1, [548, 530, 708, 624], "Sedan trắng ở tiền cảnh, đi chéo từ phải sang trái; kính tối, đuôi ngắn."),
        "b1_black_mpv": (1, 1, "car", "black", [0, 8], 1, [870, 410, 982, 497], "MPV tối màu dài, mâm sáng, từ giữa phải xuống trái."),
        "b1_dark_car": (1, 1, "car", None, [4, 14], 10, None, "Ô tô tối màu thứ hai đi từ đường phía trên xuống trái; chưa chốt màu đen/xám."),
        "b1_white_suv": (1, 1, "car", "white", [11, 19], 15, None, "Ô tô trắng thân cao đi phía trước xe hatchback bạc ở nửa cuối clip."),
        "b1_motorcycle": (1, 1, "motorcycle", None, [0, 2], 1, [95, 559, 183, 642], "Xe máy ở dưới trái, người lái áo cam/xanh; màu áo không được coi là màu xe."),
        "b2_red_sedan": (2, 1, "car", "red", [9, 14], 10, [287, 343, 461, 422], "Sedan đỏ phía trên chiếc hatchback đỏ, đi từ trái sang phải."),
        "b2_red_hatch": (2, 1, "car", "red", [9, 14], 10, [258, 393, 478, 493], "Hatchback đỏ gần máy quay hơn sedan, phần đuôi tròn/cao."),
        "b2_black_mpv": (2, 1, "car", "black", [1, 7], 3, None, "MPV đen thân dài đi từ trái sang phải, phía xa biển Hàng Bài."),
        "b2_motorcycle": (2, 1, "motorcycle", None, [0, 2], 1, None, "Nhóm xe máy qua giữa giao lộ; cần tách từng xe và theo dõi xuyên khung hình."),
        "b3_motorcycle": (3, 1, "motorcycle", None, [0, 2], 1, None, "Xe máy tiền cảnh đi qua vạch sang đường, người lái áo xanh; cần tách các xe khác."),
        "b3_silver_suv": (3, 1, "car", "silver", [0, 5], 1, None, "SUV bạc đi từ trái sang phải, bị thân cây và biển xanh che khuất từng đoạn."),
        "e1_white_suv": (1, 2, "car", "white", [10, 19], 16, None, "SUV trắng thân cao, kính đen, đi từ phải xuống trái giữa nhiều xe máy."),
        "e1_silver_car": (1, 2, "car", "silver", [5, 16], 12, None, "Ô tô bạc đi trước SUV trắng; không gộp với xe trắng chỉ do ánh sáng."),
        "e2_bus": (2, 2, "bus", "blue", [0, 19.967], 1, [407, 165, 691, 366], "Xe buýt xanh dương/cyan thân lớn, mảng quảng cáo xanh đậm, hình trắng ở đuôi; đi từ trái lên đường trên phải và còn trong hàng xe xa."),
        "e2_white_suv": (2, 2, "car", "white", [2, 10], 3, None, "SUV trắng đi từ trái lên đường phía trên phải; phân biệt van trắng thân hộp xuất hiện sau."),
        "e2_white_mpv": (2, 2, "car", "white", [8, 14], 10, [476, 187, 604, 246], "MPV trắng dài đi phía sau xe tải thùng bạt; không phải van giao hàng trắng."),
        "e3_black_suv": (3, 2, "car", "black", [0, 5], 5, [0, 490, 254, 655], "SUV đen thân cao đi từ phải sang trái, mất một phần sau thân cây."),
        "e3_black_sedan": (3, 2, "car", "black", [12, 18], 13, [232, 548, 533, 677], "Sedan đen thứ hai, thân thấp hơn SUV, đi từ trái sang phải."),
        "e3_cyan_mpv": (3, 2, "car", "blue", [3, 13], 5, [343, 528, 588, 659], "MPV xanh ngọc/turquoise có chữ sáng bên hông, từ trái lên đường bên phải; màu xanh ngọc không đồng nhất chắc chắn với nhãn blue của AI."),
    }
    specs = [
        ("vehicle_type", "Tìm ô tô", 1, ["b1_white_sedan", "b1_black_mpv", "b1_dark_car", "b1_white_suv"]),
        ("vehicle_type", "Tìm xe máy", 3, ["b3_motorcycle"]),
        ("color", "Tìm xe màu trắng", 1, ["b1_white_sedan", "b1_white_suv"]),
        ("color", "Tìm xe màu đỏ", 2, ["b2_red_sedan", "b2_red_hatch"]),
        ("type_color", "Tìm ô tô màu đen", 2, ["b2_black_mpv"]),
        ("camera_filter", "Tìm xe máy", 2, ["b2_motorcycle"]),
        ("time_filter", "Tìm ô tô", 3, ["b3_silver_suv"]),
        ("vietnamese_unaccented", "tim xe may", 1, ["b1_motorcycle"]),
        ("image_upload", None, 1, ["b1_white_sedan"]),
        ("similarity", None, 2, ["b2_red_hatch"]),
        ("vehicle_type", "Tìm xe buýt", 2, ["e2_bus"]),
        ("color", "Tìm xe màu đen", 3, ["e3_black_suv", "e3_black_sedan"]),
        ("type_color", "Tìm ô tô màu trắng", 1, ["e1_white_suv"]),
        ("type_color", "Tìm xe buýt màu xanh dương", 2, ["e2_bus"]),
        ("camera_filter", "Tìm ô tô", 3, ["e3_black_suv", "e3_black_sedan", "e3_cyan_mpv"]),
        ("time_filter", "Tìm ô tô", 1, ["e1_white_suv", "e1_silver_car"]),
        ("english", "Find white cars", 2, ["e2_white_suv", "e2_white_mpv"]),
        ("image_upload", None, 3, ["e3_cyan_mpv"]),
        ("similarity", None, 3, ["e3_black_sedan"]),
        ("no_results", "Tìm xe tải màu hồng", 3, []),
    ]
    def observation(key, folder):
        cam, split, kind, color, interval, second, bbox, description = observations[key]
        stem = f"camera{cam}_offline_{split}"
        filename = f"{key}_at_{second:02d}s.jpg"
        shutil.copyfile(ROOT / f"data/evidence/{stem}/frame_{second:02d}.jpg", folder / "evidence" / filename)
        return {"object_id": key, "vehicle_type": kind, "color": color, "description": description,
                "camera_id": f"CAM-0{cam}", "video": stem + ".mp4", "appearance_seconds": interval,
                "boundary_precision": "observed_seconds_not_frame_exact", "evidence": [
                    {"image": "evidence/" + filename, "offset_seconds": second, "bbox_xyxy": bbox,
                     "bbox_note": "Hộp quan sát thủ công trên ảnh 1280x720; không lấy từ AI." if bbox else "Chưa khoanh hộp; cần xác minh từng đối tượng."}]}
    for number, (group, query, camera, keys) in enumerate(specs, 1):
        test_id = f"test_{number:02d}"
        folder = ROOT / test_id
        if (folder / "test_case.json").exists():
            raise FileExistsError(f"Refusing to replace {test_id}")
        for sub in ("evidence", "results"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        split_number = 1 if number <= 10 else 2
        video = f"camera{camera}_offline_{split_number}.mp4"
        objects = [observation(key, folder) for key in keys]
        filters = {"camera": f"CAM-0{camera}", "date": "", "start": "", "end": ""}
        if group == "time_filter":
            filters["time_window"] = {"basis": "run.startAt", "offset_seconds": [0, 19], "timezone": "+07:00", "resolution": "minute", "note": "Chọn ngày và các phút chứa clip theo startAt thực tế; không giả lập lọc giây mà API không hỗ trợ."}
        input_data = {"mode": "text", "query": query or ""}
        relevance = "Mọi đối tượng thực tế phù hợp truy vấn trong đúng video/camera; không dựa vào nhãn AI. Danh sách hiện tại có thể mới là các đối tượng đã nhìn rõ."
        if group == "image_upload":
            seed = objects[0]
            evidence = seed["evidence"][0]
            with Image.open(folder / evidence["image"]) as frame:
                frame.crop(evidence["bbox_xyxy"]).save(folder / "evidence/query.jpg", quality=95)
            input_data = {"mode": "image", "image": "evidence/query.jpg", "query_observation": seed,
                          "crop_xyxy": evidence["bbox_xyxy"]}
            relevance = ("Sedan trắng có hình dáng thân xe tương tự ảnh; chấp nhận chính xe truy vấn. Loại SUV/van, xe bạc, xe máy; không dùng biển số không đọc rõ." if number == 9 else
                         "MPV xanh ngọc thân cao/dài giống ảnh, chấp nhận chính xe truy vấn; loại sedan, xe máy và ô tô khác màu. Không coi mọi xe nhãn blue là phù hợp.")
        elif group == "similarity":
            seed_key = "b2_red_sedan" if number == 10 else "e3_black_suv"
            seed = observation(seed_key, folder)
            input_data = {"mode": "image", "reference_object_id": seed_key, "reference_observation": seed,
                          "binding": "bindings.json: references[reference_object_id]; phải duyệt ảnh, thời gian và nguồn trước khi gắn result_id"}
            relevance = ("Xe con đỏ đang di chuyển qua giao lộ, chấp nhận sedan/hatchback; loại chính sedan tham chiếu, xe đỗ bên đường, xe máy và xe khác màu. Tập ứng viên dự kiến: hatchback đỏ b2_red_hatch." if number == 10 else
                         "Xe con đen đang di chuyển, chấp nhận SUV/sedan; loại SUV tham chiếu, ô tô đỗ tiền cảnh, xe máy và xe khác màu. Tập ứng viên dự kiến: sedan đen e3_black_sedan.")
        criteria = {"min_precision": .8, "min_recall": .8, "empty_result_required": group == "no_results",
                    "gates": ["Ground Truth VERIFIED và exhaustive", "Đúng video/camera/run, media SHA-256 khớp", "Mọi kết quả được đối chiếu ảnh/thời gian/đặc điểm; không dùng duy nhất AI ID"],
                    "not_fail_when": ["MISSING_DATA", "NEEDS_MANUAL_VERIFICATION", "NOT_RUN", "ERROR"]}
        case = {"schema_version": 1, "id": test_id, "title": query or ("Tra cứu bằng ảnh sedan trắng" if number == 9 else "Tra cứu bằng ảnh MPV xanh ngọc" if number == 18 else "Tìm xe tương tự từ đối tượng tham chiếu"),
                "split": "baseline" if split_number == 1 else "extended", "group": group, "status": "NOT_RUN",
                "input": input_data, "filters": filters, "scope": {"videos": [{"name": video, "path": "../data/" + video, "camera_id": f"CAM-0{camera}"}],
                "offset_seconds": [0, 20], "end_exclusive": True, "restriction": "Một video/run tra cứu được trên camera; runner chặn nếu camera còn run khác. Không lọc hậu kỳ."},
                "relevance_definition": relevance, "pass_criteria": criteria}
        verified = number in (11, 14)
        notes = ("Đã quan sát contact sheet 0–19s và ảnh gốc tại 1s, 7s, 10s, 12s: một xe buýt xanh đi từ tiền cảnh vào hàng xe xa, không thấy xe buýt khác trong clip. Đối chiếu kết quả vẫn cần ảnh vì DTO không có bbox." if verified else
                 "NEEDS_MANUAL_VERIFICATION: đã quan sát video qua ảnh trích mỗi giây; chưa khẳng định danh sách đầy đủ, chưa chốt ranh giới từng track/xe bị che khuất. Không được dùng danh sách tạm này làm tổng số đối tượng để tính Recall.")
        if group == "no_results":
            notes = "NEEDS_MANUAL_VERIFICATION: không thấy xe tải hồng trên ảnh mỗi giây 0–19s, nhưng chưa duyệt toàn bộ 600 khung hình để khẳng định vắng mặt. Danh sách rỗng hiện tại KHÔNG phải Ground Truth âm đã xác minh."
        if group in ("image_upload", "similarity"):
            notes += " Tập phù hợp được định nghĩa trước, không lấy từ thứ hạng AI; cần rà soát các ứng viên còn nhỏ/che khuất theo định nghĩa này."
        truth = {"schema_version": 1, "test_id": test_id, "status": "VERIFIED" if verified else "NEEDS_MANUAL_VERIFICATION",
                 "exhaustive": verified, "absence_verified": False, "provenance": "Quan sát trực tiếp ảnh trích từ 6 video gốc, không đọc kết quả AI hoặc dữ liệu track hiện tại.",
                 "review_method": "Contact sheet từng giây 0–19 và ảnh gốc có đánh dấu mốc thời gian; mọi video được giải mã đủ frame.",
                 "verification_notes": notes, "reviewer": "Codex visual inspection" if verified else None,
                 "objects": objects, "relevance_definition": relevance, "pass_criteria": criteria,
                 "evidence_index": f"../data/evidence/{Path(video).stem}/contact_sheet.jpg",
                 "manual_checklist": [] if verified else ["Duyệt video chậm/toàn bộ frame, thêm mọi đối tượng còn thiếu và tách các xe trong nhóm.", "Ghi khoảng xuất hiện và bbox/ảnh cho từng đối tượng, chốt loại và màu xe.", "Với ảnh/tương tự: rà tập phù hợp và loại đối tượng tham chiếu nếu cần.", "Với test_20: xác minh vắng mặt trên toàn bộ phạm vi trước absence_verified=true.", "Ghi người duyệt, đổi status=VERIFIED và exhaustive=true chỉ sau khi hoàn tất."]}
        for name, value in (("test_case.json", case), ("ground_truth.json", truth)):
            (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    bindings = {"videos": {v["name"]: {"source_id": None, "run_id": None, "camera_id": v["camera_id"]} for v in json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))},
                "references": {key: {"verified": False, "reviewer": "", "result_id": None, "thumbnail_sha256": None, "evidence": ""} for key in ("b2_red_sedan", "e3_black_suv")}}
    (ROOT / "bindings.example.json").write_text(json.dumps(bindings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
