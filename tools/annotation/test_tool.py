"""Run from tools/annotation using python -m unittest -v."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from common import ROOT, videos, write_json, iou
from labels import kappa, metrics, validate
from prepare import unique_motos, choose, reviewed_tracks
from storage import Store, LEGACY_COLUMNS, encode_csv
from append_batch import append
from split_sample import split_sample


def fixture(folder):
    vids = [dict(video_id=v, frames=10, width=960, height=540, samples=1, xml_tracks=1,
                 weather="sunny", cars=1, motos=0, detected_motos=0) for v in videos(ROOT/"videos.json")]
    box = [10,20,60,80]
    samples = [dict(sample_id=f"s{i}", video_id=v["video_id"], track_id=str(i), frame_id=1,
                    bbox=box, views=[dict(frame_id=1,bbox=box)], timestamp=0.,
                    initial=dict(vehicle_type="car", color="blue", direction="down")) for i,v in enumerate(vids)]
    write_json(folder/"batch.json", dict(videos=vids, samples=samples))


ROW = dict(status="done", vehicle_type="car", color="red", direction="down", bbox=[10,20,60,80])


class ToolTests(unittest.TestCase):
    def test_reviewed_csv_only_contains_confirmed_samples(self):
        self.store.save("A", {"s0": ROW, "s1": dict(ROW, status="review"),
                              "s2": dict(ROW, status="pending"), "s3": dict(ROW, status="rejected")})
        response = self.client.get("/api/csv?who=A&reviewed=true")
        rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
        self.assertEqual([(r["sample_id"],r["status"]) for r in rows], [("s0","done")])
        self.assertEqual(len(list(csv.DictReader(io.StringIO(
            self.client.get("/api/csv?who=A").content.decode("utf-8-sig"))))), 10)

    def test_split_mixed_track_preserves_progress_and_separates_views(self):
        batch = json.loads((self.path/"batch.json").read_bytes())
        sample = batch["samples"][0]
        sample["initial"]["vehicle_type"] = "motorcycle"
        sample["track_id"] = "mixed"
        sample["views"] = [dict(frame_id=n,bbox=[n,20,n+40,80]) for n in (1,4,7)]
        sample["track_frames"] = {str(v["frame_id"]):v["bbox"] for v in sample["views"]}
        batch["videos"][0].update(fps=30,cars=0,motos=1)
        write_json(self.path/"batch.json",batch)
        images = self.path/"images"/sample["video_id"]
        images.mkdir(parents=True)
        for view in sample["views"]:
            (images/f"img{view['frame_id']:05}.jpg").write_bytes(b"frame")
        self.store = Store(self.path,self.db)
        self.store.save("A",{"s0":dict(ROW,status="review"),"s1":ROW})
        self.store.save("B",{"s2":dict(ROW,color="white")})
        before = self.store.read()
        old_id = self.store.batch_id
        result = split_sample(self.path,self.db,"s0",[1,4,7],old_id)
        updated = Store(self.path,self.db)
        self.assertNotEqual(updated.batch_id,old_id)
        self.assertEqual(updated.read(),before)
        self.assertEqual(len(updated.samples),12)
        self.assertEqual(updated.videos[sample["video_id"]]["samples"],3)
        self.assertEqual(updated.videos[sample["video_id"]]["motos"],3)
        for part,number in zip(result["parts"],[1,4,7]):
            child = updated.samples[part["sample_id"]]
            self.assertEqual(child["frame_id"],number)
            self.assertEqual(child["track_frames"],{str(number):child["bbox"]})
            self.assertEqual(child["views"],[dict(frame_id=number,bbox=child["bbox"])])
        second = updated.samples[result["parts"][1]["sample_id"]]
        self.assertEqual(second["timestamp"],.1)
        self.assertEqual(second["initial"]["color"],"unknown")
        self.assertEqual(updated.initial(second)["status"],"pending")
        self.assertEqual(Store(Path(result["backup"]),Path(result["backup"])/"labels.sqlite").read(),before)
        with self.assertRaises(ValueError):
            split_sample(self.path,self.db,"s0",[1,4,7])

    def test_split_rejects_invalid_views_without_changing_batch(self):
        original = (self.path/"batch.json").read_bytes()
        with self.assertRaises(ValueError):
            split_sample(self.path,self.db,"s0",[1,1])
        self.assertEqual((self.path/"batch.json").read_bytes(),original)

    def test_clear_review_without_box_preserves_draft_and_csv(self):
        path = "/api/save/s0?who=A"
        row = dict(ROW,status="review",bbox=None)
        self.assertEqual(self.client.post(path,json=row).status_code,200)
        row["status"] = "pending"
        self.assertEqual(self.client.post(path,json=row).status_code,200)
        saved = self.client.get("/api/sample/s0?who=A").json()["values"]
        self.assertEqual(saved["status"],"pending")
        self.assertEqual(saved["color"],"red")
        self.assertIsNone(saved["bbox"])
        state = self.client.get("/api/state?who=A").json()
        video = state["videos"][0]
        self.assertEqual(video["A_review"],0)
        self.assertEqual(video["A_pending"],1)
        self.assertEqual(video["A_done"],0)
        self.assertFalse(state["ready"])
        data = self.client.get("/api/csv?who=A").content
        second = Store(self.path,self.path/"second.sqlite")
        self.assertEqual(second.import_csv("A",data),1)
        self.assertEqual(second.read()["A"]["s0"],saved)
        self.assertEqual(second.import_csv("A",data),1)
        self.assertEqual(self.client.post(path,json=dict(row,status="done")).status_code,400)

    def test_clear_review_with_box_or_missing_type(self):
        for vehicle_type,box,status in [("car",ROW["bbox"],"done"),("",ROW["bbox"],"pending")]:
            with self.subTest(vehicle_type=vehicle_type):
                row = dict(ROW,status="review",vehicle_type=vehicle_type, bbox=box)
                path = "/api/save/s0?who=A"
                self.assertEqual(self.client.post(path,json=row).status_code,200)
                self.assertEqual(self.client.post(path,json=dict(row,status=status)).status_code,200)
                saved = self.client.get("/api/sample/s0?who=A").json()["values"]
                self.assertEqual(saved["status"],status)
                self.assertEqual(saved["bbox"],box)
                self.assertEqual(saved["color"],"red")

    def test_other_people_api_csv_and_type_changes(self):
        row = dict(ROW,vehicle_type="motorcycle",riders="6")
        for number in range(1,7):
            suffix = "" if number == 1 else f"_{number}"
            row["shirt_color"+suffix] = "red"
            row["helmet_color"+suffix] = "no_helmet"
        path = "/api/save/s0?who=A"
        self.assertEqual(self.client.post(path,json=row).status_code,200)
        row["vehicle_type"] = "other"
        self.assertEqual(self.client.post(path,json=row).status_code,200)
        saved = self.client.get("/api/sample/s0?who=A").json()["values"]
        self.assertEqual(saved["riders"],"6")
        for key in row:
            self.assertEqual(saved[key],row[key])
        data = self.client.get("/api/csv?who=A").content
        second = Store(self.path,self.path/"second.sqlite")
        self.assertEqual(second.import_csv("A",data),1)
        self.assertEqual(second.read()["A"]["s0"],saved)
        self.assertEqual(self.client.post(path,json=dict(saved,riders="1")).status_code,200)
        reduced = self.client.get("/api/sample/s0?who=A").json()["values"]
        self.assertEqual(reduced["helmet_color"],"no_helmet")
        for number in range(2,7):
            self.assertEqual(reduced[f"shirt_color_{number}"],"")
            self.assertEqual(reduced[f"helmet_color_{number}"],"")
        self.assertEqual(self.client.post(path,json=dict(saved,vehicle_type="car")).status_code,200)
        cleared = self.client.get("/api/sample/s0?who=A").json()["values"]
        for key in ("riders",*[k for k in saved if k.startswith(("shirt_color","helmet_color"))]):
            self.assertEqual(cleared[key],"")

    def test_other_people_comparison_and_final_export(self):
        row = dict(ROW,vehicle_type="other",riders="2",shirt_color="red",
                   helmet_color="no_helmet",shirt_color_2="blue",helmet_color_2="white")
        self.store.save("A",{sid:row for sid in self.store.samples})
        b = {sid:row for sid in self.store.samples}
        b["s0"] = dict(row,shirt_color_2="green")
        self.store.save("B",b)
        item = self.client.get("/api/compare").json()["items"][0]
        self.assertEqual(item["diff"],["shirt_color_2"])
        self.assertEqual(item["a"]["riders"],"2")
        response = self.client.post("/api/save/s0?who=final",json=dict(row,reason="Áo người 2 màu xanh"))
        self.assertEqual(response.status_code,200)
        data = self.store.exports()["final_annotations.csv"]
        final = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(len(final),len(self.store.samples))
        self.assertEqual(final[0]["vehicle_type"],"other")
        self.assertEqual(final[0]["riders"],"2")
        self.assertEqual(final[0]["shirt_color_2"],"blue")
        self.assertEqual(final[0]["helmet_color_2"],"white")

    def test_two_people_on_bicycle_and_legacy_csv(self):
        row = dict(ROW,vehicle_type="bicycle",riders="2",shirt_color="red",
                   helmet_color="no_helmet",shirt_color_2="blue",helmet_color_2="white")
        self.store.save("A",{"s0":row})
        saved = Store(self.path,self.db).read()["A"]["s0"]
        self.assertEqual(saved["helmet_color"],"no_helmet")
        self.assertEqual(saved["shirt_color_2"],"blue")
        self.assertEqual(saved["helmet_color_2"],"white")
        data = self.store.personal("A",self.store.read())
        second = Store(self.path,self.path/"second.sqlite")
        second.import_csv("A",data)
        self.assertEqual(second.read()["A"]["s0"],saved)
        self.store.save("A",{"s0":dict(saved,riders="1")})
        cleared = self.store.read()["A"]["s0"]
        self.assertEqual(cleared["shirt_color_2"],"")
        self.assertEqual(cleared["helmet_color"],"no_helmet")
        legacy_rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        for item in legacy_rows:
            for key in list(item):
                if key not in LEGACY_COLUMNS:
                    del item[key]
        third = Store(self.path,self.path/"third.sqlite")
        third.import_csv("A",encode_csv(LEGACY_COLUMNS,legacy_rows))
        self.assertEqual(third.read()["A"]["s0"]["shirt_color"],"red")
        self.assertEqual(third.read()["A"]["s0"]["shirt_color_2"],"")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        fixture(self.path)
        self.db = self.path/"test.sqlite"
        self.store = Store(self.path, self.db)
        self.client = TestClient(create_app(self.path,self.db))
        self.client.headers["X-Batch"] = self.store.batch_id
        self.addCleanup(self.client.close)

    def test_prefilled_resume_and_isolation(self):
        c = self.client
        path = "/api/sample/s0?who="
        seed = c.get(path+"A").json()["values"]
        self.assertEqual(seed["color"],"blue")
        self.assertEqual(seed["status"],"pending")
        self.assertEqual(c.post("/api/save/s0?who=A",json=ROW).status_code,200)
        self.assertEqual(c.get(path+"B").json()["values"],seed)
        self.assertEqual(c.get(path+"A").json()["values"]["color"],"red")
        self.assertEqual(Store(self.path,self.db).read()["A"]["s0"]["color"],"red")
        self.assertEqual(c.get("/api/compare").status_code,400)
        self.assertEqual(c.get("/api/export").status_code,400)
        self.assertEqual(c.post("/api/add?video=MVI_20011&number=3",json=ROW).status_code,400)

    def test_full_prefill_csv_preserves_progress(self):
        self.store.save("A",{"s0": ROW})
        data = self.client.get("/api/csv?who=A").content
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(len(rows),10)
        self.assertEqual(rows[0]["color"],"red")
        self.assertEqual(rows[1]["color"],"blue")
        second = Store(self.path, self.path/"second.sqlite")
        self.assertEqual(second.import_csv("A",data),1)
        self.assertEqual(second.read(),self.store.read())

    def test_cross_machine_merge_and_final(self):
        second = Store(self.path, self.path/"second.sqlite")
        self.store.save("A",{sid:ROW for sid in self.store.samples})
        b = dict.fromkeys(self.store.samples,ROW)
        b["s2"] = dict(ROW,color="white")
        second.save("B",b)
        data = second.personal("B",second.read())
        with self.assertRaises(ValueError):
            self.store.import_csv("B",data.replace(b"assisted", b"independent"))
        with self.assertRaises(ValueError):
            self.store.import_csv("A",data)
        self.assertEqual(self.store.import_csv("B",data),10)
        before = self.store.report()
        self.assertEqual(next(m for m in before if m["attribute"]=="color")["agreement_pct"],90.)
        self.assertEqual(self.store.comparisons(self.store.read())[2]["diff"],["color"])
        with self.assertRaises(ValueError):
            self.store.save("final",{"s2":ROW})
        self.store.save("final",{"s2":dict(ROW,reason="Ảnh rõ",color="silver")})
        self.assertEqual(before,self.store.report())
        with self.assertRaises(ValueError):
            self.store.save("A",{"s2":dict(ROW,color="gray")})
        response = self.client.get("/api/export")
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(len(archive.namelist()),8)
            final = list(csv.DictReader(io.StringIO(archive.read("final_annotations.csv").decode("utf-8-sig"))))
            self.assertEqual(len(final),10)
            self.assertEqual(final[2]["color"],"silver")

    def test_saved_adjudication_can_be_reopened_updated_and_exported(self):
        self.store.save("A",{sid:ROW for sid in self.store.samples})
        b = dict.fromkeys(self.store.samples,ROW)
        b["s0"] = dict(ROW,color="white")
        self.store.save("B",b)
        path = "/api/save/s0?who=final"
        self.assertEqual(self.client.post(path,json=dict(ROW,reason="Lần duyệt đầu")).status_code,200)
        originals = self.store.read()
        corrected = dict(ROW,color="silver",direction="stopped",reason="Xem nhiều khung: xe đứng yên")
        self.assertEqual(self.client.post(path,json=corrected).status_code,200)
        item = self.client.get("/api/compare").json()["items"][0]
        self.assertEqual(item["final"]["color"],"silver")
        self.assertEqual(item["final"]["direction"],"stopped")
        self.assertEqual(item["final"]["reason"],corrected["reason"])
        self.assertEqual(self.store.read()["A"],originals["A"])
        self.assertEqual(self.store.read()["B"],originals["B"])
        final = list(csv.DictReader(io.StringIO(self.store.exports()["final_annotations.csv"].decode("utf-8-sig"))))
        self.assertEqual(final[0]["color"],"silver")
        self.assertEqual(final[0]["direction"],"stopped")

    def test_input_validation_and_rollback(self):
        for bad in [dict(ROW,bbox=[0,0,961,20]),dict(ROW,color="pink"),dict(ROW,bbox=None)]:
            with self.assertRaises(ValueError):
                self.store.save("A",{"s0":ROW,"s1":bad})
            self.assertFalse(self.store.read()["A"])
        cleaned = validate(dict(ROW,helmet_color="red"),self.store.videos["MVI_20011"])
        self.assertEqual(cleaned["helmet_color"],"")
        self.store.save("B",{"s1":ROW})
        data = self.store.personal("B",self.store.read())
        with self.assertRaises(ValueError):
            self.store.import_csv("B",data.replace(b"red,",b"blue,"))
        self.assertEqual(self.store.read()["B"]["s1"]["color"],"red")

    def test_manual_sample_and_batch_change(self):
        path = "/api/add?video=MVI_20011&number=4"
        self.assertEqual(self.client.post(path,json=ROW).status_code,400)
        res = self.client.post(path,json=dict(bbox=[120,120,180,200]))
        self.assertEqual(res.status_code,200)
        self.assertEqual(self.client.post(path,json=ROW).status_code,409)
        self.assertEqual(len(Store(self.path,self.db).samples),11)

    def test_math(self):
        self.assertAlmostEqual(kappa([("a","a"),("b","b"),("a","b")]),.4)
        self.assertIsNone(kappa([("a","a")]))
        self.assertEqual(kappa([("1","1"),("2","3"),("3","3")],True),.666667)
        self.assertEqual(iou([0,0,2,2],[0,0,1,2]),.5)
        a = dict(ROW,bbox=[0,0,2,2],color="unknown",riders="",shirt_color="",helmet_color="")
        b = dict(a,bbox=[0,0,1,2],color="blue")
        out = {m["attribute"]:m for m in metrics([(ROW,a,b),(ROW,a,dict(b,status="review"))])}
        self.assertEqual(out["bbox"]["mean_iou"],.5)
        self.assertEqual(out["color"]["valid"],0)
        self.assertEqual(out["status"]["valid"],1)

    def test_dedup_and_sampling(self):
        from random import Random
        track = [[i,[10,10,30,30],.6] for i in (1,4,7)]
        self.assertEqual(len(unique_motos({},{"1":track,"2":track})),1)
        self.assertEqual(len(unique_motos({"1":{n:(b,p) for n,b,p in track}},{"2":track})),0)
        self.assertEqual(len(unique_motos({},{"1":track[:1]})),0)
        labels = dict.fromkeys(range(50),"car")
        labels[50] = "motorcycle"
        sample = choose(labels,30,Random(42))
        self.assertIn(50,sample)
        self.assertEqual(len(set(sample)),30)
        self.assertEqual(sample,choose(labels,30,Random(42)))
        self.assertEqual(len(choose(labels,100,Random(42))),51)

    def test_region_review_and_config(self):
        video = "MVI_20011"
        region = self.path / (video+".roi.json")
        write_json(region, {"right":[[4,[20,30,40,50],.5],[6,[20,30,40,50],.6]]})
        raw = {"left":[[2,[10,20,30,40],.7],[4,[10,20,30,40],.4]],
               "bike":[[i,[40,30,90,60],.9] for i in range(10)]}
        corrections = {video: {"exclude":["bike"], "merge":[["left","right"]]}}
        tracks = reviewed_tracks(self.path, video, {}, raw, corrections)
        self.assertEqual(list(tracks),["mleft"])
        self.assertEqual(tracks["mleft"][4],([20,30,40,50],.5))
        self.assertEqual(len(raw),2)
        config = self.path / "config.json"
        for invalid in [[video]*10, videos(ROOT/"videos.json")[:-1], ["../invalid"]]:
            write_json(config, invalid)
            with self.assertRaises(ValueError):
                videos(config)

    def test_append_offline_preserves_saved_labels(self):
        extra = self.path/"extra"
        extra.mkdir()
        vid = dict(video_id="camera1_offline_1", frames=1, fps=30, width=960, height=540,
                   samples=1, xml_tracks=0, detected_motos=1, weather="cloudy", cars=0, motos=1)
        sample = dict(sample_id="offline-test", video_id=vid["video_id"], track_id="m1",
                      frame_id=1, timestamp=0., bbox=ROW["bbox"],
                      views=[dict(frame_id=1,bbox=ROW["bbox"])],
                      initial=dict(vehicle_type="motorcycle",color="black",direction="ltr",
                                   shirt_color="unknown",helmet_color="unknown",riders="1"))
        images = extra/"images"/vid["video_id"]
        images.mkdir(parents=True)
        (images/"img00001.jpg").write_bytes(b"test-frame")
        write_json(extra/"additions.json",dict(videos=[vid],samples=[sample]))
        self.store.save("A",{"s0":ROW})
        before = self.store.read()
        old_id = self.store.batch_id
        append(self.path,self.db,extra)
        updated = Store(self.path,self.db)
        self.assertNotEqual(old_id,updated.batch_id)
        self.assertEqual(updated.read(),before)
        self.assertEqual(len(updated.videos),11)
        self.assertEqual(len(updated.samples),11)
        statistics = list(csv.DictReader(io.StringIO(updated.exports()["dataset_statistics.csv"].decode("utf-8-sig"))))
        self.assertEqual(len(statistics),11)
        self.assertEqual(statistics[-1]["fps"],"30")
        with self.assertRaises(ValueError):
            append(self.path,self.db,extra)


if __name__ == "__main__":
    unittest.main()
