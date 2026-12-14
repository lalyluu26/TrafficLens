"""One invocation consumes a real run. Use the dedicated Windows test project only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import httpx
import psycopg
from websockets.sync.client import connect


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "backend/data/retrieval"
DATA = ROOT / "evaluation"
LEDGER = ROOT / "trials"
PYTHON = ROOT / "runtime/Scripts/python.exe"
API = "http://127.0.0.1:8000/api"
WEIGHT = "c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033"
BROWSER = Path(os.environ["LOCALAPPDATA"]) / "ms-playwright"
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml", "-f", "docker-compose.override.yml",
           "-f", "docker-compose.retrieval-cached.yml"]
CONNECT = "host=127.0.0.1 port=15432 dbname=trafficlens user=trafficlens password=trafficlens"
client = httpx.Client(timeout=490, trust_env=False)
result = {"cases": {}, "metrics": {}, "errors": []}
queries = []


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf8")


def report(case, ok, **detail):
    result["cases"][case] = {"ok": bool(ok), **detail}
    print(case, bool(ok), flush=True)
    save("result.json", result)


def wait_for(probe, seconds, name):
    end = min(deadline, time.time()+seconds)
    last = ""
    while time.time() < end:
        try:
            value = probe()
            if value:
                return value
        except (httpx.HTTPError, ConnectionError) as exc:
            last = str(exc)
        time.sleep(2)
    raise TimeoutError(f"{name}: {last}")


def state():
    return client.get(API+"/state").raise_for_status().json()


def command(kind, **data):
    client.post(API+"/commands", json={"type":kind, **data}).raise_for_status()


def runs(data):
    return [run for c in data["cameras"] for run in c["playlist"]]


def query(case, path="/search", **kwargs):
    if time.time() >= deadline:
        raise TimeoutError(case)
    before = time.perf_counter()
    response = client.post(API+path, **kwargs)
    elapsed = round((time.perf_counter()-before)*1000, 2)
    queries.append({"case":case, "ms":elapsed, "status":response.status_code})
    save("queries.json", queries)
    save(case+".json", response.json())
    return response.raise_for_status().json()


def guarded(case, fn):
    try:
        fn()
    except Exception as exc:
        report(case, False, error=str(exc)[:450])
        result["errors"].append(traceback.format_exc())
        save("result.json", result)


def measure_storage():
    with psycopg.connect(CONNECT) as db:
        receipt = db.execute("""SELECT run_id, partition, min("offset"), max("offset"),
                              count(distinct frame_no) filter(where final=0),sum(final)
                              FROM spark_receipts GROUP BY run_id,partition""").fetchall()
        commits = db.execute("SELECT batch_id,run_id,delivered FROM spark_commits ORDER BY 1").fetchall()
        rows = db.execute("""SELECT id, run_id, frame_no, offset_ms, extract(epoch from created_at)::float8
                             FROM retrieval_frames ORDER BY created_at""").fetchall()
        save("postgres.json", {"receipts":receipt, "commits":commits, "frames":rows})
    db_url = "http://127.0.0.1:6333/collections/tl_dfn5b_378_webp_v1"
    info = client.get(db_url).raise_for_status().json()["result"]
    params = info["config"]["params"]["vectors"]
    points = client.post(db_url+"/points/scroll", json={"limit":100, "with_payload":True,
                                                          "with_vector":True}).raise_for_status().json()["result"]["points"]
    by_id = {point["payload"]["track_id"]:point["payload"] for point in points}
    save("qdrant.json", {"info":info, "points":by_id})
    norms = [sum(x*x for x in p["vector"])**0.5 for p in points]
    report("storage", len(rows)==len(points)==24 and params["distance"]=="Cosine" and params["size"]==1024
           and all(abs(x-1)<0.001 for x in norms) and all(by_id[row[0]]["checkpoint_sha256"]==WEIGHT and
           by_id[row[0]]["frame_id"]==row[2]==row[3]//100 for row in rows), count=len(rows), norms=norms)
    report("spark_offsets", len(receipt)==2 and all(r[4:]==(12,1) for r in receipt)
           and len(commits)>=2 and all(r[2] for r in commits), batches=len(set(r[0] for r in commits)))
    latency = [(row[4]-by_id[row[0]]["produced_at"])*1000 for row in rows]
    wall = rows[-1][4] - min(point["produced_at"] for point in by_id.values())
    result["metrics"].update(index_ms=summary(latency), indexed_per_second=len(rows)/wall,
                             first_publish_to_last_row_seconds=wall)
    report("timing", min(latency)>=0 and wall>0)


def summary(values):
    return {"n":len(values), "mean":round(statistics.mean(values),2), "median":round(statistics.median(values),2),
            "p95_nearest_rank":round(sorted(values)[int((len(values)*95+99)//100)-1],2), "max":round(max(values),2)}


def evaluate():
    labels = plan["labels"]
    ranks = {}
    for video, scenes in labels.items():
        for i, text in enumerate(scenes):
            case = video+str(i)
            def semantic():
                hits = query(case, json={"query":text, "top_k":24})["results"]
                positions = [j for j,h in enumerate(hits,1) if h["filename"] == video+".mp4" and h["time"]%18==i*6]
                ranks[case] = min(positions,default=None)
                report(case, len(hits)==24 and all(hits[j]["score"]>=hits[j+1]["score"] for j in range(len(hits)-1)),
                       rank=ranks[case], relevant_top_5=sum(k<=5 for k in positions))
            guarded(case, semantic)
    values = [r for r in ranks.values() if r]
    hit5 = sum(r<=5 for r in values)/6
    result["metrics"].update(text_ranks=ranks, hit_at_1=values.count(1)/6, hit_at_5=hit5,
                             recall_at_5=sum(result["cases"].get(k,{}).get("relevant_top_5",0)
                                             for k in ranks)/24, mrr=sum(1/r for r in values)/6)
    report("quality", hit5>=plan["criteria"]["hit_at_5"])
    pair = {"mode":"temporal","First_query":labels["festival"][0],"Next_query":labels["festival"][1],
            "top_k":24, "temporal":{"min_gap_seconds":1,"max_gap_seconds":7,
                                    "neighborhood_seconds":2,"neighborhood_weight":0.3}}
    def temporal():
        hits=query("two_scenes", "/TextQuery", json=pair)["results"]
        report("temporal", any(h["filename"]=="festival.mp4" and h["time"]%18==0 and
               h["temporal"]["gap_seconds"]==6 for h in hits[:5]) and
               all(h["run_id"]==h["temporal"]["next"]["entity"]["run_id"] for h in hits))
    guarded("temporal", temporal)

    def ws_test():
        with connect("ws://127.0.0.1:8000/api/ws",open_timeout=15, proxy=None) as ws:
            ws.send(json.dumps({"type":"temporal_query","firstQuery":pair["First_query"],
                                "secondQuery":pair["Next_query"],"request_id":"edge",
                                "temporal":{"max_gap_seconds":1}}))
            answer = json.loads(ws.recv(timeout=480))
            report("ws_empty_window",answer.get("request_id")=="edge" and answer.get("count")==0, response=answer)
    guarded("ws_empty_window", ws_test)

    def routed():
        response = query("routed",json={"query":labels["news"][0], "collections":["baseline"], "expand":True,
                                         "filters":{"cameras":["CAM-02"]}, "weights":{"clip":1}})
        hits = response["results"]
        report("routed", hits and all(h["camera_id"]=="CAM-02" and h["collection_source"]=="baseline" for h in hits)
               and response["metadata"]["scenes"][0]["fallback"])
    guarded("routed", routed)

    for case,filters,text,file in [("catalog_ocr_objects", {"ocr":"the thao", "objects":{"lion costume":1}},
                                    labels["festival"][1], "festival.mp4"),
                                  ("catalog_asr", {"asr":"xuc"},labels["news"][1],"news.mp4")]:
        def catalog():
            hits=query(case, json={"query":text,"filters":filters})["results"]
            report(case,len(hits)==4 and all(h["filename"]==file and h["time"]%18==6 for h in hits))
        guarded(case,catalog)

    def missing():
        r = client.post(API+"/search", json={"query":"a person","models":["unconfigured"]})
        report("secondary_unavailable",r.status_code==503,status=r.status_code)
    guarded("secondary_unavailable",missing)

    def translation():
        res = query("translation",json={"query":"đầu bếp đang nấu ăn", "translate_vi":True})
        report("translation",res["metadata"]["scenes"][0]["encoded_text"]!="đầu bếp đang nấu ăn" and
               any(h["filename"]=="news.mp4" and h["time"]%18==0 for h in res["results"][:5]))
    guarded("translation",translation)
    for case,params in [("image","kind=image"),("clip","kind=video"),("pixel","kind=video&pixel=true&verify=true")]:
        def media():
            data=(DATA/("kitchen.png" if case=="image" else "clip.mp4")).read_bytes()
            response=query(case,"/search/media?"+params,content=data)
            hit=response["results"][0]
            ok = hit["filename"]==("news.mp4" if case=="image" else "festival.mp4")
            ok &= response["query"]["frames"]==(1 if case=="image" else 6)
            if case=="pixel":
                offset = hit["alignment"]["start_seconds"]
                ok &= min(abs(offset-18*i) for i in range(4)) <= plan["criteria"]["clip_start_tolerance_s"]
            report(case,ok,first=hit)
        guarded(case,media)

    def reference():
        data = json.loads((out/"image.json").read_text(encoding="utf8"))
        hit = data["results"][0]
        r=client.get(hit["image_url"]).raise_for_status()
        movie=client.get(hit["video_url"],headers={"Range":"bytes=0-79"})
        report("evidence",r.content[8:12]==b"WEBP" and movie.status_code==206 and len(movie.content)==80)
        command("saved.add",id=hit["id"])
        command("search.update",patch={"mode":"image","imageName":"kitchen","referenceId":hit["id"]})
        before=time.perf_counter()
        command("search.execute",history=True)
        current=state()
        ids=current["search"]["snapshotIds"]
        report("reference",ids and hit["id"] not in ids and current["history"] and current["saved"],
               query_ms=(time.perf_counter()-before)*1000, ids=ids)
        command("search.update",patch={"mode":"text","referenceId":None,"imageName":"","executed":False})
    guarded("reference",reference)

    def ui():
        check = subprocess.run([str(PYTHON),"backend/scripts/retrieval_browser.py",str(out),str(browser)],
                               timeout=550, capture_output=True, text=True,encoding="utf8")
        (out/"browser.log").write_text(check.stdout+check.stderr,encoding="utf8")
        report("react",check.returncode==0)
    guarded("react",ui)
    if queries:
        result["metrics"]["query_ms"]=summary([q["ms"] for q in queries if q["status"]==200])


def exercise():
    health=wait_for(lambda: (h if (h:=client.get(API+"/pipeline/health").raise_for_status().json())["ready"]
                             else None), 300, "pipeline health")
    save("health.json",health)
    initial = client.get(API+"/search/capabilities").raise_for_status().json()
    assert initial["frames"]==0 and initial["models"]["dfn5b"]["dimension"]==1024 and initial["catalog_configured"]
    sources = [("files",(n+".mp4",(DATA/(n+".mp4")).read_bytes(),"video/mp4")) for n in plan["labels"]]
    ids=client.post(API+"/videos",files=sources).raise_for_status().json()["ids"]
    camera_ids=["CAM-01","CAM-02"]
    for cid, sid in zip(camera_ids,ids):
        command("queue.add",cameraId=cid,sourceIds=[sid])
    start=time.time()
    for cid in camera_ids:
        command("camera.control",id=cid)

    def first_index():
        current=state()
        if any((run.get("database") or {}).get("saved") for run in runs(current)):
            return current
        return None

    first=wait_for(first_index,480,"first committed keyframe")
    result["metrics"]["first_visible_state_s"]=time.time()-start
    save("first.json",first)
    def live_search():
        answer=query("during_stream",json={"query":"people outdoors", "top_k":5})
        latest=state()
        save("during.json",latest)
        report("simultaneous", len(runs(first))==2 and len(runs(latest))==2 and answer["count"]>0 and
               all(r["status"]=="playing" and not r["progress"].get("camera",{}).get("finished")
                   and r["progress"]["kafka"]["frames"]>=1 for r in runs(latest)),
               after_seconds=time.time()-start)
    guarded("simultaneous", live_search)

    def drained():
        current=state()
        active=runs(current)
        lag=current["monitor"]["kafkaLag"]
        if len(active)==2 and all(r["status"]=="played" for r in active) and lag and not any(x["lag"] for x in lag):
            return current
        return None

    def wait_final():
        current=wait_for(drained,1350,"complete Spark commit and zero lag")
        save("drained.json",current)
        result["metrics"]["both_complete_s"]=time.time()-start
        report("complete",all(all(r["progress"][stage]["frames"]==12 and r["progress"][stage]["finished"]
                                    for stage in ["camera","kafka","spark","ai","indexed","committed"])
                              for r in runs(current)) and
               not any(x["dataLoss"] for x in current["monitor"]["kafkaLag"]))
    guarded("complete",wait_final)
    guarded("storage",measure_storage)
    evaluate()
    save("state.json",state())


def main(number):
    global out, deadline, plan, browser
    os.chdir(REPO)
    assert number in (1,2,3)
    LEDGER.mkdir(exist_ok=True)
    assert number==len(list(LEDGER.glob("run-*")))+1, "Wrong run number"
    if number>1:
        last=LEDGER/("run-"+str(number-1))/"result.json"
        if last.exists() and json.loads(last.read_text(encoding="utf8")).get("pass"):
            raise RuntimeError("Stop on success")
    browser = next(p for p in (Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                               Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
                               *BROWSER.glob("chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"))
                   if p.is_file())
    plan=json.loads((DATA/"plan.json").read_text(encoding="utf8"))
    for name, sha in plan["files"].items():
        assert digest(DATA/name)==sha, name
    assert digest(ROOT.parent/"catalog/evaluation-v1.sqlite")==plan["catalog"]
    assert digest(ROOT/"dfn5b.bin")==WEIGHT
    assert PYTHON.exists() and (REPO/"dist/index.html").is_file()
    env={**os.environ,"PYTHONUTF8":"1","PYTHONPATH":str(REPO/"backend"),"OMP_NUM_THREADS":"4",
         "ENCODER_CHECKPOINT_PATH":str(ROOT/"dfn5b.bin"),"TL_RETRIEVAL_DEVICE":"cpu",
         "TL_RETRIEVAL_INTERVAL_MS":str(plan["interval_ms"]), "TL_RETRIEVAL_TRANSLATION":"true",
         "TL_RETRIEVAL_CATALOG":"/catalog/evaluation-v1.sqlite","TL_RETRIEVAL_EXPAND":"false",
         "TL_PUBLIC_API_URL":"http://127.0.0.1:8000/api", "TL_RETRIEVAL_ENCODER_URL":"http://host.docker.internal:18080"}
    compose=COMPOSE+["-p","tl-dfn-eval-"+str(number)]
    subprocess.run(compose+["config","-q"],env=env,check=True)
    buildpaths=[p for folder in ("backend/trafficlens","backend/spark","dist","src") for p in Path(folder).rglob("*")
                if p.is_file() and "__pycache__" not in p.parts]
    buildpaths += [Path(x) for x in COMPOSE if x.endswith(".yml")]+list(Path("backend/scripts").glob("retrieval_*.py"))
    manifest={str(p):digest(p) for p in sorted(buildpaths)}
    started=time.time()
    deadline=started+plan["criteria"]["max_run_seconds"]
    out=LEDGER/f"run-{number}"
    out.mkdir()
    save("registered.json",{"run":number,"revision":subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip(),
          "files":manifest,"plan":plan,"start":started,"command":sys.argv, "compose":compose, "sha256":WEIGHT})
    print("REGISTERED",out,flush=True)
    processes=[]
    up=False
    try:
        with (out/"encoder.log").open("w", encoding="utf8") as log:
            encoder=subprocess.Popen([str(PYTHON),"-m","uvicorn","trafficlens.retrieval.encoder_service:app",
                                      "--host","127.0.0.1","--port","18080"],env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append(encoder)

        def ready():
            if encoder.poll() is not None:
                raise RuntimeError("Encoder stopped, see encoder.log")
            return client.get("http://127.0.0.1:18080/health",timeout=4).raise_for_status().json()
        status=wait_for(ready,450,"encoder startup")
        report("encoder",status.get("checkpoint_sha256")==WEIGHT and status["model_loaded"], detail=status)
        with (out/"frontend.log").open("w",encoding="utf8") as log:
            processes.append(subprocess.Popen(["node","node_modules/vite/bin/vite.js","preview","--host",
                                  "127.0.0.1","--port","5173","--strictPort"],env=env,stdout=log,stderr=subprocess.STDOUT))
        up=True
        with (out/"start.log").open("w",encoding="utf8") as log:
            subprocess.run(compose+["up","-d","--no-build"],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=400,check=True)
        exercise()
        result["pass"]=all(v["ok"] for v in result["cases"].values()) and not result["errors"]
    except Exception:
        result["errors"].append(traceback.format_exc())
        result["pass"]=False
    finally:
        result["elapsed_s"]=time.time()-started
        save("result.json",result)
        if up:
            for action in [["ps","-a"],["logs","--no-color"],["stop","-t","15"]]:
                with (out/(action[0]+".log")).open("w",encoding="utf8") as log:
                    try:
                        subprocess.run(compose+action,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=130)
                    except Exception:
                        traceback.print_exc(file=log)
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=30)
    print("PASS" if result["pass"] else "FAIL",str(out),flush=True)
    return 0 if result["pass"] else 1


if __name__=="__main__":
    raise SystemExit(main(int(sys.argv[1])))
