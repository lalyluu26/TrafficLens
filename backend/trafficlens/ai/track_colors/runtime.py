"""Frame observations for the colour classifiers. Called under the engine lock."""
from __future__ import annotations

import logging
import math
import base64

import cv2
import numpy as np

from . import checked_file, classifiers, features as f, pack, paint
from ..paint_mask import hanging_items

logger = logging.getLogger(__name__)


def _match(box, candidates, key):
    ranked = sorted(((f.overlap(box, obj[key]), i) for i,obj in enumerate(candidates)), reverse=True)
    if not ranked or ranked[0][0]<.4 or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<.1):
        return None
    return candidates.pop(ranked[0][1])


def _segment(model, crops, device):
    results = model.predict(crops, imgsz=288, device=device, conf=.13, iou=.48,
                            classes=[0,1,2,3,5,7,24,26,28], max_det=12, rect=False, verbose=False)
    for res in results:
        objects = []
        if res.masks is not None:
            for box,poly in zip(res.boxes.data.tolist(),res.masks.xy,strict=True):
                if len(poly)>=3:
                    objects.append(dict(cls=int(box[5]), confidence=float(box[4]),
                        box=np.rint(box[:4]).astype(int).tolist(),polygon=np.rint(poly).astype(int).tolist()))
        yield objects


def _pose(model, image, boxes, device):
    patches, origins = [], []
    for x,y,r,b in boxes:
        h = b-y
        pad = round(max(h*.35,(r-x)*.25))
        l,t = max(0,x-pad),max(0,y-round(h*1.55))
        patches.append(image[t:b+round(.18*h),l:r+pad])
        origins.append((l,t))
    if not patches:
        return
    results = model.predict(patches,imgsz=384,device=device,conf=.18,iou=.45,rect=False,
                            verbose=False,max_det=6)
    for res,(l,t) in zip(results,origins,strict=True):
        people = []
        for box,points in zip(res.boxes.data.tolist(),res.keypoints.data.tolist(),strict=True):
            x,y,r,b,confidence,_ = box
            people.append(dict(box=[x+l,y+t,r+l,b+t],confidence=confidence,
                               points=[[a+l,c+t,v] for a,c,v in points]))
        yield people


def _person(im, row, obj, others, confidence, person, pose, lut, scene, size):
    offset = row["offset"]
    rect = [v+offset[i%2] for i,v in enumerate(obj["box"])]
    x,y,r,b = person["sourceBox"]
    w,h = r-x,b-y
    if min(w,h)<12 or person["association"]<.36:
        return
    result = {}
    for key,mode in (("shirtColor","shirt"), ("helmetColor","helmet")):
        region = f.roi(im,row,obj["box"],obj,others,lut,scene,mode)
        if region is None:
            continue
        features,sharp = region
        view = dict(segment=pack(features),quality=float((.22+confidence)*sharp*size))
        if mode=="shirt":
            crop = f.clip(im,[x+.15*w,y+.21*h,r-.15*w,y+.51*h])
            if not crop.size:
                continue
            view.update(base=pack(f.appearance(crop)),baseQuality=w*h)
            pair = f.patch(im,lut,rect,offset,obj,others)
            torso = f.shirt(*pair,rect,pose,scene) if pair else None
            if torso is not None:
                desc,source,area = torso
                view.update(torso=pack(desc),torsoQuality=float(confidence*size*math.sqrt(area)*
                            (.6 if source=="mask" else 1.)))
        elif pose:
            head = f.head(pose)
            masks = [[z+offset[i%2] for i,z in enumerate(p["box"])] for p in others]
            desc = f.descriptor(im,head,masks)
            if desc is None:
                continue
            view.update(base=pack(desc),baseQuality=float(pose["confidence"]*math.sqrt(f.area(head))))
        else:
            continue
        result[key] = view
    if result:
        person["trainedColors"] = result


def observe(im,det,row,poses,lut,scene,minimum):
    (confidence,body),riders = f.associate(row,0)
    x,y,r,b = row["box"]
    l,t = row["offset"]
    size = math.sqrt((r-x)*(b-y))
    if min(x,y,im.shape[1]-r,im.shape[0]-b)<3:
        size *= math.sqrt(.22)
    if body is not None:
        mode = "car" if row["kind"]=="car" else "bike"
        preview = {}
        crop = cv2.resize(cv2.LUT(im[y:b,x:r],lut),(48,48),interpolation=cv2.INTER_AREA)
        omit = np.zeros((48,48),np.uint8)
        if mode == "bike":
            # Exclude overlapping people even when rider association is ambiguous.
            for obj in row["objects"]:
                if obj["cls"] in (0,24,26,28):
                    points = (np.asarray(obj["polygon"])-[x-l,y-t])*[48/(r-x),48/(b-y)]
                    cv2.fillPoly(omit,[np.rint(points).astype(np.int32)],1)
            omit |= hanging_items(crop).astype(np.uint8)
        valid = omit == 0
        checks = {}
        def capture(image, primary, core, geometric):
            # Show the exact 48x48 model input beside both masks, losslessly.
            if mode == "bike":
                h,s,v = cv2.split(cv2.cvtColor(image,cv2.COLOR_BGR2HSV))
                red = ((h<11)|(h>=167)) & (s>85) & (v>60)
                checks["redShare"] = float(red[primary].mean())
                checks["redOutside"] = int((red & ~primary).sum()) > int((red & primary).sum())
            strip = np.hstack([image, image, image])
            alpha = np.hstack([valid, primary, core]).astype(np.uint8)*255
            strip[alpha == 0] = 0
            ok, buf = cv2.imencode(".png", np.dstack([strip, alpha]))
            if ok:
                preview.update(png=base64.b64encode(buf).decode(), geometric=geometric,
                               box=[x,y,r,b], excluded=round(float(omit.mean()),3))
        region = f.roi(im,row,[x-l,y-t,r-l,b-t],body,[p for _,p in riders],lut,scene,mode,capture,
                       valid if mode=="bike" else None)
        if region is not None:
            features,sharp = region
            parts = [f.appearance(crop[rect],valid[rect] if omit.any() else None)
                     for rect in (np.s_[:,:],np.s_[2:30,4:44],np.s_[19:42,5:43])]
            if parts[0] is not None:
                base = np.hstack([part if part is not None else parts[0] for part in parts])
                det["paintView"] = dict(base=pack(base),segment=pack(features),minimum=minimum,
                                        baseQuality=size,quality=float((.22+confidence)*sharp*size),
                                        preview=preview, **checks)
    # Match against the same people used for count and role assignment. Never bind by list order.
    view = det.get("riderView")
    if not view or view["ambiguous"] or row["kind"]!="motorcycle":
        return
    people = list(view["people"])
    for score,obj in riders:
        rect = [v+row["offset"][i%2] for i,v in enumerate(obj["box"])]
        person = _match(rect,people,"sourceBox")
        if person is not None:
            pose = _match(rect,poses,"box")
            _person(im,row,obj,[p for _,p in riders if p is not obj],score,person,pose,lut,scene,size)


class TrackColors:
    def __init__(self,device,riders):
        from ultralytics import YOLO
        manifest,_ = classifiers()
        self.version = manifest["version"]
        self.device = device
        self.error = None
        self.seg = YOLO(str(checked_file("seg.pt",manifest["weights"]["seg"])),task="segment")
        self.pose = YOLO(str(checked_file("pose.pt",manifest["weights"]["pose"])),task="pose") if riders else None

    def collect(self,image,detections,counters,minimum,source=None):
        if self.error:
            return
        try:
            self._collect(image,detections,counters,minimum,source)
        except Exception as exc:
            # Retain the existing CLIP/HSV path if this optional component fails.
            self.error = type(exc).__name__
            logger.exception("Stopping learned colour extraction for this worker")

    def _collect(self,image,detections,counters,minimum,source):
        im = source if source is not None else image
        h,w = im.shape[:2]
        scale = [w/image.shape[1],h/image.shape[0]]*2
        crops, jobs, pose_boxes = [], [], {}
        for det in detections:
            kind = det["cls"]
            if kind not in ("car","motorcycle") or det.get("_noBody"):
                continue
            box = [max(0,min(limit,round(z*s))) for z,s,limit in zip(det["bbox"],scale,[w,h,w,h])]
            x,y,r,b = box
            if min(r-x,b-y)<16:
                continue
            if counters is not None:
                key = (det["trackNo"],kind)
                n = counters.get(key,0)+1
                counters[key] = n
                # Bound CPU work even for parked vehicles. No future frames are assumed.
                if n not in (1,2,3,4,6,9,14,22,36,60):
                    continue
            l,t,a,z = f.window(box,kind=="motorcycle",im.shape)
            view = det.get("riderView")
            if self.pose is not None and view and view["people"] and not view["ambiguous"]:
                pose_boxes[len(jobs)] = box
            jobs.append((det,dict(box=box,kind=kind,offset=[l,t])))
            crops.append(im[t:z,l:a])
        if not jobs:
            return
        lut = f.correction(im).reshape(256,1,3)
        scene = np.percentile(cv2.LUT(im[::12,::12],lut).mean(axis=2),[10,50,90])
        poses = dict(zip(pose_boxes,_pose(self.pose,im,pose_boxes.values(),self.device),strict=True))
        for i,((det,row),objects) in enumerate(zip(jobs,_segment(self.seg,crops,self.device),strict=True)):
            row["objects"] = objects
            observe(im,det,row,poses.get(i,[]),lut,scene,minimum)

    def query(self,image,kind,box,info,minimum):
        if (info.get("colorEvidence") or {}).get("reason") in ("too_small","occluded"):
            return
        det = dict(cls=kind,bbox=box)
        self.collect(image,[det],None,minimum)
        if "paintView" in det:
            result = paint(kind,[det["paintView"]],info.get("color"))
            if result:
                info["color"],info["colorConf"],info["colorEvidence"] = result
