"use strict";
const $ = id => document.getElementById(id);
const main = $("main");
const names = {status:"Kết quả",vehicle_type:"Loại phương tiện",color:"Màu xe",direction:"Hướng đi",
  riders:"Số người",shirt_color:"Áo người 1 (lái xe)",helmet_color:"Mũ người 1 (lái xe)"};
for(let n=2;n<=6;n++){
  names["shirt_color_"+n]="Áo người "+n;
  names["helmet_color_"+n]="Mũ người "+n;
}
names.bbox="Khung xe";
const riderFields=()=>Object.keys(names).filter(k=>k==="riders"||k.includes("_color")&&k!=="color");
const riderTypes=["motorcycle","bicycle","other"];
function cleanRiders(row=values){
  if(!riderTypes.includes(row.vehicle_type))riderFields().forEach(k=>row[k]="");
  const count=Number(row.riders)||1;
  for(let n=count+1;n<=6;n++)row["shirt_color_"+n]=row["helmet_color_"+n]="";
}
function visibleFields(row){
  if(!riderTypes.includes(row.vehicle_type))return ["vehicle_type","color","direction"];
  const keys=["vehicle_type","color","direction","riders","shirt_color","helmet_color"];
  for(let n=2;n<=Math.min(6,Number(row.riders)||1);n++)keys.push("shirt_color_"+n,"helmet_color_"+n);
  return keys;
}
const states = {pending:"Chưa xử lý",review:"Cần xem lại",done:"Hoàn thành",rejected:"Đã loại"};
const weather = {sunny:"Nắng",rainy:"Mưa",cloudy:"Nhiều mây",night:"Đêm"};
const paint = {black:"#171a22",white:"white",gray:"#737b85",silver:"linear-gradient(130deg,#a8b3be,#edf1f6,#a5adb7)",
  red:"#db3847",blue:"#2568d7",green:"#209560",yellow:"#ffd243",brown:"#865335",orange:"#ff832c",
  other:"linear-gradient(125deg,#f29cd5,#9381ed,#56c6de)",unknown:"#edf1f8"};
let who = localStorage.tlWho || "A";
let state, screen, current, values, frame, drawing, filter="", statusFilter="", toastTimer, busy=false;
let comparisons, active, draft, compareFilter="open", fieldFilter="", generation=0;
const url = () => "?who="+who;
const src = (video,n) => "/frame/"+video+"/"+n;
const videoOf = s => state.videos.find(v=>v.video_id===s.video_id);
const videoTitle = v => String(v.displayName || v.video_id).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const option = (key,title,chosen) => `<option value="${key}" ${key===chosen?"selected":""}>${title}</option>`;
const options = (dict,chosen) => Object.entries(dict).map(([k,v])=>option(k,v,chosen)).join("");
const cursorKey = () => [state.batch,"assisted",who].join("-");
function toast(message){
  clearTimeout(toastTimer);
  $("toast").textContent=message; $("toast").hidden=false;
  toastTimer=setTimeout(()=> $("toast").hidden=true, 3500);
}
async function api(path,body){
  const res=await fetch("/api/"+path,body===undefined?{}:{
    method:"POST",keepalive:!(body instanceof File),headers:{"Content-Type":body instanceof File?"text/csv":"application/json","X-Batch":state.batch},
    body:body instanceof File?body:JSON.stringify(body)
  });
  const data=await res.json();
  if(!res.ok) throw Error(typeof data.detail==="string"?data.detail:"Không thể xử lý dữ liệu");
  return data;
}
window.addEventListener("unhandledrejection",event=>toast(event.reason.message));
function page(id){
  if(screen==="compare"&&id!=="compare"&&typeof stopReviewPlayback==="function")stopReviewPlayback();
  screen=id;
  for(const el of document.querySelectorAll("nav button")) el.classList.toggle("active",el.id===id);
}
async function refresh(){
  state=await api("state"+url());
  $("compare").disabled=!state.ready;
  $("compare").title=state.ready?"":"Cần hoàn tất cả A và B";
}
async function dashboard(){
  const token=++generation;
  await refresh();
  if(token!==generation)return;
  page("home");
  filter=statusFilter="";
  const sum=k=>state.videos.reduce((a,v)=>a+v[k],0);
  const bar=(v,p)=>`<div class="row"><div class="bar ${p.toLowerCase()}"><i style="width:${100*v[p+"_done"]/v.samples}%"></i></div>${v[p+"_done"]}/${v.samples}</div>`;
  const total=state.samples.length;
  const count=sum(who+"_done");
  main.innerHTML=`<div class="title"><div><div class="eyebrow">GÁN NHÃN · ${state.videos.length} VIDEO</div><h1>Tổng quan gán nhãn</h1>
    <p>Lô ${state.batch.slice(0,8)} · Người ${who}</p></div>
    <div class="row">${state.videos.some(v=>v.draftLabels)?`<a class="button" href="/api/csv${url()}&amp;reviewed=true">CSV đã duyệt ${who}</a>`:""}<a class="button" href="/api/csv${url()}">Xuất CSV ${who}</a>
    <button id="upload">Nhập CSV ${who}</button><input id="file" type="file" hidden accept=".csv">
    ${state.ready?`<a class="button" href="/api/export">Tải 8 CSV</a>`:""}
    <button class="primary" id="resume">${count?"Tiếp tục":"Bắt đầu"} →</button></div></div>
    <div class="kpis">
    <div class="card"><p>Tổng số mẫu</p><b>${total}</b><small>${sum("cars")} ô tô · ${sum("motos")} xe máy dự kiến</small></div>
    <div class="card"><p>Chưa xử lý</p><b>${sum(who+"_pending")}</b><small>Người ${who}</small></div>
    <div class="card"><p>Đã hoàn thành</p><b class="accent">${count} <small>/ ${total}</small></b><small>${Math.round(count*100/total)}% · gồm cả mẫu đã loại</small></div>
    <div class="card"><p>Cần xem lại</p><b class="warn">${sum(who+"_review")}</b><div><button class="clear" id="reviews">Mở danh sách →</button></div></div></div>
    <div class="tablebox"><div class="section between"><h2>Tiến độ theo video</h2><small>${sum("xml_tracks")} track XML · ${sum("detected_motos")} track xe máy bổ sung trước kiểm duyệt</small></div>
    <table class="list"><thead><tr><th>Video</th><th>Điều kiện</th><th>Mẫu</th><th>Ô tô</th><th>Xe máy</th><th>Người A</th><th>Người B</th><th>Chờ · ${who}</th><th>Xem lại · ${who}</th><th></th></tr></thead>
    <tbody>${state.videos.map(v=>`<tr><td><div class="row"><img loading="lazy" class="thumb" src="${src(v.video_id,Math.ceil(v.frames/2))}" alt=""><strong>${videoTitle(v)}</strong></div></td>
    <td>${weather[v.weather]||"—"}</td><td>${v.samples}</td><td>${v.cars}</td><td>${v.motos}</td><td>${bar(v,"A")}</td><td>${bar(v,"B")}</td>
    <td>${v[who+"_pending"]}</td><td>${v[who+"_review"]}</td><td><button class="compact" data-video="${v.video_id}">Mở →</button></td></tr>`).join("")}</tbody></table></div>
    <p class="foot">Ô tô gồm car và van. Số lượng theo loại là ước tính trên mẫu. Nhập kết quả của người nào thì chọn người đó trước.</p>
    ${state.review_provenance?'<p id="reviewProvenance" class="help"></p>':""}`;
  if($("reviewProvenance"))$("reviewProvenance").textContent=state.review_provenance;
  $("resume").onclick=()=>start();
  $("reviews").onclick=()=>start("","review");
  main.querySelectorAll("[data-video]").forEach(b=>b.onclick=()=>start(b.dataset.video));
  $("upload").onclick=()=>$("file").click();
  $("file").onchange=async e=>{
    const file=e.target.files[0]; if(!file)return;
    e.target.value="";
    const result=await api("import"+url(),file);
    toast("Đã nhập "+result.count+" nhãn"); await dashboard();
  };
}
const queue=()=>state.samples.filter(s=>(!filter||s.video_id===filter)&&(!statusFilter||s.status===statusFilter));
async function start(video="",status=""){
  if(screen==="label")await refresh();
  filter=video; statusFilter=status;
  const list=queue();
  if(!list.length){toast("Không có mẫu phù hợp");return dashboard()}
  const saved=list.find(s=>s.sample_id===localStorage.getItem(cursorKey()));
  const next=(saved?.status==="pending"&&saved)||list.find(s=>s.status==="pending")||list.find(s=>s.status==="review")||saved||list[0];
  return openSample(next.sample_id);
}
function move(offset,status){
  const list=queue(), index=list.findIndex(s=>s.sample_id===current.sample_id);
  const next=list[index+offset];
  if(offset<0&&!next)return;
  if(offset>0&&!state.locked&&values.status!=="rejected"){
    if(status)persist(status);
    else if(values.status!=="done"&&!current.draftLabels)persist();
  }
  return navigate(()=>next?openSample(next.sample_id):dashboard());
}
function updateReviewAction(){
  const complete=$("complete");
  if(complete)complete.disabled=["done","rejected"].includes(values.status);
  const button=$("skip");
  if(!button)return;
  button.disabled=values.status==="rejected";
  button.textContent=values.status==="review"?"Bỏ xem lại · S":"Xem lại · S";
  button.title=values.status==="review"?"Bỏ dấu xem lại; mẫu thiếu khung hoặc loại xe trở về Chưa xử lý":"Để mẫu này xem lại sau";
}
function toggleReview(){
  if(busy||state.locked||values.status==="rejected")return;
  if(values.status!=="review")return move(1,"review");
  const status=!current.draftLabels&&values.bbox&&values.vehicle_type?"done":"pending";
  return saveSampleStatus(status);
}
function finishSample(){
  if(busy||state.locked||values.status==="rejected")return;
  if(!values.bbox||!values.vehicle_type){
    toast("Để hoàn thành, hãy khôi phục hoặc vẽ khung xe và chọn loại phương tiện.");
    return;
  }
  if(current.draftLabels)return move(1,"done");
  return saveSampleStatus("done");
}
function saveSampleStatus(status){
  const sid=current.sample_id;
  persist(status);
  return navigate(async ()=>{
    await refresh();
    if(statusFilter&&statusFilter!==status)statusFilter="";
    await openSample(sid);
    toast(status==="done"?"Đã lưu · Hoàn thành":current.draftLabels?"Đã bỏ xem lại · Nhãn vẫn chờ duyệt.":"Đã bỏ xem lại · Chưa xử lý vì thiếu khung hoặc loại phương tiện.");
  });
}
function showZoom(canvas){
  const copy=canvas.cloneNode();copy.removeAttribute("id");copy.getContext("2d").drawImage(canvas,0,0);
  $("large").replaceChildren(copy); $("zoom").showModal();
  copy.onclick=()=>$("zoom").close();
}
$("closeZoom").onclick=()=>$("zoom").close();
function draw(canvas,video,n,boxes=[],crop=null){
  return new Promise(resolve=>{
  const img=new Image(), key=Symbol();
  canvas.key=key;
  canvas.onclick=()=>{if(!canvas.dragged&&!canvas.classList.contains("drawing")) showZoom(canvas)};
  canvas.onpointerdown=()=>{canvas.dragged=false};
  img.onerror=()=>{if(canvas.key===key)toast("Thiếu ảnh "+video+" #"+n);resolve(false)};
  img.onload=()=>{
    if(canvas.key!==key){resolve(false);return}
    const ctx=canvas.getContext("2d");
    if(crop){
      const [x,y,r,b]=crop, pad=Math.round(Math.max(b-y,r-x)*.12);
      const l=Math.max(0,x-pad), t=Math.max(0,y-(b-y<85?Math.round(.95*(b-y)):pad));
      canvas.width=Math.min(img.width,r+pad)-l; canvas.height=Math.min(img.height,b+pad)-t;
      ctx.drawImage(img,-l,-t);resolve(true);return;
    }
    canvas.width=img.width;canvas.height=img.height;
    const redraw=(extra=[])=>{
      ctx.drawImage(img,0,0);
      for(const [box,color] of [...boxes,...extra]){
        if(!box)continue;
        const [x,y,r,b]=box;
        ctx.strokeStyle="#0009"; ctx.lineWidth=6; ctx.strokeRect(x,y,r-x,b-y);
        ctx.strokeStyle=color; ctx.lineWidth=3; ctx.strokeRect(x,y,r-x,b-y);
      }
    };
    canvas.redraw=redraw;redraw();resolve(true);
  };
  img.src=src(video,n);
  });
}
function enableDrawing(canvas,callback){
  let origin;
  const point=e=>{
    const rect=canvas.getBoundingClientRect();
    return [Math.round(Math.min(1,Math.max(0,(e.clientX-rect.left)/rect.width))*canvas.width),
            Math.round(Math.min(1,Math.max(0,(e.clientY-rect.top)/rect.height))*canvas.height)];
  };
  const box=e=>{const [x,y]=point(e), [a,b]=origin;return [Math.min(a,x),Math.min(b,y),Math.max(a,x),Math.max(b,y)]};
  canvas.onpointerdown=e=>{
    canvas.dragged=false;
    if(!canvas.redraw||!canvas.classList.contains("drawing"))return;
    canvas.dragged=true;
    canvas.setPointerCapture(e.pointerId);origin=point(e);
  };
  canvas.onpointermove=e=>{if(origin)canvas.redraw([[box(e),"#ffcf4b"]])};
  canvas.onpointerup=e=>{
    if(!origin)return;
    const rect=box(e);origin=null;
    if(rect[2]-rect[0]<3||rect[3]-rect[1]<3){canvas.redraw();return}
    canvas.onclick=null;callback(rect);
  };
  canvas.onpointercancel=()=>{origin=null;canvas.redraw()};
}
function photos(s,box){
  const views=s.views.map((v,i)=>({...v,bbox:i===0?box:v.bbox})).filter(v=>v.bbox);
  $("shots").innerHTML=views.map((v,i)=>`<div class="shot"><canvas id="shot${i}"></canvas><span>#${v.frame_id}</span></div>`).join("");
  views.forEach((v,i)=>{
    const corrected=i===0&&String(box)!==String(s.bbox);
    draw($("shot"+i),s.video_id,v.frame_id,[],corrected?v.bbox:(v.context||v.bbox));
  });
}
let samplePlayback=null;
function stopSamplePlayback(){
  if(!samplePlayback)return;
  clearTimeout(samplePlayback.timer);
  samplePlayback=null;
  if($("playSample"))$("playSample").textContent="▶ Xem chuyển động";
}
function playSample(){
  if(samplePlayback)return stopSamplePlayback();
  const video=videoOf(current), fps=video.fps||5, origin=current.frame_id;
  const frames=Object.keys(current.track_frames||{}).map(Number);
  const start=Math.max(1,origin-Math.ceil(2*fps),Math.min(origin,...frames));
  const end=Math.min(video.frames,origin+Math.ceil(2*fps),Math.max(origin,...frames));
  const token=samplePlayback={};
  $("playSample").textContent="Dừng";
  drawing=null;
  async function step(n){
    if(samplePlayback!==token)return;
    if(n>end){stopSamplePlayback();seek(origin);return}
    frame=n;
    await renderFrame(false);
    if(samplePlayback===token)token.timer=setTimeout(()=>step(n+1),Math.max(120,1000/fps));
  }
  return step(start);
}
function renderFrame(refreshCrops=true){
  const base=frame===current.frame_id, canvas=$("scene");
  $("number").value=frame;
  $("draw").disabled=$("delete").disabled=!base||state.locked;
  $("restore").disabled=$("add").disabled=state.locked;
  $("draw").textContent=drawing==="box"?"Hủy vẽ":"Vẽ lại khung";
  $("add").textContent=drawing==="new"?"Hủy thêm":"+ Thêm xe";
  canvas.classList.toggle("drawing",!!drawing);
  canvas.redraw=null;
  const box=base?values.bbox:current.track_frames?.[frame]||current.views.find(v=>v.frame_id===frame)?.bbox;
  const ready=draw(canvas,current.video_id,frame,[[box,"#39ffbe"]]);
  enableDrawing(canvas,async rect=>{
    if(drawing==="new"){
      if(confirm("Thêm xe mới vào lô chung? Chỉ thực hiện trước khi chia dữ liệu cho A và B.")){
        const added=await api("add?video="+current.video_id+"&number="+frame,{bbox:rect});
        await refresh(); statusFilter=""; return openSample(added.sample_id);
      }
    }else {values.bbox=rect;persist()}
    drawing=null;renderFrame();
  });
  if(refreshCrops)photos(current,values.bbox);
  return ready;
}
function seek(n){
  stopSamplePlayback();
  frame=Math.max(1,Math.min(videoOf(current).frames,Math.round(n)||current.frame_id));
  drawing=null;renderFrame();
}
function form(){
  const keys=visibleFields(values);
  $("fields").innerHTML=keys.map(k=>{
    const choices=state.options[k],value=values[k]||"";
    const input=k.includes("color")?`<div class="between"><span>${choices[value]||"Bỏ qua"}</span><button class="clear" data-field="${k}" data-value="">Xóa</button></div>
      <div class="palette">${Object.entries(choices).filter(([c])=>c!=="no_helmet").map(([c,title])=>`<button class="${value===c?"picked":""}" data-field="${k}" data-value="${c}" title="${title}" aria-label="${title}" style="--paint:${paint[c]}">${c==="unknown"?"?":""}</button>`).join("")}</div>
      ${choices.no_helmet?`<button class="compact ${value==="no_helmet"?"choice":""}" data-field="${k}" data-value="no_helmet">Không đội mũ</button>`:""}`
      :`<select aria-label="${names[k]}" data-select="${k}">${option("","Bỏ qua",value)+options(choices,value)}</select>`;
    return `<tr><td>${names[k]}</td><td>${input}</td></tr>`;
  }).join("");
  $("fields").querySelectorAll("[data-field]").forEach(b=>b.onclick=()=>{
    values[b.dataset.field]=b.dataset.value;form();persist();
  });
  $("fields").querySelectorAll("select").forEach(el=>el.onchange=()=>{
    values[el.dataset.select]=el.value;
    el.blur();
    if(["vehicle_type","riders"].includes(el.dataset.select)){
      cleanRiders();
      form();
    }
    persist();
  });
  if(state.locked)$("fields").querySelectorAll("button,select").forEach(el=>el.disabled=true);
}
async function openSample(sid){
  const token=++generation;
  const result=await api("sample/"+sid+url());
  if(token!==generation)return;
  current=result; values={...result.values}; frame=current.frame_id;drawing=null;
  page("label"); localStorage.setItem(cursorKey(),sid);
  const list=queue(), pos=list.findIndex(s=>s.sample_id===sid), status=values.status||"pending";
  main.innerHTML=`<div class="title"><div><div class="eyebrow">Mẫu ${pos+1} / ${list.length} · Người ${who}</div>
    <div class="row"><h1>${videoTitle(videoOf(current))}</h1><span id="badge" class="tag ${status}">${states[status]}</span></div>
    <p>#${frame} · ${current.timestamp.toFixed(2)} s · ${sid}</p>
    ${current.draftLabels&&["pending","review"].includes(status)?'<p>Nhãn gợi ý · Bấm Hoàn thành để duyệt và chuyển mẫu. Nút Sau chỉ chuyển mẫu.</p>':""}
    ${current.review_note?'<p id="reviewNote" class="help"></p>':""}</div>
    <div class="row"><select id="vid" aria-label="Video">${option("","Tất cả video",filter)+state.videos.map(v=>option(v.video_id,videoTitle(v),filter)).join("")}</select>
    <label class="row" for="filter">Lọc danh sách <select id="filter" aria-label="Lọc danh sách theo trạng thái">${option("","Mọi trạng thái",statusFilter)+options(states,statusFilter)}</select></label>
    <button id="prev" ${pos===0?"disabled":""}>← Trước</button><button class="primary" id="next">${pos===list.length-1?"Tổng quan":"Sau"} →</button></div></div>
    <div class="workspace"><section class="card"><div class="between panelTitle"><strong>Khung hình gốc</strong><small>Nhấp ảnh để phóng to</small></div>
    <div class="media"><canvas id="scene" ${videoOf(current).height>videoOf(current).width?'style="width:auto;max-width:100%;max-height:59vh;margin:auto"':""}></canvas></div>
    <div class="row tools">${current.draftLabels&&current.track_frames?'<button id="playSample">▶ Xem chuyển động</button>':""}<button id="back">−1</button><input type="number" id="number" aria-label="Frame"><button id="forward">+1</button>
    <button id="reset">Về #${frame}</button><button id="draw"></button><button id="delete">Xóa khung</button><button id="restore">Khôi phục</button><button id="add"></button></div>
    <p class="help">Chỉ sửa khung ở frame gốc. Chọn Vẽ lại rồi kéo từ góc này sang góc đối diện.</p></section>
    <section class="card crops"><h2>Ảnh cận cảnh</h2><div class="shots" id="shots"></div></section>
    <section class="card form"><table class="fields"><thead><tr><th>Thuộc tính</th><th>Giá trị</th></tr></thead><tbody id="fields"></tbody></table>
    <div class="actions">${state.locked?"Nhãn đã khóa sau phân xử.":`<small id="saved" role="status">Tự động lưu khi chỉnh sửa</small><button class="primary" id="complete">Hoàn thành</button><div class="row"><button id="skip">Xem lại · S</button><button class="danger" id="reject">Loại mẫu</button></div>`}</div></section></div>
    <p class="help"><b>→</b> hoặc <b>Enter</b> sang mẫu tiếp theo &nbsp; <b>←</b> quay lại &nbsp; <b>S</b> đánh dấu hoặc bỏ xem lại &nbsp; <b>[ ]</b> đổi frame</p>`;
  if($("reviewNote"))$("reviewNote").textContent=current.review_note;
  $("vid").onchange=e=>navigate(()=>start(e.target.value,statusFilter));
  $("filter").onchange=e=>navigate(()=>start(filter,e.target.value));
  $("prev").onclick=()=>move(-1);$("next").onclick=()=>move(1);
  $("back").onclick=()=>seek(frame-1);$("forward").onclick=()=>seek(frame+1);
  $("reset").onclick=()=>seek(current.frame_id);$("number").onchange=e=>seek(+e.target.value);
  if($("playSample"))$("playSample").onclick=playSample;
  $("draw").onclick=()=>{stopSamplePlayback();drawing=drawing==="box"?null:"box";renderFrame()};
  $("add").onclick=()=>{stopSamplePlayback();drawing=drawing==="new"?null:"new";renderFrame()};
  $("delete").onclick=()=>{values.bbox=null;seek(current.frame_id);persist()};
  $("restore").onclick=()=>{values.bbox=current.bbox;seek(current.frame_id);persist()};
  if(!state.locked){
    updateReviewAction();
    $("complete").onclick=finishSample;
    $("skip").onclick=toggleReview;
    $("reject").onclick=()=>{if(confirm("Loại mẫu sai hoặc trùng?"))move(1,"rejected")};
  }
  renderFrame(); form();
}
// Serialize snapshots so a slower earlier write never replaces the latest edit.
let writes=Promise.resolve(), dirty=false, lastError=null;
function persist(status=values.status==="review"?"review":current.draftLabels?"pending":values.bbox&&values.vehicle_type?"done":"pending"){
  if(state.locked)return;
  const path="save/"+current.sample_id+url(), snapshot={...values,status};
  values.status=status;
  updateReviewAction();
  dirty=true;
  $("saved").textContent="Đang lưu…";
  const task=writes.then(()=>api(path,snapshot)).then(()=>{
    if(task!==writes)return;
    dirty=false;lastError=null;
    $("saved").textContent="Đã tự lưu";
    $("badge").className="tag "+status;
    $("badge").textContent=states[status];
  }).catch(error=>{
    if(task!==writes)return;
    lastError=error;
    $("saved").textContent="Chưa lưu được. Chỉnh lại hoặc chuyển mẫu để thử lại.";
    toast(error.message);
  });
  writes=task;
}
async function navigate(action){
  if(busy)return;
  stopSamplePlayback();
  busy=true;
  main.inert=true;
  $("who").disabled=true;
  try{
    if(lastError)persist(values.status);
    await writes;
    if(!dirty)await action();
  }finally{
    busy=false;main.inert=false;$("who").disabled=false;$("who").value=who;
  }
}
window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue=""}});
