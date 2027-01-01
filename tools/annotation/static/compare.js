"use strict";
const category = key=>key==="status"?{done:states.done,rejected:states.rejected}:state.options[key];
let reasonEdited=false;
let reviewFrame=0,reviewPlaying=false,reviewTimer=null,reviewPlaybackToken=0;
const reviewHistoryKey=()=>`tl-review-last-${state.batch}`;
function reviewTimeline(sample=current){
  const video=videoOf(sample), fps=Number(video.fps)||(sample.video_id.startsWith("camera")?30:25);
  return {fps,total:video.frames,start:Math.max(1,sample.frame_id-Math.round(2*fps)),
    end:Math.min(video.frames,sample.frame_id+Math.round(2*fps)),step:Math.max(1,Math.round(fps/8))};
}
function reviewBoxAt(sample,number){
  return sample.track_frames?.[number]||sample.views.find(view=>view.frame_id===number)?.bbox||null;
}
function stopReviewPlayback(){
  reviewPlaying=false;reviewPlaybackToken++;
  clearTimeout(reviewTimer);reviewTimer=null;
  const button=$("reviewPlay");
  if(button){button.textContent="▶ Phát đoạn ±2 giây";button.setAttribute("aria-pressed","false")}
}
function renderReviewFrame(){
  const canvas=$("scene"),base=reviewFrame===current.frame_id,{fps}=reviewTimeline();
  $("reviewNumber").value=$("reviewSlider").value=reviewFrame;
  $("reviewPosition").textContent=`#${reviewFrame} · ${((reviewFrame-1)/fps).toFixed(2)} giây${base?" · khung gốc để phân xử":""}`;
  $("reviewLegend").textContent=base?"Khung A: xanh dương · B: cam · Cuối: xanh lá":
    reviewBoxAt(current,reviewFrame)?"Khung vàng: vị trí xe theo dữ liệu tham chiếu, cần đối chiếu đúng xe":"Khung này chưa có vị trí tham chiếu; theo dõi đúng xe trên ảnh toàn cảnh";
  const drawButton=$("drawFinal");
  if(drawButton){drawButton.disabled=!base;drawButton.title=base?"Vẽ lại khung tại mốc phân xử":"Bấm Về khung gốc để sửa khung xe"}
  canvas.classList.remove("drawing");canvas.redraw=null;
  const boxes=base?[[active.a.bbox,"#4a9bff"],[active.b.bbox,"#ffa646"],[draft.bbox,"#40f4ad"]]:
    [[reviewBoxAt(current,reviewFrame),"#ffcf4b"]];
  const rendered=draw(canvas,current.video_id,reviewFrame,boxes);
  if(base&&active.diff.length)enableDrawing(canvas,rect=>{draft.bbox=rect;renderChoices()});
  return rendered;
}
function seekReviewFrame(number){
  stopReviewPlayback();
  reviewFrame=Math.max(1,Math.min(reviewTimeline().total,Math.round(Number(number))||current.frame_id));
  return renderReviewFrame();
}
function toggleReviewPlayback(){
  if(reviewPlaying){stopReviewPlayback();return}
  stopReviewPlayback();
  const {start,end,step}=reviewTimeline(),token=reviewPlaybackToken,sid=current.sample_id;
  reviewPlaying=true;reviewFrame=start;
  $("reviewPlay").textContent="⏸ Dừng phát";$("reviewPlay").setAttribute("aria-pressed","true");
  const tick=async()=>{
    if(!reviewPlaying||token!==reviewPlaybackToken||screen!=="compare"||current.sample_id!==sid)return;
    await renderReviewFrame();
    if(!reviewPlaying||token!==reviewPlaybackToken||screen!=="compare"||current.sample_id!==sid)return;
    if(reviewFrame>=end){stopReviewPlayback();return}
    reviewTimer=setTimeout(()=>{reviewFrame=Math.min(end,reviewFrame+step);tick()},125);
  };
  tick();
}
function suggestedReason(item,row){
  const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const source=key=>equal(row[key],item.a[key])?(equal(row[key],item.b[key])?"A và B":"A"):
    equal(row[key],item.b[key])?"B":"giá trị sửa lại";
  const fields=row.status==="rejected"?["status"]:item.diff;
  const parts=fields.map(key=>{
    const origin=source(key);
    if(key==="bbox")return `Khung xe: ${row.bbox?"dùng khung":"không có khung"} (${origin})`;
    const value=key==="status"?(row.status==="rejected"?"loại mẫu":"giữ mẫu"):
      (category(key)||{})[row[key]]||(riderFields().includes(key)&&!riderTypes.includes(row.vehicle_type)?"không áp dụng":"bỏ qua");
    return `${names[key]}: ${value} (${origin})`;
  });
  const prefix="Phân xử A–B: ";
  const included=[];
  for(const part of parts){
    if((prefix+[...included,part].join("; ")+". Các mục còn lại theo giá trị cuối.").length>500)break;
    included.push(part);
  }
  return prefix+included.join("; ")+(included.length<parts.length?". Các mục còn lại theo giá trị cuối.":".");
}
function fillSuggestedReason(force=false){
  if(!active?.diff.length)return;
  const input=$("reason");
  if(force||!reasonEdited){
    input.value=suggestedReason(active,draft);
    reasonEdited=false;
  }
}
function subset(){
  return comparisons.items.filter(item=>
    (compareFilter==="all"||item.diff.length&&(compareFilter==="diff"||
      (compareFilter==="resolved"?Boolean(item.final):!item.final)))&&
    (!fieldFilter||item.diff.includes(fieldFilter)));
}
async function review(sid){
  stopReviewPlayback();
  const token=++generation;
  const result=await api("compare");
  if(token!==generation)return;
  comparisons=result;page("compare");
  const list=subset(), unresolved=result.items.filter(v=>v.diff.length&&!v.final).length;
  const resolved=result.items.filter(v=>v.final).length;
  const last=localStorage.getItem(reviewHistoryKey());
  const videoById=new Map(state.samples.map(sample=>[sample.sample_id,sample.video_id]));
  active=list.find(v=>v.sample_id===sid)||list[0];
  const pos=list.indexOf(active);
  main.innerHTML=`<div class="title"><div><div class="eyebrow">Đối chiếu A và B</div>
    <h1>${unresolved} mẫu chờ phân xử</h1><p>${resolved} mẫu đã phân xử · Có thể mở lại, sửa nhãn cuối và lưu cập nhật.</p></div>
    <div class="row"><select id="scope" aria-label="Lọc trạng thái phân xử">${options({open:"Chưa phân xử",resolved:"Đã phân xử",diff:"Mọi bất đồng",all:"Tất cả mẫu"},compareFilter)}</select>
    <select id="attr">${option("","Mọi thuộc tính",fieldFilter)+options(names,fieldFilter)}</select>
    <button class="compact" id="lastReviewed" ${last&&result.items.some(v=>v.sample_id===last&&v.final)?"":"disabled"}>Mở mẫu vừa lưu</button>
    <a class="button primary" href="/api/export">Tải 8 CSV</a></div></div>
    ${list.length?`<div class="row reviewJump"><label for="reviewSample">Chọn mẫu để xem lại</label>
    <select id="reviewSample">${list.map((item,i)=>option(item.sample_id,`${i+1}. ${videoById.get(item.sample_id)||""} · ${item.sample_id}${item.final?" · Đã phân xử":""}`,active.sample_id)).join("")}</select></div>`:""}
    <div id="pair"></div><details class="tablebox" ${active?"":"open"}><summary>Độ đồng thuận giữa A và B trước phân xử</summary>
    <table><thead><tr><th>Thuộc tính</th><th>Hợp lệ</th><th>Khác</th><th>Đồng thuận (%)</th><th>Cohen κ</th><th>κ có trọng số</th><th>IoU TB</th></tr></thead>
    <tbody>${result.metrics.map(m=>`<tr><td>${names[m.attribute]}</td>${["valid","disagreements","agreement_pct","cohen_kappa","weighted_kappa","mean_iou"].map(k=>`<td>${m[k]??"—"}</td>`).join("")}</tr>`).join("")}</tbody></table></details>`;
  $("scope").onchange=e=>{compareFilter=e.target.value;review()};
  $("attr").onchange=e=>{fieldFilter=e.target.value;review()};
  $("lastReviewed").onclick=()=>{compareFilter="resolved";fieldFilter="";review(last)};
  if(!active){$("pair").innerHTML='<div class="card section">Không còn mẫu khớp với bộ lọc.</div>';return}
  $("reviewSample").onchange=e=>review(e.target.value);
  const s=await api("sample/"+active.sample_id+url());
  if(token!==generation)return;
  current=s;draft={...(active.final||active.a)};reviewFrame=s.frame_id;
  const timeline=reviewTimeline(s);
  $("pair").innerHTML=`<div class="reviewGrid"><section class="card">
    <div class="between section"><strong>${s.video_id} · #${s.frame_id}</strong><div class="row">
    <button class="compact" id="prevPair" ${pos?"":"disabled"}>←</button>${pos+1} / ${list.length}
    <button class="compact" id="nextPair" ${pos+1<list.length?"":"disabled"}>→</button></div></div>
    <canvas id="scene"></canvas>
    <div class="reviewMotion">
      <div class="row"><strong id="reviewPosition" aria-live="off"></strong><button class="compact" id="reviewBase">Về khung gốc #${s.frame_id}</button></div>
      <input id="reviewSlider" type="range" min="1" max="${timeline.total}" value="${s.frame_id}" aria-label="Chọn khung để xem chuyển động">
      <div class="row"><button class="compact" id="reviewBackSecond">−1 giây</button><button class="compact" id="reviewBack">← 1 khung</button>
      <label for="reviewNumber">Khung</label><input id="reviewNumber" type="number" min="1" max="${timeline.total}" value="${s.frame_id}">
      <button class="compact" id="reviewForward">1 khung →</button><button class="compact" id="reviewForwardSecond">+1 giây</button>
      <button class="compact" id="reviewPlay" aria-pressed="false">▶ Phát đoạn ±2 giây</button></div>
      <small id="reviewLegend"></small>
      <p>So vị trí xe với vạch đường, mép đường hoặc cột mốc qua nhiều khung cách nhau 1–2 giây. Vị trí gần như giữ nguyên: <b>Đứng yên</b>; thay đổi rõ: chọn hướng di chuyển. Chưa đủ bằng chứng: <b>Không xác định</b>.</p>
    </div>
    <div class="shots" id="shots"></div></section>
    <section class="tablebox"><div class="between section"><h2>${active.final?"Xem lại / sửa phân xử":active.diff.length?"Phân xử thuộc tính":"Đã đồng thuận"}</h2>
    <span class="tag">${s.sample_id}</span></div>
    <table><thead><tr><th>Thuộc tính</th><th>Người A</th><th>Người B</th><th>Giá trị cuối</th></tr></thead><tbody id="choices"></tbody></table>
    ${active.diff.length?`<div class="actions"><label for="reason">Lý do phân xử</label>
    <small>Gợi ý theo giá trị cuối bạn đang chọn. Bạn có thể sửa, thêm nhận xét từ ảnh trước khi lưu.</small>
    <textarea id="reason" placeholder="Lý do phân xử (bắt buộc)" maxlength="500"></textarea>
    <button class="compact" id="suggestReason" type="button">Điền lại lý do gợi ý</button>
    <button class="primary" id="resolve">${active.final?"Lưu cập nhật phân xử":"Lưu phân xử và tiếp tục →"}</button></div>`:""}</section></div>`;
  $("prevPair").onclick=()=>review(list[pos-1].sample_id);
  $("nextPair").onclick=()=>review(list[pos+1].sample_id);
  $("reviewBase").onclick=()=>seekReviewFrame(s.frame_id);
  $("reviewBack").onclick=()=>seekReviewFrame(reviewFrame-1);
  $("reviewForward").onclick=()=>seekReviewFrame(reviewFrame+1);
  $("reviewBackSecond").onclick=()=>seekReviewFrame(reviewFrame-Math.round(timeline.fps));
  $("reviewForwardSecond").onclick=()=>seekReviewFrame(reviewFrame+Math.round(timeline.fps));
  $("reviewNumber").onchange=e=>seekReviewFrame(e.target.value);
  $("reviewSlider").oninput=e=>seekReviewFrame(e.target.value);
  $("reviewPlay").onclick=toggleReviewPlayback;
  photos(s,s.bbox);
  if(active.diff.length){
    $("reason").value=active.final?.reason||"";
    reasonEdited=Boolean(active.final?.reason);
    $("reason").oninput=()=>{reasonEdited=true};
    $("suggestReason").onclick=()=>fillSuggestedReason(true);
    $("resolve").onclick=async ()=>{
      if(busy)return;busy=true;
      try{
        stopReviewPlayback();
        const editing=Boolean(active.final);
        await api("save/"+s.sample_id+"?who=final",{...draft,reason:$("reason").value});
        localStorage.setItem(reviewHistoryKey(),s.sample_id);
        toast(editing?"Đã cập nhật phân xử":"Đã lưu phân xử");await refresh();await review(editing?s.sample_id:list[pos+1]?.sample_id);
      }finally{busy=false}
    };
  }
  renderChoices();
}
function renderChoices(){
  const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  const title=(k,v)=>k==="bbox"?(v?.join(", ")||"—"):(category(k)[v]||"—");
  const pick=(k,side)=>`<td><button class="compact ${eq(draft[k],active[side][k])?"choice":""}" data-side="${side}" data-key="${k}">${title(k,active[side][k])}</button></td>`;
  const editable=active.diff.length>0;
  const relevant=new Set(["status",...visibleFields(active.a),...visibleFields(active.b),...visibleFields(draft),"bbox",...active.diff]);
  $("choices").innerHTML=Object.keys(names).filter(k=>relevant.has(k)).map(k=>{
    const input=k==="bbox"?`<button class="compact" id="drawFinal">Vẽ mới</button><br><small>${title(k,draft[k])}</small>`:
      `<select data-key="${k}" aria-label="${names[k]} cuối">${k==="status"?"":option("","Bỏ qua",draft[k])}${options(category(k),draft[k])}</select>`;
    return `<tr class="${active.diff.includes(k)?"diff":""}"><td>${names[k]}</td>${pick(k,"a")}${pick(k,"b")}<td>${editable?input:title(k,draft[k])}</td></tr>`;
  }).join("");
  const canvas=$("scene");
  renderReviewFrame();
  if(!editable)return;
  fillSuggestedReason();
  $("choices").querySelectorAll("[data-side]").forEach(b=>b.onclick=()=>{
    const {key,side}=b.dataset;
    if(key==="status"&&draft.status!==active[side].status)draft={...active[side]};
    else draft[key]=active[side][key];
    if(["status","vehicle_type","riders"].includes(key))cleanRiders(draft);
    renderChoices();
  });
  $("choices").querySelectorAll("select").forEach(b=>b.onchange=()=>{
    const key=b.dataset.key;
    draft[key]=b.value;
    if(["status","vehicle_type","riders"].includes(key))cleanRiders(draft);
    renderChoices();
  });
  $("drawFinal").onclick=()=>{stopReviewPlayback();canvas.classList.toggle("drawing")};
}
$("home").onclick=()=>navigate(dashboard);
$("label").onclick=()=>navigate(()=>start());
$("compare").onclick=()=>navigate(()=>{compareFilter="open";fieldFilter="";return review()});
$("who").value=who;
$("who").onchange=e=>navigate(()=>{localStorage.tlWho=who=e.target.value;return dashboard()});
document.addEventListener("keydown",e=>{
  if(screen!=="label"||busy||$("zoom").open||e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;
  if(["SELECT","INPUT","TEXTAREA"].includes(e.target.tagName))return;
  const key=e.key.toLowerCase();
  const actions={enter:()=>move(1),s:toggleReview,arrowleft:()=>move(-1),arrowright:()=>move(1),
    "[":()=>seek(frame-1),"]":()=>seek(frame+1)};
  if(actions[key]){e.preventDefault();actions[key]()}
});
dashboard();
