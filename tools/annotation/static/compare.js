"use strict";
const category = key=>key==="status"?{done:states.done,rejected:states.rejected}:state.options[key];
function subset(){
  return comparisons.items.filter(item=>
    (compareFilter==="all"||item.diff.length&&(compareFilter==="diff"||!item.final))&&
    (!fieldFilter||item.diff.includes(fieldFilter)));
}
async function review(sid){
  const token=++generation;
  const result=await api("compare");
  if(token!==generation)return;
  comparisons=result;page("compare");
  const list=subset(), unresolved=result.items.filter(v=>v.diff.length&&!v.final).length;
  active=list.find(v=>v.sample_id===sid)||list[0];
  const pos=list.indexOf(active);
  main.innerHTML=`<div class="title"><div><div class="eyebrow">Đối chiếu A và B</div>
    <h1>${unresolved} mẫu chờ phân xử</h1><p>Xuất nhãn cuối chỉ gồm mẫu đã đồng thuận hoặc đã phân xử và được giữ lại.</p></div>
    <div class="row"><select id="scope">${options({open:"Chưa phân xử",diff:"Mọi bất đồng",all:"Tất cả mẫu"},compareFilter)}</select>
    <select id="attr">${option("","Mọi thuộc tính",fieldFilter)+options(names,fieldFilter)}</select>
    <a class="button primary" href="/api/export">Tải 8 CSV</a></div></div>
    <div id="pair"></div><details class="tablebox" ${active?"":"open"}><summary>Độ đồng thuận giữa A và B trước phân xử</summary>
    <table><thead><tr><th>Thuộc tính</th><th>Hợp lệ</th><th>Khác</th><th>Đồng thuận (%)</th><th>Cohen κ</th><th>κ có trọng số</th><th>IoU TB</th></tr></thead>
    <tbody>${result.metrics.map(m=>`<tr><td>${names[m.attribute]}</td>${["valid","disagreements","agreement_pct","cohen_kappa","weighted_kappa","mean_iou"].map(k=>`<td>${m[k]??"—"}</td>`).join("")}</tr>`).join("")}</tbody></table></details>`;
  $("scope").onchange=e=>{compareFilter=e.target.value;review()};
  $("attr").onchange=e=>{fieldFilter=e.target.value;review()};
  if(!active){$("pair").innerHTML='<div class="card section">Không còn mẫu khớp với bộ lọc.</div>';return}
  const s=await api("sample/"+active.sample_id+url());
  if(token!==generation)return;
  current=s;draft={...(active.final||active.a)};
  $("pair").innerHTML=`<div class="reviewGrid"><section class="card">
    <div class="between section"><strong>${s.video_id} · #${s.frame_id}</strong><div class="row">
    <button class="compact" id="prevPair" ${pos?"":"disabled"}>←</button>${pos+1} / ${list.length}
    <button class="compact" id="nextPair" ${pos+1<list.length?"":"disabled"}>→</button></div></div>
    <canvas id="scene"></canvas><div class="row tools"><span class="tag">A · xanh dương</span><span class="tag review">B · cam</span><span class="tag done">Cuối · xanh lá</span></div>
    <div class="shots" id="shots"></div></section>
    <section class="tablebox"><div class="between section"><h2>${active.diff.length?"Phân xử thuộc tính":"Đã đồng thuận"}</h2>
    <span class="tag">${s.sample_id}</span></div>
    <table><thead><tr><th>Thuộc tính</th><th>Người A</th><th>Người B</th><th>Giá trị cuối</th></tr></thead><tbody id="choices"></tbody></table>
    ${active.diff.length?`<div class="actions"><textarea id="reason" placeholder="Lý do phân xử (bắt buộc)" maxlength="500"></textarea>
    <button class="primary" id="resolve">Lưu phân xử và tiếp tục →</button></div>`:""}</section></div>`;
  $("prevPair").onclick=()=>review(list[pos-1].sample_id);
  $("nextPair").onclick=()=>review(list[pos+1].sample_id);
  photos(s,s.bbox);
  if(active.diff.length){
    $("reason").value=active.final?.reason||"";
    $("resolve").onclick=async ()=>{
      if(busy)return;busy=true;
      try{
        await api("save/"+s.sample_id+"?who=final",{...draft,reason:$("reason").value});
        toast("Đã lưu phân xử");await refresh();await review(list[pos+1]?.sample_id);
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
  canvas.classList.remove("drawing");
  draw(canvas,current.video_id,current.frame_id,[[active.a.bbox,"#4a9bff"],[active.b.bbox,"#ffa646"],[draft.bbox,"#40f4ad"]]);
  if(!editable)return;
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
  $("drawFinal").onclick=()=>canvas.classList.toggle("drawing");
  enableDrawing(canvas,rect=>{draft.bbox=rect;renderChoices()});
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
