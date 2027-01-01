// Run with: node --test tools/annotation/test_ui.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('draft playback follows the tracked frames and never confirms a sample', async () => {
  const ui = app({status:'pending', vehicle_type:'motorcycle', bbox:[1,2,3,4]});
  await ui.run(`
    current={video_id:'v1',frame_id:14,track_frames:{11:[],14:[],16:[]},draftLabels:true};
    state.videos=[{video_id:'v1',frames:21,fps:5}];
    let frames=[],tick;
    setTimeout=fn=>{tick=fn};
    renderFrame=()=>frames.push(frame);
    playSample()
  `);
  for(let i=0;i<6;i++)await ui.run("tick()");
  assert.equal(ui.run('frames.join(",")'),'11,12,13,14,15,16,14');
  assert.equal(ui.run('samplePlayback'),null);
  await ui.run('playSample()');
  await ui.run('seek(13);tick()');
  assert.equal(ui.run('frame'),13);
  assert.equal(ui.saved().status,'pending');
});

test('draft edits and moving forward do not approve a suggestion', async () => {
  const ui = app({status:'pending',vehicle_type:'car',bbox:[1,1,15,10]});
  await ui.run("current.draftLabels=true; state.samples.push({sample_id:'s1',status:'pending'}); values.color='blue';persist();move(1)");
  assert.equal(ui.saved().status,'pending');
  assert.equal(ui.saved().color,'blue');
  await ui.run("finishSample()");
  assert.equal(ui.saved().status,'done');
});

function app(row, {filter = '', failSave = false} = {}) {
  const elements = new Map();
  let saved = structuredClone(row);
  const context = vm.createContext({
    document: {getElementById(id) {
      if (!elements.has(id)) elements.set(id, {setAttribute(){},querySelectorAll(){return []},classList:{remove(){},toggle(){}}});
      return elements.get(id);
    }},
    window: {addEventListener() {}}, localStorage: {}, setTimeout, clearTimeout, structuredClone, File: class File {},
    async fetch(url, options) {
      if (url.startsWith('/api/save/')) {
        if (failSave) return {ok: false, json: async () => ({detail: 'Save failed'})};
        saved = JSON.parse(options.body);
      }
      const result = url.startsWith('/api/state')
        ? {batch: 'test', locked: false, samples: [{sample_id: 's0', status: saved.status}]}
        : {ok: true};
      return {ok: true, json: async () => result};
    },
    initialRow: structuredClone(row), initialFilter: filter,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, 'static/app.js'), 'utf8'), context);
  vm.runInContext(`
    state={batch:'test',locked:false,samples:[{sample_id:'s0',status:initialRow.status}]};
    current={sample_id:'s0'};values=initialRow;statusFilter=initialFilter;
    let opened=null,notice='';
    openSample=async sid=>{opened=sid;updateReviewAction()};
    toast=message=>{notice=message};
  `, context);
  return {
    run: code => vm.runInContext(code, context),
    saved: () => saved,
  };
}

test('clearing review without a box keeps labels and returns to pending', async () => {
  const ui = app({status:'review', bbox:null, vehicle_type:'car', color:'red'}, {filter:'review'});
  await ui.run('toggleReview()');
  assert.equal(ui.saved().status, 'pending');
  assert.equal(ui.saved().bbox, null);
  assert.equal(ui.saved().color, 'red');
  assert.equal(ui.run('opened'), 's0');
  assert.equal(ui.run('statusFilter'), '');
  assert.equal(ui.run("$('skip').textContent"), 'Xem lại · S');
  assert.match(ui.run('notice'), /Chưa xử lý/);
  await ui.run('persist();writes');
  assert.equal(ui.saved().status, 'pending');
});

test('clearing review completes a valid sample and keeps it visible', async () => {
  const ui = app({status:'review', bbox:[1,2,10,20], vehicle_type:'other', riders:'2'});
  await ui.run('toggleReview()');
  assert.equal(ui.saved().status, 'done');
  assert.equal(ui.saved().riders, '2');
  assert.equal(ui.run('opened'), 's0');
  assert.match(ui.run('notice'), /Hoàn thành/);
});

test('complete explicitly saves a review sample as done and clears the list filter', async () => {
  const ui = app({status:'review', bbox:[1,2,10,20], vehicle_type:'car', color:'red'}, {filter:'review'});
  await ui.run('finishSample()');
  assert.equal(ui.saved().status, 'done');
  assert.equal(ui.saved().color, 'red');
  assert.equal(ui.run('opened'), 's0');
  assert.equal(ui.run('statusFilter'), '');
  assert.equal(ui.run("$('complete').disabled"), true);
  assert.equal(ui.run('notice'), 'Đã lưu · Hoàn thành');
});

test('complete saves a pending sample without altering labels', async () => {
  const ui = app({status:'pending', bbox:[1,2,10,20], vehicle_type:'other', riders:'2'});
  await ui.run('finishSample()');
  assert.equal(ui.saved().status, 'done');
  assert.equal(ui.saved().riders, '2');
});

test('complete explains missing information and leaves the saved review unchanged', async () => {
  for (const row of [
    {status:'review', bbox:null, vehicle_type:'car'},
    {status:'review', bbox:[1,2,10,20], vehicle_type:''},
  ]) {
    const ui = app(row);
    await ui.run('finishSample()');
    assert.equal(ui.saved().status, 'review');
    assert.equal(ui.run('opened'), null);
    assert.match(ui.run('notice'), /khôi phục hoặc vẽ khung xe/);
  }
});

test('clearing review without a vehicle type returns to pending', async () => {
  const ui = app({status:'review', bbox:[1,2,10,20], vehicle_type:''});
  await ui.run('toggleReview()');
  assert.equal(ui.saved().status, 'pending');
});

test('autosaving edits preserves an explicit review mark', async () => {
  const ui = app({status:'review', bbox:[1,2,10,20], vehicle_type:'car'});
  await ui.run('persist();writes');
  assert.equal(ui.saved().status, 'review');
});

test('failed save does not navigate or announce that review was cleared', async () => {
  const ui = app({status:'review', bbox:null, vehicle_type:'car'}, {failSave:true});
  await ui.run('toggleReview()');
  assert.equal(ui.saved().status, 'review');
  assert.equal(ui.run('opened'), null);
  assert.equal(ui.run('notice'), 'Save failed');
});

test('locked, rejected, and busy samples ignore the review button', async () => {
  for (const guard of ['state.locked=true', "values.status='rejected'", 'busy=true']) {
    const ui = app({status:'review', bbox:null, vehicle_type:'car'});
    ui.run(guard);
    await ui.run('toggleReview()');
    assert.equal(ui.saved().status, 'review');
    assert.equal(ui.run('opened'), null);
  }
});

function comparison() {
  const ui = app({status:'done', bbox:[1,2,10,20], vehicle_type:'car'});
  ui.run('document.addEventListener=()=>{};dashboard=async()=>{}');
  ui.run(fs.readFileSync(path.join(__dirname, 'static/compare.js'), 'utf8'));
  ui.run(`
    state.options={color:{white:'Trắng',silver:'Bạc',red:'Đỏ',unknown:'Không xác định'},
      direction:{down:'Xuống',up:'Lên'}};
    active={diff:['color','direction'],
      a:{status:'done',vehicle_type:'car',color:'white',direction:'up'},
      b:{status:'done',vehicle_type:'car',color:'silver',direction:'down'}};
    draft={...active.a,direction:'down'};
    reasonEdited=false;
  `);
  return ui;
}

test('reason suggestions follow current choices without inventing visual observations', () => {
  const ui = comparison();
  ui.run('fillSuggestedReason()');
  assert.match(ui.run("$('reason').value"), /Màu xe: Trắng \(A\)/);
  assert.match(ui.run("$('reason').value"), /Hướng đi: Xuống \(B\)/);
  ui.run("draft.color='unknown';fillSuggestedReason()");
  assert.match(ui.run("$('reason').value"), /Không xác định \(giá trị sửa lại\)/);
  ui.run("draft.status='rejected';fillSuggestedReason()");
  assert.match(ui.run("$('reason').value"), /loại mẫu/);
  assert.doesNotMatch(ui.run("$('reason').value"), /Màu xe/);
});

test('editing a suggested reason protects it until the user requests a new suggestion', () => {
  const ui = comparison();
  ui.run("fillSuggestedReason();$('reason').value='Thân xe trắng, vùng tối do bóng cây';reasonEdited=true;draft.color='red';fillSuggestedReason()");
  assert.equal(ui.run("$('reason').value"), 'Thân xe trắng, vùng tối do bóng cây');
  ui.run('fillSuggestedReason(true)');
  assert.match(ui.run("$('reason').value"), /Màu xe: Đỏ/);
  assert.equal(ui.run('reasonEdited'), false);
});

test('review filters show saved decisions separately and retain the attribute filter', () => {
  const ui = comparison();
  ui.run(`comparisons={items:[
    {sample_id:'open',diff:['color'],final:null},
    {sample_id:'saved',diff:['color'],final:{color:'white'}},
    {sample_id:'direction',diff:['direction'],final:{direction:'up'}},
    {sample_id:'agreed',diff:[],final:null}]};compareFilter='resolved'`);
  assert.equal(ui.run("subset().map(item=>item.sample_id).join(',')"), 'saved,direction');
  ui.run("fieldFilter='direction'");
  assert.equal(ui.run("subset()[0].sample_id"), 'direction');
  ui.run("fieldFilter='';compareFilter='open'");
  assert.equal(ui.run("subset()[0].sample_id"), 'open');
});

function timeline() {
  const ui = comparison();
  ui.run(`
    state.videos=[{video_id:'MVI_20011',frames:664},{video_id:'camera1_offline_1',frames:600,fps:30}];
    current={sample_id:'s',video_id:'MVI_20011',frame_id:193,
      views:[{frame_id:190,bbox:[5,10,20,30]}],track_frames:{194:[7,12,22,32]}};
    active.a.bbox=[1,2,10,20];active.b.bbox=[2,3,11,21];draft.bbox=[3,4,12,22];
    let drawn=null;
    draw=async(canvas,video,number,boxes)=>{drawn={video,number,boxes}};
    enableDrawing=()=>{};
    $('scene').classList={remove(){}};
    $('reviewPlay').setAttribute=()=>{};
    screen='compare';
  `);
  return ui;
}

test('timeline uses source FPS, clamps frames and keeps draft labels unchanged', async () => {
  const ui = timeline();
  assert.equal(ui.run('reviewTimeline().start'), 143);
  assert.equal(ui.run('reviewTimeline().end'), 243);
  assert.equal(ui.run("reviewTimeline({video_id:'camera1_offline_1',frame_id:10}).start"), 1);
  assert.equal(ui.run("reviewTimeline({video_id:'camera1_offline_1',frame_id:10}).end"), 70);
  const before = ui.run('JSON.stringify(draft)');
  await ui.run('seekReviewFrame(194)');
  assert.equal(ui.run('drawn.number'), 194);
  assert.equal(ui.run('JSON.stringify(drawn.boxes[0][0])'), '[7,12,22,32]');
  assert.equal(ui.run("$('drawFinal').disabled"), true);
  await ui.run('seekReviewFrame(193)');
  assert.equal(ui.run('drawn.boxes.length'), 3);
  assert.equal(ui.run("$('drawFinal').disabled"), false);
  await ui.run('seekReviewFrame(10000)');
  assert.equal(ui.run('reviewFrame'), 664);
  assert.equal(ui.run('drawn.boxes[0][0]'), null);
  await ui.run('seekReviewFrame(-1)');
  assert.equal(ui.run('reviewFrame'), 1);
  assert.equal(ui.run('JSON.stringify(draft)'), before);
});

test('stopping playback cancels frame advancement and restores the play button', async () => {
  const ui = timeline();
  ui.run('toggleReviewPlayback();stopReviewPlayback()');
  await new Promise(resolve => setTimeout(resolve, 160));
  assert.equal(ui.run('reviewPlaying'), false);
  assert.equal(ui.run('reviewFrame'), 143);
  assert.equal(ui.run("$('reviewPlay').textContent"), '▶ Phát đoạn ±2 giây');
});

test('reopening a saved decision loads its labels and saves corrections on the same sample', async () => {
  const ui = timeline();
  ui.run(`
    const storage=new Map();localStorage.getItem=key=>storage.get(key)||null;localStorage.setItem=(key,value)=>storage.set(key,value);
    state.samples=[{sample_id:'saved',video_id:'MVI_20011'}];
    state.options.vehicle_type={car:'Ô tô'};
    const savedItem={...active,sample_id:'saved',final:{...draft,color:'silver',reason:'Đã xem ảnh trước đó'}};
    const compareData={items:[savedItem],metrics:[]};
    const sourceSample={...current,sample_id:'saved',values:{...active.a}};
    let submitted=null;
    api=async(path,body)=>{
      if(path==='compare')return structuredClone(compareData);
      if(path.startsWith('sample/'))return structuredClone(sourceSample);
      if(path.startsWith('save/')){submitted=structuredClone(body);compareData.items[0].final=structuredClone(body);return {ok:true}}
      throw Error('Unexpected request '+path);
    };
    refresh=async()=>{};page=id=>{screen=id};photos=()=>{};
    compareFilter='resolved';
  `);
  await ui.run("review('saved')");
  assert.equal(ui.run('draft.color'), 'silver');
  assert.equal(ui.run("$('reason').value"), 'Đã xem ảnh trước đó');
  ui.run("draft.direction='stopped';$('reason').value='Kiểm tra nhiều khung: đứng yên'");
  await ui.run("$('resolve').onclick()");
  assert.equal(ui.run('submitted.direction'), 'stopped');
  assert.equal(ui.run('submitted.reason'), 'Kiểm tra nhiều khung: đứng yên');
  assert.equal(ui.run('active.sample_id'), 'saved');
  assert.equal(ui.run('draft.direction'), 'stopped');
  assert.equal(ui.run('localStorage.getItem(reviewHistoryKey())'), 'saved');
});
