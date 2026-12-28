// Run with: node --test tools/annotation/test_ui.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function app(row, {filter = '', failSave = false} = {}) {
  const elements = new Map();
  let saved = structuredClone(row);
  const context = vm.createContext({
    document: {getElementById(id) {
      if (!elements.has(id)) elements.set(id, {});
      return elements.get(id);
    }},
    window: {addEventListener() {}}, localStorage: {}, setTimeout, clearTimeout, File: class File {},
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
