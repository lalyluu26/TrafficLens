// Lightweight interaction test with a mocked DOM; no browser package or live labels modified.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const path=require('path');
const source=fs.readFileSync(path.join(__dirname,'label_frames.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const draft=JSON.parse(fs.readFileSync('backend/data/detection-labeling/dot3-0060-0080/tracking-assistant-draft.json','utf8'));
const graphics=new Proxy({}, {get:()=>()=>{}});
class Element {
 constructor(){this.children=[];this.value='';this.style={};this.width=848;this.height=480;this.parentElement={};this.tagName='DIV'}
 replaceChildren(){this.children=[]} appendChild(x){this.children.push(x)}
 cloneNode(){const n=new Element();n.value=this.value;n.textContent=this.textContent;return n}
 getContext(){return graphics} getBoundingClientRect(){return {left:0,top:0,width:848,height:480}}
 setPointerCapture(){} addEventListener(){} pause(){}
 click(){if(this.onclick)this.onclick({target:this})}
}
const elements={};const el=id=>elements[id]||(elements[id]=new Element());
const posted=[];
class Image {constructor(){this.complete=false;this.naturalWidth=0}set src(value){this.complete=true;this.naturalWidth=848;if(this.onload)this.onload()}}
const context={document:{getElementById:el,createElement:()=>new Element()},Image,confirm:()=>true,location:{},console,
 fetch:async(url,options)=>{if(options){const p=JSON.parse(options.body);posted.push(p);return {ok:true,json:async()=>({reviewed:p.frames.filter(f=>f.reviewed).length})}}return {ok:true,json:async()=>structuredClone(draft)}}};
vm.createContext(context);vm.runInContext(source,context);
const settle=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
 await settle();
 assert.equal(el('trackingbar').style.display,'flex');
 el('frame').onchange({target:{value:'1'}}); // source image 2
 el('items').children[0].click();el('newid').click();await settle();
 assert.equal(posted.at(-1).frames[1].objects[0].track_id,'motorcycle_001');
 assert.equal(el('trackid').style.background,'#00e5ff');
 const beforeSelect=posted.length;
 el('frame').onchange({target:{value:'2'}}); // source image 3
 assert(el('focuslabel').textContent.includes('motorcycle_001')); // persists across frames
 el('items').children[0].click();
 assert.equal(posted.length,beforeSelect); // selecting a vehicle never edits annotations
 el('referencecanvas').onclick({clientX:248,clientY:106});await settle();
 assert.equal(posted.at(-1).frames[2].objects[0].track_id,'motorcycle_001');
 assert(el('items').children[0].style.borderLeft.includes('#00e5ff'));
 assert.equal(el('items').children[1].style.opacity,0.3);
 assert.equal(el('reviewed').disabled,true); // second motorcycle still lacks ID
 el('items').children[1].click();el('trackid').value='motorcycle_001';el('applyid').click();
 assert(el('state').textContent.includes('trùng ID'));
 el('newid').click();await settle();
 assert.equal(posted.at(-1).frames[2].objects[1].track_id,'motorcycle_002');
 assert.equal(el('reviewed').disabled,false);
 el('reviewed').onchange({target:{checked:true}});await settle();
 assert.equal(posted.at(-1).frames[2].reviewed,true);
 console.log('PASS: create ID, copy from reference frame, prevent duplicate, require complete IDs before review');
})().catch(error=>{console.error(error);process.exitCode=1});
