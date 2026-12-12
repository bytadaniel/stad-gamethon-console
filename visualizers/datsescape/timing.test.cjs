const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(`${__dirname}/visualizer.html`, 'utf8');
const source = html.slice(html.indexOf('class FrameCadence'), html.indexOf('const liveCadence'));
const FrameCadence = vm.runInNewContext(`${source}; FrameCadence`);
const frame = (turnNo, roundId='r') => ({turnNo, roundId, nextTurnIn:0.03});

test('cadence uses full delivered frame period and ignores short nextTurnIn and duplicate polls', () => {
  const c = new FrameCadence();
  assert.equal(c.observe(frame(1), 0), 1500);
  assert.equal(c.observe(frame(1), 450), 1500);
  assert.equal(c.observe(frame(1), 900), 1500);
  assert.equal(c.observe(frame(2), 1500), 1500);
  for (let turn=3; turn<=30; turn++) c.observe(frame(turn), 1500+(turn-2)*2000);
  assert.ok(c.tickMs > 1990 && c.tickMs < 2000);
});

test('missing ticks learn delivery interval; round, rewind and long disconnect reset or bound timing', () => {
  const c = new FrameCadence();
  c.observe(frame(1), 0);
  assert.equal(c.observe(frame(3), 3000), 4500);
  assert.equal(c.tickMs, 1500);
  assert.equal(c.observe(frame(5), 6000), 3000);
  assert.equal(c.tickMs, 1500);
  assert.equal(c.observe(frame(1,'new-round'), 7000), 1500);
  assert.equal(c.tickMs, 1500);
  c.observe(frame(2,'new-round'), 10000);
  assert.equal(c.observe(frame(0,'new-round'), 11000), 1500);
  c.reset();
  assert.equal(c.tickMs, 1500);
});

test('LIVE canvas progresses linearly for mice, enemies and balls across the entire tick', async () => {
  const noop = () => {};
  const elements = new Map();
  const ctx = new Proxy({}, {get:(o,k)=>o[k] || (k.startsWith('create') ? ()=>({addColorStop:noop}) : noop)});
  const element = () => ({style:{}, classList:{add:noop, remove:noop}, addEventListener:noop,
    getContext:()=>ctx, parentElement:{getBoundingClientRect:()=>({width:800,height:600})}});
  let now=0, reply={files:[]};
  const sandbox = {console, devicePixelRatio:1, performance:{now:()=>now},
    document:{getElementById:id=>{if(!elements.has(id))elements.set(id,element());return elements.get(id);}},
    window:{addEventListener:noop}, setInterval:noop, clearInterval:noop, requestAnimationFrame:noop,
    fetch:async()=>({ok:true,json:async()=>reply})};
  vm.createContext(sandbox);
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],sandbox);
  await new Promise(resolve=>setImmediate(resolve));
  vm.runInContext('selectedFile="test"; testBalls=[]; testEnemies=[]; drawSpikedBall=(x,y)=>testBalls.push(x); drawMouseSprite=(x,y,r,a,c,o)=>{if(o.isEnemy)testEnemies.push(x)}',sandbox);
  const state = (turn, x) => ({...frame(turn), mice:[{id:'m',position:[x,0],facing:'right',hp:100}],
    enemy:[{id:'e',position:[x,2],facing:'right'}], traps:[{position:[x,1],type:'ball',facing:'right'}],
    bot_paths:{m:[[0,0],[1,0],[2,0],[3,0]]}});
  reply={total_frames:1,index:0,frame:state(1,0)};
  await vm.runInContext('fetchFrame(-1,false)',sandbox);
  now=1500;reply={total_frames:2,index:1,frame:state(2,3)};
  await vm.runInContext('fetchFrame(-1,true)',sandbox);
  assert.equal(vm.runInContext('animDurMs',sandbox),1500);
  now=2250;
  vm.runInContext('renderFrame()',sandbox);
  assert.equal(vm.runInContext('lastRenderedMice[0].x',sandbox),1.5);
  assert.equal(vm.runInContext('testBalls.at(-1)',sandbox),424);
  assert.equal(vm.runInContext('testEnemies.at(-1)',sandbox),424);
  await vm.runInContext('fetchFrame(-1,true)',sandbox);
  assert.equal(vm.runInContext('animStartMs',sandbox),1500);
  now=2600;vm.runInContext('renderFrame()',sandbox);
  assert.ok(vm.runInContext('lastRenderedMice[0].x',sandbox)>2);
  assert.ok(vm.runInContext('lastRenderedMice[0].x',sandbox)<3);
  vm.runInContext('mode="timeline"',sandbox);
  now=3000;reply={total_frames:3,index:2,frame:state(3,4)};
  await vm.runInContext('fetchFrame(2,true)',sandbox);
  assert.equal(vm.runInContext('animDurMs',sandbox),850);
});
