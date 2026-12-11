const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {LiveMotion} = require('./motion.js');
const mouse = (position = [0,0]) => ({id:'m', position, facing:'up', speed:5});
const frame = extra => ({roundId:'r', turnNo:1, nextTurnIn:1,
  mice:[mouse()], bot_paths:{m:[[0,0],[1,0],[1,1]]}, ...extra});

test('latest path advances around corners at constant speed and holds after one tick', () => {
  const m = new LiveMotion(), f = frame();
  const original = JSON.stringify(f);
  m.set(f, 0);
  assert.deepEqual(m.pose('mouse:m', 250).pos, [0.5,0]);
  assert.deepEqual(m.pose('mouse:m', 750).pos, [1,0.5]);
  assert.deepEqual(m.pose('mouse:m', 100000).pos, [1,1]);
  assert.equal(JSON.stringify(f), original);
});

test('dash excludes target marker and preserves head, rejected commands and heal stay still', () => {
  const m = new LiveMotion();
  const cmd = {mice:[{id:'m', target:'e', path:[[1,0],[2,0]]}]};
  m.set(frame({bot_command:cmd}), 0);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [1,0]);
  assert.equal(m.pose('mouse:m', 500).angle, -Math.PI/2);
  m.set(frame({bot_command:cmd, bot_command_accepted:false}), 0, true);
  assert.deepEqual(m.pose('mouse:m', 500).pos, [0,0]);
  m.set(frame({bot_command:{mice:[{id:'m', heal:1}]}}), 0, true);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [0,0]);
});

test('authoritative teleport and round replacement snap; removed mice vanish', () => {
  const m = new LiveMotion();
  m.set(frame(), 0);
  m.set(frame({turnNo:2, mice:[mouse([30,40])], bot_paths:{}, moves:[{mouseId:'m', reason:'teleport'}]}), 1000);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [30,40]);
  m.set(frame({roundId:'other', mice:[mouse([0,0])], bot_paths:{}}), 1100);
  assert.deepEqual(m.pose('mouse:m', 1100).pos, [0,0]);
  m.set(frame({mice:[]}), 1200);
  assert.equal(m.pose('mouse:m', 1200), null);
});

test('small axial correction is continuous and completes before new path', () => {
  const m = new LiveMotion();
  m.set(frame(), 0);
  m.set(frame({turnNo:2, mice:[mouse([1,0])], bot_paths:{m:[[1,0],[1,1]]}}), 250);
  assert.deepEqual(m.pose('mouse:m', 250).pos, [0.5,0]);
  assert.deepEqual(m.pose('mouse:m', 300).pos, [0.75,0]);
  assert.deepEqual(m.pose('mouse:m', 1250).pos, [1,1]);
});

test('known walls clip routes; active pits stop mice but not balls; balls reflect', () => {
  const m = new LiveMotion();
  m.set(frame({walls:[[1,1]]}), 0);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [1,0]);
  const cells = [[0,0],[1,0],[2,0],[3,0]];
  m.set(frame({cells, walls:[[-1,0],[4,0]],
    known_static_traps:[{position:[1,0], active:true}],
    traps:[{position:[0,0], type:'ball', facing:'right'}]}), 0, true);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [1,0]);
  assert.deepEqual(m.pose('ball:0', 500).pos, [3,0]);
  assert.deepEqual(m.pose('ball:0', 1000).pos, [0,0]);
});

test('enemy prediction stops at unknown floor and stationary enemies stay still', () => {
  const m = new LiveMotion();
  m.set(frame({enemy:[{id:'e', position:[0,0], facing:'right', speed:5}]}), 0);
  m.set(frame({turnNo:2, cells:[[1,0],[2,0]], enemy:[{id:'e', position:[1,0], facing:'right', speed:5}]}), 1000);
  assert.deepEqual(m.pose('enemy:e', 1550).pos, [1.5,0]);
  assert.deepEqual(m.pose('enemy:e', 5000).pos, [2,0]);
  m.set(frame({turnNo:3, cells:[[1,0],[2,0]], enemy:[{id:'e', position:[1,0], facing:'right', speed:5}]}), 2000);
  assert.deepEqual(m.pose('enemy:e', 3000).pos, [1,0]);
});

test('canvas integration: duplicate polling keeps progress, timeline freezes, stale responses ignored', async () => {
  const elements = new Map();
  const noop = () => {};
  const ctx = new Proxy({}, {get: (o, k) => o[k] || (k.startsWith('create') ? () => ({addColorStop:noop}) : noop)});
  const element = () => ({style:{}, classList:{add:noop, remove:noop}, addEventListener:noop,
    getContext:()=>ctx, parentElement:{getBoundingClientRect:()=>({width:800,height:600})}});
  let now = 0, reply = {files:[]};
  const sandbox = {DatsEscapeMotion:{LiveMotion}, console, devicePixelRatio:1,
    document:{getElementById:id => {if (!elements.has(id)) elements.set(id,element()); return elements.get(id);}},
    window:{addEventListener:noop}, performance:{now:()=>now}, setInterval:noop, clearInterval:noop,
    requestAnimationFrame:noop, fetch: async () => ({ok:true, json:async()=>reply})};
  vm.createContext(sandbox);
  const html = fs.readFileSync(`${__dirname}/visualizer.html`, 'utf8');
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], sandbox);
  await new Promise(resolve => setImmediate(resolve));
  vm.runInContext('selectedFile="test"', sandbox);
  reply = {total_frames:1,index:0,frame:frame({
    cells:Array.from({length:21},(_,i)=>[i%7,Math.floor(i/7)]),
    enemy:[{id:'e', position:[0,2], facing:'right', walked:[[0,2],[1,2]], hp:100}],
    traps:[{position:[0,1], facing:'right', type:'ball'}]
  })};
  await vm.runInContext('fetchFrame(-1, false)', sandbox);
  now = 250;
  vm.runInContext('renderFrame()', sandbox);
  assert.equal(vm.runInContext('lastRenderedMice[0].x', sandbox), 0.5);
  assert.equal(vm.runInContext('liveMotion.pose("ball:0", 250).pos[0]', sandbox), 1.5);
  assert.equal(vm.runInContext('liveMotion.pose("enemy:e", 250).pos[0]', sandbox), 0.5);
  await vm.runInContext('fetchFrame(-1, true)', sandbox);
  now = 750;
  vm.runInContext('renderFrame()', sandbox);
  assert.equal(vm.runInContext('lastRenderedMice[0].y', sandbox), 0.5);
  vm.runInContext('setMode("timeline")', sandbox);
  await new Promise(resolve => setImmediate(resolve));
  now = 900;
  vm.runInContext('renderFrame()', sandbox);
  assert.equal(vm.runInContext('lastRenderedMice[0].x', sandbox), 0);
  const requests = [];
  sandbox.fetch = () => new Promise(resolve => requests.push(resolve));
  const first = vm.runInContext('fetchFrame(0, false)', sandbox);
  const second = vm.runInContext('fetchFrame(1, false)', sandbox);
  requests[1]({ok:true,json:async()=>({total_frames:2,index:1,frame:frame({turnNo:2})})});
  await second;
  requests[0]({ok:true,json:async()=>reply});
  await first;
  assert.equal(vm.runInContext('curFrame.turnNo', sandbox), 2);
});
