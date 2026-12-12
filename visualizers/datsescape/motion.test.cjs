const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {LiveMotion, BallMemory, observedRoute, sample} = require('./motion.js');
const mouse = (position = [0,0]) => ({id:'m', position, facing:'up', speed:5});
const frame = extra => ({roundId:'r', turnNo:1, nextTurnIn:1,
  bot_tick_ms:1000,bot_command_accepted:true,bot_command:{mice:[{id:'m',path:[[1,0],[1,1]]}]},
  mice:[mouse()], bot_paths:{m:[[0,0],[1,0],[1,1]]}, ...extra});

const rail = () => ({roundId:'r', turnNo:1,
  cells:Array.from({length:11}, (_,x)=>[x,0]), walls:[[-1,0],[11,0]],
  traps:[{type:'ball',position:[2,0],facing:'right'}]});

test('remembered balls keep moving and bouncing in fog for multiple ticks', () => {
  const memory = new BallMemory();
  memory.set(rail());
  memory.set({roundId:'r',turnNo:2,cells:[],traps:[]});
  assert.equal(memory.poses().length,1);
  assert.equal(memory.poses()[0].inferred,true);
  assert.deepEqual(memory.poses()[0].pose.pos,[8,0]);
  assert.deepEqual(memory.poses(3)[0].pose.pos,[6,0]);
  assert.deepEqual(memory.poses(4)[0].pose.pos,[0,0]);
  assert.deepEqual(memory.poses(4.5)[0].pose.pos,[3,0]);
});

test('ball reappearance resynchronizes without creating duplicates or using array order', () => {
  const memory = new BallMemory();
  memory.set({...rail(),traps:[...rail().traps,{type:'ball',position:[2,2],facing:'right'}],
    cells:[...rail().cells,...rail().cells.map(([x])=>[x,2])],walls:[...rail().walls,[-1,2],[11,2]]});
  const keys=memory.poses().map(b=>b.key);
  memory.set({roundId:'r',turnNo:2,cells:[],traps:[
    {type:'ball',position:[8,2],facing:'right'},
    {type:'ball',position:[8,0],facing:'right'}]});
  assert.equal(memory.poses().length,2);
  assert.deepEqual(memory.poses().map(b=>b.key),keys);
  assert(memory.poses().every(b=>!b.inferred));
});

test('unknown floor stops prediction; newly learned geometry resumes it', () => {
  const memory = new BallMemory();
  memory.set({...rail(),cells:[[2,0],[3,0]],walls:[]});
  assert.deepEqual(memory.poses(100)[0].pose.pos,[3,0]);
  memory.set({roundId:'r',turnNo:2,cells:[],explored_cells:rail().cells,explored_walls:rail().walls,traps:[]});
  assert.deepEqual(memory.poses()[0].pose.pos,[8,0]);
});

test('visible empty prediction, round replacement, and backward seek clear old balls', () => {
  const memory = new BallMemory();
  memory.set(rail());
  memory.set({roundId:'r',turnNo:2,cells:[[8,0]],traps:[]});
  assert.equal(memory.poses().length,0);
  memory.set(rail());
  memory.set({roundId:'new',turnNo:2,traps:[]});
  assert.equal(memory.poses().length,0);
  memory.set({...rail(),turnNo:10});
  memory.set({roundId:'r',turnNo:9,traps:[]});
  assert.equal(memory.poses().length,0);
});

test('LIVE balls animate past a single tick while mice hold at command endpoint', () => {
  const motion = new LiveMotion();
  const f={...frame(),...rail()};
  const original=JSON.stringify(f);
  motion.set(f,0);
  assert.deepEqual(motion.ballsAt(motion.tickMs*2)[0].pose.pos,[6,0]);
  assert.deepEqual(motion.pose('mouse:m',motion.tickMs*2).pos,[1,1]);
  assert.equal(JSON.stringify(f),original);
});

test('legacy plans are held until server positions confirm actual movement', () => {
  const m = new LiveMotion();
  const path = Array.from({length:20}, (_, i) => [i+1, 0]);
  m.set(frame({bot_command:null,bot_command_accepted:null,bot_paths:{m:path}}), 0);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [0,0]);
  m.set(frame({turnNo:2, mice:[mouse([5,0])], bot_command:null,bot_paths:{},moves:[{mouseId:'m',steps:5}]}), 1000);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [0,0]);
  assert.deepEqual(m.pose('mouse:m', 1500).pos, [2.5,0]);
  assert.deepEqual(m.pose('mouse:m', 2000).pos, [5,0]);
});

test('round 73: wrong lab_6 previews reconcile along floor without a snap or wall crossing', () => {
  const {frames}=JSON.parse(fs.readFileSync(`${__dirname}/fixtures/round73-motion.json`,'utf8'));
  const motion=new LiveMotion();motion.set(frames[0],0);
  for (const entity of frames[0].mice) assert.deepEqual(motion.pose(`mouse:${entity.id}`,500).pos,entity.position);
  motion.set(frames[1],1500);
  for (const entity of frames[1].mice) {
    const previous=frames[0].mice.find(m=>m.id===entity.id);
    const route=observedRoute(frames[0],frames[1],entity.id);
    if (entity.id.startsWith('976ed')) {
      // This move contains unseen intermediate floor. Preserve the server
      // endpoint rather than inventing a route through fog.
      assert.equal(route,null);
      assert.deepEqual(motion.pose(`mouse:${entity.id}`,1500).pos,entity.position);
      continue;
    }
    assert(route);
    assert.deepEqual(route[0],previous.position);assert.deepEqual(route.at(-1),entity.position);
    assert(route.length-1<=frames[1].moves.find(m=>m.mouseId===entity.id).steps);
    const walls=new Set(frames[1].explored_walls.map(String));
    for (let i=1;i<route.length;i++) {
      assert(!walls.has(String(route[i])));
      assert.equal(Math.abs(route[i][0]-route[i-1][0])+Math.abs(route[i][1]-route[i-1][1]),1);
    }
    assert.deepEqual(motion.pose(`mouse:${entity.id}`,1500).pos,previous.position);
  }
  // The next snapshot arrives while an earlier confirmed move is still
  // animating. Fractional positions must continue, not snap to the grid.
  const poses=new Map(frames[1].mice.map(m=>[m.id,motion.pose(`mouse:${m.id}`,2800).pos]));
  motion.set(frames[2],2800);
  for (const entity of frames[2].mice) {
    assert.deepEqual(motion.pose(`mouse:${entity.id}`,2800).pos,poses.get(entity.id));
    assert.deepEqual(motion.pose(`mouse:${entity.id}`,10000).pos,entity.position);
  }
});

test('reconstruction rejects unknown geometry, teleports and impossible step counts', () => {
  const before=frame({bot_command:null,bot_command_accepted:null,bot_paths:{}});
  const after=frame({turnNo:2,mice:[mouse([2,0])],moves:[{mouseId:'m',steps:2}]});
  assert.equal(observedRoute(before,after,'m'),null);
  assert.deepEqual(observedRoute(before,{...after,cells:[[1,0]]},'m'),[[0,0],[1,0],[2,0]]);
  assert.equal(observedRoute(before,{...after,cells:[[1,0]],moves:[{mouseId:'m',steps:1}]},'m'),null);
  assert.equal(observedRoute(before,{...after,cells:[[1,0]],moves:[{mouseId:'m',steps:2,reason:'teleport'}]},'m'),null);
});

test('animation duration follows tick cadence rather than nextTurnIn phase', () => {
  const motion=new LiveMotion();
  for (const phase of [0.04,0.65,1.49]) {
    motion.set(frame({bot_tick_ms:1500,nextTurnIn:phase}),0,true);
    assert.deepEqual(motion.pose('mouse:m',750).pos,[1,0]);
    assert.deepEqual(motion.pose('mouse:m',1500).pos,[1,1]);
  }
});

test('exact action overrides longer preview, including seven steps with boots', () => {
  const m = new LiveMotion();
  const path = Array.from({length:20}, (_, i) => [i+1, 0]);
  m.set(frame({bot_paths:{m:path}, bot_command:{mice:[{id:'m',path:path.slice(0,2)}]}}), 0);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [2,0]);
  m.set(frame({mice:[{...mouse(),speed:7}], bot_paths:{m:path},bot_command:{mice:[{id:'m',path:path.slice(0,7)}]}}), 0, true);
  assert.deepEqual(m.pose('mouse:m', 1000).pos, [7,0]);
});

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
  m.set(frame({turnNo:2, mice:[mouse([1,0])], bot_paths:{m:[[1,0],[1,1]]},bot_command:{mice:[{id:'m',path:[[1,1]]}]}}), 250);
  assert.deepEqual(m.pose('mouse:m', 250).pos, [0.5,0]);
  assert.deepEqual(m.pose('mouse:m', 300).pos, [0.6,0]);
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
  const sandbox = {DatsEscapeMotion:{LiveMotion, BallMemory,observedRoute,sample}, console, devicePixelRatio:1,
    document:{getElementById:id => {if (!elements.has(id)) elements.set(id,element()); return elements.get(id);}},
    window:{addEventListener:noop}, performance:{now:()=>now}, setInterval:noop, clearInterval:noop,
    requestAnimationFrame:noop, fetch: async () => ({ok:true, json:async()=>reply})};
  vm.createContext(sandbox);
  const html = fs.readFileSync(`${__dirname}/visualizer.html`, 'utf8');
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], sandbox);
  for (const [input, expected] of [
    [{size:[823,823]}, [411,411]],
    [{size:[900,900]}, [450,450]],
    [{size:[823,823], evacuationCells:[[409,409]]}, [411,411]],
    [{size:[800,600]}, [400,300]],
    [{mapSize:[121,121]}, [60,60]],
    [{evacuationCells:[[8,10],[10,10]]}, [9,10]],
  ]) {
    const result = vm.runInContext(`inferExitCenter(${JSON.stringify(input)})`, sandbox);
    assert.deepEqual(Array.from(result), expected);
  }
  await new Promise(resolve => setImmediate(resolve));
  let downloaded, downloadClicks=0;
  sandbox.document.createElement = () => (downloaded={click(){downloadClicks++;},remove(){}});
  sandbox.document.body={appendChild(){}};
  vm.runInContext('selectedFile="/logs/раунд 50.jsonl";downloadSelectedFile()',sandbox);
  assert.equal(downloadClicks,1);
  assert.equal(downloaded.href,`api/download?file=${encodeURIComponent('/logs/раунд 50.jsonl')}`);
  assert.equal(downloaded.download,'раунд 50.jsonl');
  vm.runInContext('selectedFile="";downloadSelectedFile()',sandbox);
  assert.equal(downloadClicks,1);
  vm.runInContext('selectedFile="test"', sandbox);
  reply = {total_frames:1,index:0,frame:frame({
    cells:Array.from({length:21},(_,i)=>[i%7,Math.floor(i/7)]),
    enemy:[{id:'e', position:[0,2], facing:'right', walked:[[0,2],[1,2]], hp:100}],
    traps:[{position:[0,1], facing:'right', type:'ball'}],
    bot_squad:{phase:'search',destination:[411,411],anchor:[0,0],goal:[3,0],reason:'branches_assigned'},
    bot_objectives:{m:{role:'scout',target:[3,0],action:'assigned',local:{type:'heal',target:[0,0],resume_target:[3,0]}}},
    bot_strategy:{goal:[3,0],leader:'m',remaining_estimate:10,recovery_target:[6,0],trunk:[[0,0],[3,0]],continuation:[[3,0],[411,0],[411,411]],
      hypotheses:{m:{center:[[0,0],[411,0],[411,411]],join:[[0,0],[3,0]]}}},
    remembered_loot:[{kind:'coins',position:[10,2],visible:false,last_seen_turn:0}],
    passage_topology:{components:2,counts:{known:1,dead_end:1,unexplored:1},edges:[{kind:'unexplored',points:[[0,0],[1,0]]},{kind:'dead_end',points:[[5,2]]}]}
  })};
  await vm.runInContext('fetchFrame(-1, false)', sandbox);
  assert.match(elements.get('squadStrategy').textContent,/Разведка ветвей/);
  assert.match(elements.get('miceList').innerHTML,/Разведчик/);
  assert.match(elements.get('miceList').innerHTML,/Локально: Лечится/);
  assert.match(elements.get('squadStrategy').textContent,/Главная ветка/);
  assert.match(elements.get('squadStrategy').textContent,/1 изученных/);
  assert.match(elements.get('squadStrategy').textContent,/Отдельные участки карты: 2/);
  assert.match(elements.get('squadStrategy').textContent,/Выход из цикла: проверяем \[6, 0\]/);
  let copied, stopped=false;
  sandbox.navigator={clipboard:{writeText:async text=>{copied=JSON.parse(text);}}};
  await sandbox.copyMouse(0,false,{}, {stopPropagation(){stopped=true;}});
  assert(stopped);
  assert.deepEqual(copied.objective.target,[3,0]);
  assert.equal(copied.squad.phase,'search');
  assert.deepEqual(copied.branch.personal.join,[[0,0],[3,0]]);
  assert.equal(copied.objective.local.type,'heal');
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
