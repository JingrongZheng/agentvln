// Headless adapter for Go2-SkyDive. Only the renderer sees the simulator map.
const {Simulator, map} = require('../vendor/go2/sim/engine');
const {K, planes, surface} = require('../vendor/go2/sim/sim-depth');
const {preview} = require('../vendor/go2/core/rgbd');
const sim = new Simulator();
const state = sim.state;
const realtime = process.argv.includes('--realtime');
let secondTurn = false;
let now = 0, steps = 0, frame, serial = 0, sourceFrame;
sim.frame(now);

function tick(dt) {
  now += dt;
  sim.frame(now);
  if (sim.task) steps++;
  sim.step(now);
  if (secondTurn && !sim.task) {
    secondTurn = false;
    if (state.message === '左转 90° · 已完成') sim.command('左转 90°', now);
  }
}
if (realtime) {
  let last = performance.now();
  const timer = setInterval(() => {
    const t = performance.now();
    tick(t - last);
    last = t;
  }, 50);
  timer.unref();
}

function observe() {
  if (!realtime) for (let i = 0; i < 10; i++) tick(100);
  const {x, y, a, pose, action, message, navigation} = state;
  const height = .48, depth = planes(height);
  const columns = [];
  // Optical Z and wall heights follow Go2-SkyDive sim/sim.js.
  for (let i = 0; i < K.w; i++) {
    const theta = Math.atan((i-K.cx)/K.f);
    const dx = Math.sin(a+theta), dy = -Math.cos(a+theta);
    for (let d = .01; d < 20; d += .01) {
      const u = x + d*dx, v = y + d*dy;
      const tile = map[Math.floor(v)]?.[Math.floor(u)];
      if (tile === ' ') continue;
      const z = d*Math.cos(theta), scale = K.f/z;
      const base = K.cy+height*scale, top = base-scale*[0,3,1.85,1.85,.83][tile];
      surface(depth, i, top, base, z);
      const side = Math.abs(u-Math.round(u)) < .01;
      columns.push([Number(tile), Math.ceil(top), Math.floor(base),
                    Math.round(z*10), side, Math.floor(((side?v:u)%1)*100)]);
      break;
    }
  }
  frame = {x, y, a, pose, height, depth, navId:navigation?.id,
           intrinsics:K, id:'sim-'+(++serial), time:now};
  return {id:frame.id, time:now, x, y, a, action, message, navigation, columns, K, height,
          grid:Array.from(sim.latest.data), left:sim.latest.left, top:sim.latest.top};
}

function navigate(x,y) {
  const active = state.navigation;
  if (sim.task && !active) return {status:'rejected',reason:'Step in progress'};
  const cmd = active ? '改目标:'+x+':'+y+':'+active.id : '导航:'+x+':'+y;
  // The existing executor checks the live grid and reachability again at dispatch.
  sim.command(cmd, now);
  if (!state.navigation && state.message === '已到达') return {status:'arrived'};
  if (state.navigation === active || !state.navigation)
    return {status:'rejected',reason:state.message};
  return {status:'accepted', goal_xy:[x,-y], replaced:!!active, id:state.navigation.id};
}

function handle({name, args}) {
  if (name === 'observe') return observe();
  if (name === 'halt') {
    secondTurn = false;
    sim.command('停止', now);
    return {status:'halted'};
  }
  const reject = reason => ({status:'rejected', reason});
  if (name === 'program_bind') {
    if (args.source !== frame?.id || frame.navId !== state.navigation?.id ||
        now-frame.time > (frame.navId == null ? 15000 : 1500)) return reject('Stale source');
    const {data,left,top} = sim.latest;
    sourceFrame = {frame, grid:{data:data.slice(),left,top}};
    return {status:'bound'};
  }
  if (name === 'program_point') {
    if (args.source !== sourceFrame?.frame.id) return reject('Unbound source');
    const f = sourceFrame.frame;
    const hit = preview(f,f.id,[args.u,args.v,args.u,args.v],f,sourceFrame.grid,f.time);
    return hit.goal ? {status:'ok',goal:[hit.goal.x,hit.goal.y]} : reject(hit.reason);
  }
  if (name === 'program_turn') {
    const d = args.degrees;
    if (sim.task || ![-90,-15,15,90,180].includes(d)) return reject('Invalid turn');
    const cmd = (d > 0 ? '左转 ' : '右转 ') + Math.min(90,Math.abs(d)) + '°';
    sim.command(cmd, now);
    if (!sim.task) return reject(state.message);
    secondTurn = d === 180;
    return {status:'accepted'};
  }
  if (name === 'program_go') return navigate(...args.goal);
  if (args.source !== frame?.id) return reject('Wrong source');
  if (name === 'step') {
    if (now-frame.time > 1500 || frame.navId !== state.navigation?.id) return reject('Stale step');
    if (sim.task) return reject('Motion in progress');
    const cmd = {left:'左转 15°',right:'右转 15°',forward:'前进 30cm'}[args.action];
    sim.command(cmd, now);
    return {status:sim.task?'accepted':'rejected', reason:state.message};
  }
  if (name === 'pixel_depth') {
    const i = Math.round(args.u*(K.w-1)), j = Math.round(args.v*(K.h-1));
    const z = frame.depth[j*K.w+i];
    if (!(z>0)) return reject('No valid depth');
    const right = (i-K.cx)*z/K.f;
    return {status:'ok', optical_z_m:z, world_xyz:[
      frame.x + z*Math.sin(frame.a) + right*Math.cos(frame.a),
      -frame.y + z*Math.cos(frame.a) - right*Math.sin(frame.a),
      frame.height - (j-K.cy)*z/K.f]};
  }
  if (!['goto_pixel','goto_region'].includes(name)) return reject('Unknown action');
  const box = name === 'goto_pixel' ? [args.u,args.v,args.u,args.v]
                                   : [args.u0,args.v0,args.u1,args.v1];
  const active = state.navigation;
  if (sim.task && !active) return reject('Step in progress');
  const hit = preview(frame, args.source, box, {...state,navId:active?.id}, sim.latest, now);
  if (!hit.goal) return reject(hit.reason);
  return navigate(hit.goal.x, hit.goal.y);
}

const lines = require('node:readline').createInterface({input:process.stdin});
lines.on('line', line => {
  try {
    const result = handle(JSON.parse(line));
    console.log(JSON.stringify({...result, steps}));
  } catch (e) {
    console.log(JSON.stringify({error:e.message}));
  }
});
