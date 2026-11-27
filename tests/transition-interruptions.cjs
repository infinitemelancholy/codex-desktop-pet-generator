const assert = require('node:assert/strict');
const path = require('node:path');
const runtime = require(path.resolve(__dirname, '../skills/codex-anime-pet/assets/runtime/transition-runtime.js'));
const motion = require(path.resolve(__dirname, '../skills/codex-anime-pet/assets/runtime/motion-runtime.js'));

const rotation = [[1,0,0],[0,1,0],[0,0,1]];
const matrix = [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const scene = {
  joint_parents: [-1],
  joint_offsets: [[0,0,0]],
  joint_rest: [[0,0,0]],
  expressionMorphs: {channels: {brow: {}}},
};
const clip = brow => ({
  durationMs: 1000,
  loop: false,
  frames: [0,500,1000].map(timeMs => ({
    timeMs,
    jointMatrices: [matrix],
    localRotations: [rotation],
    expression: {brow},
  })),
});
const library = {actions: {idle: clip(0), upset: clip(1), neutral: clip(0.6)}};

const filmed = {
  durationMs:120, loop:false, sampleMode:'source-continuous', sourceStartPtsMs:700,
  frames:[0,40,80,120].map((timeMs,i)=>({
    timeMs, sourcePtsMs:700+Math.min(80,timeMs), sourceFrameId:'source:'+Math.min(2,i),
    interpolationBreakBefore:i===1||i===3, localRotations:[rotation],
    jointMatrices:[[...matrix.slice(0,12),[0,20,21,21][i],0,0,1]],
  })),
};
const fromIdle=runtime.create(scene,{actions:{idle:clip(0),dance:filmed}});
fromIdle.selectAction('dance',100);
assert.equal(fromIdle.sample(340).sourceClockMs,700);
assert.equal(fromIdle.sample(350).jointPositions[0][0],0);
assert.equal(fromIdle.sample(380).jointPositions[0][0],20);
assert.equal(fromIdle.sample(460).sourceClockMs,820);
const afterCut=runtime.create(scene,{actions:{idle:clip(0),dance:filmed}},{initialAction:'dance'});
afterCut.selectAction('idle',40.03);
const [position,velocity,acceleration]=afterCut.status().lastBridge.startPVA[0];
assert.ok(Math.abs(position-20.00075)<1e-7 && Math.abs(velocity-.025)<1e-7 && Math.abs(acceleration)<1e-6);

for(const offset of [0,0.15,80,239.85,240,240.15]){
  const control = runtime.create(scene,library,{initialAction:'upset'});
  control.selectAction('idle',380);
  const cut = 380 + offset;
  const before = control.sample(cut).expression.brow;
  const changed = control.selectAction('neutral',cut);
  assert.equal(changed.actionId,'neutral');
  assert.ok(Math.abs(before - changed.expression.brow) < 1e-14);
  for(let dt=0;dt<=240;dt+=0.125){
    const current = control.sample(cut+dt);
    assert.ok(current.expression.brow>=0 && current.expression.brow<=1);
  }
  assert.equal(control.sample(cut+240).expression.brow,0.6);
}
const ending = {
  durationMs: 3600,
  loop: false,
  frames: [0, 3533.3333333333335, 3566.6666666666665, 3600].map((timeMs, i) => ({
    timeMs,
    jointMatrices: [matrix],
    localRotations: [rotation],
    expression: {brow: [0.0044, 0.0014, 0.0002, 0][i]},
  })),
};
const endingLibrary = {actions: {idle: clip(0), ending}};
const sampler = motion.create(scene, endingLibrary);
for (const offset of [1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12]) {
  const time = ending.durationMs - offset;
  const value = sampler.sample('ending', time).expression.brow;
  assert.ok(value >= 0 && value <= 0.0002);
  const controller = runtime.create(scene, endingLibrary, {initialAction:'ending'});
  assert.equal(controller.selectAction('idle', time).expression.brow, value);
}
assert.equal(sampler.sample('ending', ending.durationMs).expression.brow, 0);

const rest = clip(0);
const phases = ['establish', 'hold', 'release'];
for (const [i, frame] of rest.frames.entries()) {
  frame.bodySupportRequests = [{anchorId:'rest.lie.head', state:phases[i], bodySupportPassed:false}];
}
const restLibrary = {actions:{idle:clip(0), 'rest.lie':rest}};
const restSampler = motion.create(scene, restLibrary);
assert.deepEqual(restSampler.sample('idle', 0).bodySupportRequests, []);
assert.deepEqual(restSampler.sample('rest.lie', 499.875).bodySupportRequests, rest.frames[0].bodySupportRequests);
assert.deepEqual(restSampler.sample('rest.lie', 500).bodySupportRequests, rest.frames[1].bodySupportRequests);
const restController = runtime.create(scene, restLibrary);
assert.deepEqual(restController.selectAction('rest.lie', 380).bodySupportRequests, rest.frames[0].bodySupportRequests);
assert.deepEqual(restController.sample(1380).bodySupportRequests, rest.frames[2].bodySupportRequests);

const shoeScene = {...scene, positions:[[0,0,0]], vertex_owners:[7], skin_joints:[[0]], skin_weights:[[1]]};
const launch = clip(0);
for (const frame of launch.frames) frame.support = {left:'planted'};
const risingFromRest = state => {
  const action = clip(0);
  for (const frame of action.frames) {
    frame.jointMatrices = [[...matrix]];
    frame.jointMatrices[0][13] = (frame.timeMs-500)/20;
    frame.support = {left:'body-support-request'};
    frame.bodySupportRequests = [{anchorId:'head', state, bodySupportPassed:false}];
  }
  return action;
};
const ground = {floorY:0, shoeOwners:[7], groundedActions:['launch']};
const bridgeToLaunch = (state, transitionGround, target = launch) => {
  const actions = {rest:risingFromRest(state), launch:target};
  const player = runtime.create(shoeScene, {actions, transitionGround}, {initialAction:'rest'});
  player.selectAction('launch',500);
  return player;
};
const beforeFloor = bridgeToLaunch('release',undefined);
const afterFloor = bridgeToLaunch('release',ground);
assert.ok(beforeFloor.sampleAt(620).jointPositions[0][1]>1);
assert.ok(afterFloor.sampleAt(620).jointPositions[0][1]<1e-12);
assert.equal(afterFloor.sampleAt(620).transition.groundConstraint,'registered-shoe-floor');
for(const time of [500,740]) assert.deepEqual(afterFloor.sampleAt(time).jointMatrices,beforeFloor.sampleAt(time).jointMatrices);
assert.deepEqual(bridgeToLaunch('hold',ground).sampleAt(620).jointMatrices,beforeFloor.sampleAt(620).jointMatrices);
const bodyIngress = {...launch, frames:[launch.frames[0],{...launch.frames[0],timeMs:80,
  bodySupportRequests:rest.frames[1].bodySupportRequests},{...launch.frames[0],timeMs:150},...launch.frames.slice(1)]};
assert.equal(bridgeToLaunch('release',ground,bodyIngress).sampleAt(620).transition.groundConstraint,undefined);

const hold = 'interaction.drag.hold';
const release = 'interaction.drag.release';
const recoveryActions = {idle: clip(0), rest: risingFromRest('release'), [hold]: clip(0.8), [release]: clip(0.2)};
const recoveryLibrary = {actions: recoveryActions,
  transitionRecovery: {rest: {phaseMs: [0, 1000], maxDurationMs: 400, duringEntry: true, destinations: ['idle', hold]}}};
const samePose = (actual, expected) => {
  for (const [index, value] of actual.jointMatrices[0].entries()) {
    assert.ok(Math.abs(value - expected.jointMatrices[0][index]) < 1e-12);
  }
  assert.ok(Math.abs(actual.expression.brow - expected.expression.brow) < 1e-12);
};

const entry = runtime.create(scene, recoveryLibrary);
const uninterrupted = runtime.create(scene, {actions: recoveryActions});
entry.selectAction('rest', 300);
uninterrupted.selectAction('rest', 300);
const queued = entry.selectAction('idle', 425);
assert.equal(queued.actionId, 'rest');
assert.equal(entry.status().recovery.endClockMs, 940);
samePose(queued, uninterrupted.sample(425));
samePose(entry.sample(535), uninterrupted.sample(535));
samePose(entry.sample(540), uninterrupted.sample(540));
assert.equal(entry.sample(940).actionId, 'idle');
samePose(entry.sample(940), uninterrupted.sample(1300));

for (const releaseAt of [525, 700, 900, 975, 1300]) {
  const drag = runtime.create(scene, recoveryLibrary, {initialAction: 'rest'});
  const original = drag.sample(500);
  const dragged = drag.beginDrag(500);
  assert.equal(dragged.actionId, hold);
  assert.equal(drag.status().actionStartMs, 500);
  assert.equal(drag.status().lastBridge.startClockMs, 900);
  assert.equal(drag.status().activeTransition, false);
  assert.equal(drag.sample(510).actionElapsedMs, 0);
  samePose(dragged, original);
  const beforeRelease = drag.sample(releaseAt);
  const released = drag.endDrag(releaseAt);
  assert.equal(released.actionId, release);
  samePose(released, beforeRelease);
  if (releaseAt < 900) {
    assert.equal(released.transitionApplied, false);
    samePose(drag.sample(900), uninterrupted.sampleAt(1300));
  }
  const resumed = drag.sample(releaseAt + recoveryActions[release].durationMs);
  assert.equal(resumed.actionId, 'rest');
  assert.equal(resumed.sampleTimeMs, 1000);
}
const regrab = runtime.create(scene, recoveryLibrary, {initialAction: 'rest'});
regrab.beginDrag(500);
regrab.endDrag(550);
const releasePose = regrab.sample(600);
samePose(regrab.beginDrag(600), releasePose);
assert.equal(regrab.status().lastBridge.startClockMs, 900);
regrab.endDrag(650);
regrab.selectAction('idle', 675);
assert.equal(regrab.sample(1650).actionId, 'idle');
const shortRelease = clip(0.2);
shortRelease.durationMs = 240;
shortRelease.frames.forEach(frame => { frame.timeMs *= 0.24; });
const ongoing = runtime.create(scene, {...recoveryLibrary, actions: {...recoveryActions, [release]: shortRelease}},
  {initialAction: 'rest'});
ongoing.beginDrag(100);
ongoing.endDrag(140);
assert.equal(ongoing.sample(380).actionId, 'rest');
assert.equal(ongoing.status().recovery.endClockMs, 500);
assert.equal(ongoing.sample(500).sampleTimeMs, 1000);
assert.equal(ongoing.status().recovery, undefined);
console.log('6 interruption offsets, 11526 bounded expression samples, 6 clip endpoint offsets, body support, shoe-floor handoff, entry recovery and 5 immediate drag releases');
