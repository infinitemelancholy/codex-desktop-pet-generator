const assert = require('node:assert/strict');
const {test} = require('node:test');
const motion = require('../skills/codex-anime-pet/assets/runtime/motion-runtime.js');
const native = require('../skills/codex-anime-pet/assets/runtime/native-player.js');
const position = require('../skills/codex-anime-pet/assets/runtime/action-position-runtime.js');
const transition = require('../skills/codex-anime-pet/assets/runtime/transition-runtime.js');

const hold = 'interaction.drag.hold';
const release = 'interaction.drag.release';
const rotation = [[1,0,0],[0,1,0],[0,0,1]];
const matrixAt = x => [1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1];
const scene = {
  frozenModelSha256: 'a'.repeat(64),
  positions: [[0,0,0]],
  joint_parents: [-1],
  joint_offsets: [[0,0,0]],
  joint_rest: [[0,0,0]],
  jointMatrices: [matrixAt(0)],
};
const clip = (durationMs, loop, keys) => ({durationMs,loop,keys});
const clips = {
  idle: clip(1000,true,[[0,0],[500,10],[1000,0]]),
  'motion.once': clip(1000,false,[[0,0],[500,10],[1000,20]]),
  [hold]: clip(1000,true,[[0,1],[1000,1]]),
  [release]: clip(600,false,[[0,1],[600,0]]),
};
const library = {actions:Object.fromEntries(Object.entries(clips).map(([id,{durationMs,loop,keys}]) => [
  id,{durationMs,loop,frames:keys.map(([timeMs,x]) => ({
    timeMs,localRotations:[rotation],jointMatrices:[matrixAt(x)],
  }))},
]))};
const streams = {
  schema:position.schema,clock:'actor',vertexCount:1,frozenModelSha256:scene.frozenModelSha256,
  defaultAction:'idle',transitionMs:240,
  actions:Object.fromEntries(Object.entries(clips).map(([id,{durationMs,loop,keys}]) => [
    id,{durationMs,loop,sampleMode:'linear',samples:keys.map(([timeMs,x]) => ({timeMs,worldPositions:[x,0,0]}))},
  ])),
};
const prepared = position.prepare(scene,streams,native.parsePositionStream);
const motionSampler = motion.create(scene,library);

for (const [kind, create, actualX, directX] of [
  ['rigged', () => transition.create(scene,library),
    packet => packet.jointPositions[0][0], (id,phase) => motionSampler.sample(id,phase).jointPositions[0][0]],
  ['action-position', () => position.create(scene,prepared,native.samplePositionPacket),
    packet => packet.worldPositions[0], (id,phase) => native.samplePositionPacket(prepared.clips[id].entry,phase).worldPositions[0]],
]) {
  test(kind+' retains the interrupted looping phase through a second grab and repeated scheduler requests', () => {
    const player = create();
    player.beginDrag(1450);
    player.sample(1550,'idle');
    player.endDrag(1600);
    player.beginDrag(1770);
    player.endDrag(1850);
    const packet = player.sample(1850+600+240,'idle');
    assert.equal(player.status().actionPhaseOffsetMs,1450);
    assert.equal(player.status().resumeAction,null);
    assert.equal(packet.actionElapsedMs,240);
    assert.equal(packet.secondaryClockMs,2690);
    assert.equal(actualX(packet),directX('idle',690));
  });

  test(kind+' starts a different queued action at zero and clamps a resumed once clip', () => {
    const queued = create();
    queued.beginDrag(500);
    queued.selectAction('motion.once',600);
    queued.endDrag(700);
    const start = queued.sample(1540,'motion.once');
    assert.equal(queued.status().actionPhaseOffsetMs,0);
    assert.equal(actualX(start),directX('motion.once',240));

    const resumed = create();
    resumed.selectAction('motion.once',50);
    resumed.beginDrag(1000);
    resumed.endDrag(1100);
    const end = resumed.sample(1940,'motion.once');
    assert.equal(resumed.status().actionPhaseOffsetMs,950);
    assert.equal(actualX(end),directX('motion.once',1000));
  });
}
