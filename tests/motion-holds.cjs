const assert = require('node:assert/strict');
const {test} = require('node:test');
const motion = require('../skills/codex-anime-pet/assets/runtime/motion-runtime.js');
const transition = require('../skills/codex-anime-pet/assets/runtime/transition-runtime.js');

const scene = {joint_parents: [-1], joint_rest: [[0,0,0]], joint_offsets: [[0,0,0]]};

function frame(timeMs, x, sourcePtsMs, sourceFrameId) {
  return {
    timeMs, sourcePtsMs, sourceFrameId,
    localRotations: [[[1,0,0],[0,1,0],[0,0,1]]],
    jointMatrices: [[1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]],
  };
}

const observed = {
  durationMs: 920, loop: false, sourceStartPtsMs: 1080, sampleMode: 'hold',
  frames: [frame(0, 0, 1080, 'source:1'), frame(800, 10, 1880, 'source:2'),
    frame(920, 10, 1880, 'source:2')],
};
const idle = {durationMs: 1000, loop: false, frames: [frame(0, 2), frame(1000, 2)]};
const library = {actions: {idle, 'motion.fixture': observed}};

test('observed clip holds each exposure and reports physical and playback source times', () => {
  const sampler = motion.create(scene, library);
  const held = sampler.sample('motion.fixture', 799.99);
  assert.equal(held.jointPositions[0][0], 0);
  assert.equal(held.sourceFrameId, 'source:1');
  assert.equal(held.sourcePtsMs, 1080);
  assert.equal(held.sourceClockMs, 1879.99);
  const cut = sampler.sample('motion.fixture', 800);
  assert.equal(cut.jointPositions[0][0], 10);
  assert.equal(cut.sourceFrameId, 'source:2');
  assert.equal(cut.sourceClockMs, 1880);
  const end = sampler.sample('motion.fixture', 950);
  assert.equal(end.jointPositions[0][0], 10);
  assert.equal(end.sourcePtsMs, 1880);
  assert.equal(end.sourceClockMs, 2000);
  assert.equal(end.clockMs, 950);

  const continuous = motion.create(scene, {actions: {clip: {...observed, sampleMode: undefined}}});
  const beforeCut = continuous.sample('clip', 400);
  assert.equal(beforeCut.fraction, 0.5);
  assert.notEqual(beforeCut.jointPositions[0][0], 0);
});

test('bridges take zero derivatives on either side of a held exposure cut', () => {
  const leaving = transition.create(scene, library, {initialAction: 'motion.fixture'});
  leaving.selectAction('idle', 800.1);
  assert.deepEqual(leaving.status().lastBridge.startPVA[0], [10, 0, 0]);
  assert.equal(leaving.sampleAt(920.1).jointPositions[0][0], 6);
  assert.equal(leaving.sampleAt(1040.1).jointPositions[0][0], 2);

  const entering = transition.create(scene, library, {bridgeMs: 799.9});
  entering.selectAction('motion.fixture', 0);
  assert.deepEqual(entering.status().lastBridge.endPVA[0], [0, 0, 0]);
  assert.equal(entering.sampleAt(799.9).jointPositions[0][0], 0);
  assert.equal(entering.sampleAt(800).jointPositions[0][0], 10);
});

test('source-continuous samples real PTS, shortest local rotation and fixed bone length', () => {
  const twoJoints = {joint_parents: [-1, 0], joint_rest: [[0,0,0], [1,0,0]], joint_offsets: [[0,0,0], [1,0,0]]};
  const key = (timeMs, x, degrees) => {
    const keyframe = frame(timeMs, x, 1080+timeMs, `source:${timeMs}`);
    const angle = degrees*Math.PI/180, c = Math.cos(angle), s = Math.sin(angle);
    keyframe.localRotations[0] = [[c,-s,0],[s,c,0],[0,0,1]];
    keyframe.localRotations.push([[1,0,0],[0,1,0],[0,0,1]]);
    keyframe.jointMatrices = [
      [c,s,0,0,-s,c,0,0,0,0,1,0,x,0,0,1],
      [c,s,0,0,-s,c,0,0,0,0,1,0,x+c,s,0,1],
    ];
    return keyframe;
  };
  const frames = [key(0, 0, 170), key(40, 8, -170), key(120, 16, -150)];
  frames.push({...frames[2], timeMs: 150, interpolationBreakBefore: true});
  const sampler = motion.create(twoJoints, {actions: {clip: {
    frames, durationMs: 150, loop: false, sampleMode: 'source-continuous', sourceStartPtsMs: 1080,
  }}});
  const middle = sampler.sample('clip', 20);
  assert.strictEqual(middle.jointPositions[0][0], 4);
  assert.ok(Math.abs(middle.jointPositions[1][0]-3)<1e-12);
  assert.ok(Math.abs(middle.jointPositions[1][1])<1e-12);
  assert.equal(middle.sourceClockMs, 1100);
  assert.equal(middle.sourcePtsMs, 1080);
  assert.equal(middle.sourceNextPtsMs, 1120);
  assert.equal(middle.sourceSpanMode, 'interpolate');
  assert.equal(sampler.sample('clip', 80).jointPositions[0][0], 12);
  for(const authored of frames.slice(0, 3)){
    const sample = sampler.sample('clip', authored.timeMs);
    assert.equal(sample.sourceFrameId, authored.sourceFrameId);
    sample.jointMatrices.forEach((matrix,joint)=>matrix.forEach((x,i)=>{
      assert.ok(Math.abs(x-authored.jointMatrices[joint][i])<1e-12);
    }));
  }
  for(let i=0;i<=9;i++){
    const {jointPositions:[root,tip]}=sampler.sample('clip',i*1000/60);
    assert.ok(Math.abs(Math.hypot(...tip.map((x,j)=>x-root[j]))-1)<1e-12);
  }
  const finalExposure = sampler.sample('clip', 149.9);
  const finished = sampler.sample('clip', 200);
  assert.equal(finalExposure.sourceSpanMode, 'hold');
  assert.equal(finalExposure.sourcePtsMs, 1200);
  assert.equal(finished.sampleTimeMs, 150);
  assert.deepEqual(finished.jointPositions, finalExposure.jointPositions);
});

test('source-continuous holds a disconnected span, then presents the incoming source key', () => {
  const frames = observed.frames.map((item,index)=>index===1?{...item, interpolationBreakBefore: true}:item);
  const sampler = motion.create(scene,{actions:{clip:{...observed, sampleMode:'source-continuous', frames}}});
  const held = sampler.sample('clip', 799.99);
  assert.equal(held.jointPositions[0][0], 0);
  assert.equal(held.sourceSpanMode, 'hold');
  assert.deepEqual(held.sourceFrames, [0, 0]);
  assert.equal(held.sourceClockMs, 1879.99);
  assert.equal(held.sourceSpanEndMs, 800);
  const next = sampler.sample('clip', 800);
  assert.equal(next.jointPositions[0][0], 10);
  assert.equal(next.sourceBreakBefore, true);
  assert.equal(next.sourceFrameId, 'source:2');
  assert.equal(next.sourceSpanMode, 'hold');
});

test('source-timed reach moves a rigid hand with the lengthened forearm', () => {
  const rig = {
    joint_parents: [-1, 0, 1],
    joint_rest: [[0,0,0], [0,2,0], [0,3,0]],
    joint_offsets: [[0,0,0], [0,2,0], [0,1,0]],
  };
  const frames = [0, 40, 80].map(time => {
    const key = frame(time, 0, time, `source:${time}`);
    const extension = time === 40 ? 2 : 0;
    for (const height of [2 + extension, 3 + extension]) {
      const matrix = key.jointMatrices[0].slice();
      matrix[13] = height;
      key.jointMatrices.push(matrix);
      key.localRotations.push(key.localRotations[0]);
    }
    if (extension) key.localPositionDeltas = [[0,0,0], [0,extension,0], [0,0,0]];
    return key;
  });
  const sampler = motion.create(rig, {actions: {reach: {
    frames, durationMs: 80, loop: false, sampleMode: 'source-continuous',
    sourceStartPtsMs: 0, skinStretchChildren: [[0, 1]],
  }}});
  for (const [time, extension] of [[0,0], [20,1], [40,2], [60,1], [80,0]]) {
    const pose = sampler.sample('reach', time);
    assert.deepEqual(pose.jointPositions, [[0,0,0], [0,2+extension,0], [0,3+extension,0]]);
    assert.deepEqual(pose.skinStretch, [[0, [0,0,0,extension/2,0,0]]]);
    assert.deepEqual(pose.jointMatrices[1].slice(0, 12), frames[0].jointMatrices[1].slice(0, 12));
  }
});
