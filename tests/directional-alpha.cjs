'use strict';

const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {existsSync, mkdtempSync, readFileSync, rmSync} = require('node:fs');
const {createServer} = require('node:http');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {setTimeout: delay} = require('node:timers/promises');

const roots = [process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA].filter(Boolean);
const browsers = [process.env.PET_GL_BROWSER, ...roots.flatMap(base => [
  path.join(base, 'Google/Chrome/Application/chrome.exe'),
  path.join(base, 'Microsoft/Edge/Application/msedge.exe'),
])];
const browser = browsers.find(file => file && existsSync(file));

const fixture = String.raw`
async function inspectDirectionalPaint() {
  async function png(width, height, pixels) {
    const canvas = new OffscreenCanvas(width, height);
    const data = new ImageData(new Uint8ClampedArray(pixels), width, height);
    canvas.getContext('2d').putImageData(data, 0, 0);
    return canvas.convertToBlob();
  }
  const base = await png(1, 1, [42, 42, 42, 255]);
  const neutral = [20,40,60,255, 255,255,255,64, 80,100,120,255, 255,255,255,64];
  const lid = Array.from({length:4}, () => [40,180,120,64]).flat();
  const gaze = Array.from({length:4}, () => [220,40,220,64]).flat();
  const raised = [30,75,100,255, 255,255,255,64, 90,135,160,255, 255,255,255,64];
  const depth = [255,255,0,128, 0,0,0,0, 255,255,0,128, 0,0,0,0];
  const atlas = await png(4, 9, [neutral,neutral,lid,gaze,gaze,gaze,gaze,raised,depth].flat());
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 32;
  document.body.append(canvas);
  const scene = {
    imageSize:[4,4], textureSize:[1,1], textureURL:'base.png',
    positions:[[-.5,-.5,0],[3.5,-.5,0],[3.5,3.5,0],[-.5,3.5,0]],
    uv:[[0,0],[1,0],[1,1],[0,1]], triangles:[[0,1,2],[0,2,3]], vertex_owners:[1,1,1,1],
    joint_rest:[[0,0,0],[1,2,0],[3,2,0]], skin_joints:[[0],[0],[0],[0]], skin_weights:[[1],[1],[1],[1]],
    directionalPaint:{
      textureURL:'atlas.png', tileSize:[2,2], columns:2, sampleCount:2, projectionBounds:[0,0,4,4],
      frontFadeDegrees:null, anchorJoint:null, excludedJoints:[], matte:true,
      eyelidBand:{top:1,height:1,steps:1}, gazeBand:{top:1,height:1},
      raisedArmBand:{top:1,height:1,liftRange:[1,2],torsoJoint:0,handJoints:[1,2]},
      surfaceDepthRadius:4, surfaceDepthBands:[{owners:[1],top:0,height:1,tolerance:.5}],
    },
  };
  const renderer = await PetModelRenderer.create(canvas, scene, {
    baseURL:'https://fixture.invalid/',
    fetchResource:url => new Response(url.pathname==='/base.png'?base:atlas),
  });
  const gl = canvas.getContext('webgl2');
  const samples = {};
  function read(packet, x, y) {
    if (!renderer.render(packet) || gl.getError()) throw Error('WebGL fixture did not draw');
    const offset = (y*32+x)*4;
    return Array.from(renderer.readPixels().slice(offset,offset+4));
  }
  const translation = (x,y) => [1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,0,1];
  try {
    Object.assign(samples, {
      registered:read({yaw:0},15,17),
      inBetween:read({yaw:-Math.PI/4},15,17),
      blink:read({yaw:0,expression:{blink:1}},15,17),
      gaze:read({yaw:0,expression:{eyeYaw:1}},15,17),
      raised:read({yaw:0,jointMatrices:[translation(0,0),translation(1,-2),translation(3,-2)]},15,17),
      occluded:read({yaw:0},15,4),
    });
    const extension = gl.getExtension('WEBGL_lose_context');
    function event(name) { return new Promise(resolve=>canvas.addEventListener(name,resolve,{once:true})); }
    const lost = event('webglcontextlost');
    extension.loseContext();
    await lost;
    await new Promise(resolve=>setTimeout(resolve,100));
    const restored = event('webglcontextrestored');
    extension.restoreContext();
    await restored;
    samples.restored=read({yaw:0,jointMatrices:[translation(0,0),translation(1,2),translation(3,2)]},15,17);
  } finally { renderer.dispose(); }

  const silhouetteRow = [40,120,200,255, 40,120,200,255, 0,0,0,0, 0,0,0,0];
  const closingAtlas = await png(4, 4, [silhouetteRow,silhouetteRow,Array(16).fill(0),Array(16).fill(0)].flat());
  const zeroFlow = await png(2, 2, Array.from({length:4}, () => [128,128,128,128]).flat());
  const {eyelidBand, gazeBand, raisedArmBand, surfaceDepthRadius, surfaceDepthBands, ...directionalPaint} = scene.directionalPaint;
  const silhouetteRenderer = await PetModelRenderer.create(canvas, {
    ...scene,
    directionalPaint:{...directionalPaint,sampleCount:4},
    directionalFlow:{textureURL:'flow.png'},
  }, {
    baseURL:'https://fixture.invalid/',
    fetchResource:url => new Response({'/base.png':base, '/atlas.png':closingAtlas, '/flow.png':zeroFlow}[url.pathname]),
  });
  try {
    for (const degrees of [0, 63, 72, 81, 180]) {
      if (!silhouetteRenderer.render({yaw:-degrees*Math.PI/180}) || gl.getError()) throw Error('Flow fixture did not draw');
      const offset = (17*32+15)*4;
      samples['silhouette'+degrees] = Array.from(silhouetteRenderer.readPixels().slice(offset,offset+4));
    }
  } finally { silhouetteRenderer.dispose(); }
  return samples;
}
const report = payload => fetch('/', {method:'POST',body:JSON.stringify(payload)});
inspectDirectionalPaint().then(result=>report({result}), error=>report({error:error.stack}));
`;

test('directional color filters premultiplied paint and preserves auxiliary bytes', {
  skip: !browser && 'Chrome or Edge is needed for the real WebGL test', timeout: 60000,
}, async () => {
  const directory = mkdtempSync(path.join(os.tmpdir(), 'pet-directional-alpha-'));
  const source = path.resolve(__dirname, '../skills/codex-anime-pet/assets/runtime/model-renderer.js');
  const html = `<!doctype html><link rel="icon" href="data:,"><body><script>${readFileSync(source,'utf8')}</script><script>${fixture}</script>`;
  const server = createServer();
  const payload = new Promise(resolve => server.on('request', async (request,response) => {
    if (request.method==='POST') {
      const chunks=[];
      for await (const chunk of request) chunks.push(chunk);
      response.end();
      resolve(JSON.parse(Buffer.concat(chunks).toString()));
    } else response.writeHead(200, {'Content-Type':'text/html'}).end(html);
  }));
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  const chrome = spawn(browser, [
    '--headless=new', '--no-first-run', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
    `--user-data-dir=${directory}`, `http://127.0.0.1:${server.address().port}/`,
  ], {stdio:'ignore', windowsHide:true});
  const exited = once(chrome,'exit');
  try {
    const {result,error} = await Promise.race([
      payload, exited.then(([code])=>({error:`Chromium exited with status ${code}`})),
      delay(45000,{error:'Fixture did not return pixels'},{ref:false}),
    ]);
    assert.ifError(error);
    const expected = {
      registered:[63,79,95,165], inBetween:[75,91,107,165], blink:[40,180,120,165],
      gaze:[220,40,220,165], raised:[71,108,129,165], occluded:[0,0,0,0], restored:[63,79,95,165],
      silhouette0:[40,120,200,255], silhouette63:[40,120,200,36], silhouette72:[40,120,200,8],
      silhouette81:[0,0,0,0], silhouette180:[0,0,0,0],
    };
    for (const [name, rgba] of Object.entries(expected)) {
      assert(result[name].every((value, i) => Math.abs(value - rgba[i]) <= 2), `${name}: ${result[name]} expected ${rgba}`);
    }
  } finally {
    chrome.kill();
    server.close();
    server.closeAllConnections();
    await exited;
    assert.equal(path.dirname(path.resolve(directory)), path.resolve(os.tmpdir()));
    rmSync(directory, {recursive:true,force:true,maxRetries:5,retryDelay:100});
  }
});
