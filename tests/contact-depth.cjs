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

const browser = [process.env.PET_GL_BROWSER, ...[
  process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA,
].filter(Boolean).flatMap(root => [
  path.join(root, 'Google/Chrome/Application/chrome.exe'),
  path.join(root, 'Microsoft/Edge/Application/msedge.exe'),
])].find(file => file && existsSync(file));

const fixture = String.raw`
async function inspectContactDepth() {
  const width = 96, height = 64;
  const palette = [
    [60,155,230,255], [230,90,51,255], [220,160,49,255],
    [71,218,180,255], [0,0,0,0], [137,81,204,255],
  ];
  const atlas = new OffscreenCanvas(palette.length, 1);
  atlas.getContext('2d').putImageData(new ImageData(
    new Uint8ClampedArray(palette.flat()), palette.length, 1), 0, 0);
  const paint = await atlas.convertToBlob();
  const scene = {
    positions:[], uv:[], triangles:[], known_faces:[], backKnownFaces:[], backFaceUV:[],
    face_owners:[], skin_joints:[], skin_weights:[], imageSize:[width,height],
    textureSize:[palette.length,1], textureURL:'paint.png',
    joint_rest:[[0,0,0],[0,0,0],[0,0,0]],
  };
  function quad([left,top,right,bottom], depth, ink, owner, joint = 0, backInk = ink) {
    const vertex = scene.positions.length;
    const uv = column => [(column+.5)/palette.length,.5];
    for (const [x,y] of [[left,top],[right,top],[right,bottom],[left,bottom]]) {
      scene.positions.push([x,y,depth]);
      scene.uv.push(uv(ink));
      scene.skin_joints.push([joint]);
      scene.skin_weights.push([1]);
    }
    const firstFace = scene.triangles.length;
    for (const triangle of [[vertex,vertex+1,vertex+2],[vertex,vertex+2,vertex+3]]) {
      scene.triangles.push(ink === backInk ? triangle : triangle.reverse());
      scene.known_faces.push(true);
      scene.backKnownFaces.push(true);
      scene.backFaceUV.push(Array.from({length:3},()=>uv(backInk)));
      scene.face_owners.push(owner);
    }
    return [firstFace,firstFace+1];
  }
  const leftHair = quad([8,8,26,45], 2, 0, 1);
  const opening = quad([26,8,34,45], 2, 4, 1);
  const rightHair = quad([48,8,68,45], 2, 0, 1);
  const reversedHair = quad([75,8,92,36], 2, 0, 1, 0, 5);
  const foldedSleeveHair = quad([36,8,46,18], 2, 0, 1);
  const sleeveEdgeHair = quad([36,37,46,45], 2, 0, 1);
  quad([7,51,70,60], 0, 3, 2);
  const baseEnd = scene.triangles.length;
  const leftSleeve = quad([12,36,33,50], 0, 3, 3, 1);
  // The forced draw ends on the rear fold. The front fold still occludes hair.
  quad([36,8,46,18], 7, 5, 3, 1);
  quad([36,8,46,18], 0, 3, 3, 1);
  // This near sleeve face intersects one pixel corner but misses its center.
  quad([40.22,39.16,40.82,39.84], 7, 5, 3, 1);
  quad([36,37,46,45], 0, 3, 3, 1);
  const leftPalm = quad([12,14,33,36], 0, 1, 3, 1);
  const rightSleeve = quad([51,36,69,50], 0, 3, 4, 2);
  const rightPalm = quad([51,14,67,36], 0, 2, 4, 2);
  quad([76,14,90,34], 0, 2, 4, 2);
  const reserved = [baseEnd,baseEnd];
  const legacy = {
    ...scene, frontOnlyFacesFrom:baseEnd,
    frontContactFaces:{base:[0,baseEnd],originalLeft:reserved,originalRight:reserved,underlay:reserved,
      replacementLeft:[leftSleeve[0],rightSleeve[0]],replacementRight:[rightSleeve[0],scene.triangles.length]},
    frontContactPalmFrom:{left:leftPalm[0],right:rightPalm[0]},
    frontActionHiddenFaces:{'motion.hide-left':leftHair},
  };
  const registered = {
    ...legacy, frontContactDepthFaces:[
      ...leftHair,...opening,...rightHair,...reversedHair,...foldedSleeveHair,...sleeveEdgeHair,
    ],
  };
  const useHands = {useLeftHand:1,useRightHand:1};
  const foreground = {...useHands,foregroundLeftHand:1,foregroundRightHand:1,foregroundLeftSleeve:1,foregroundRightSleeve:1};
  const translateZ = z => [1,0,0,0,0,1,0,0,0,0,1,0,0,0,z,1];
  const pose = (left,right,expression=foreground,actionId='motion.contact') => ({
    actionId, expression, yaw:0, jointMatrices:[translateZ(0),translateZ(left),translateZ(right)],
  });
  const leftBehind = pose(-2,5);
  const rightBehind = pose(5,-2);
  const points = {
    left:[17,25], right:[56,25], leftSleeve:[17,41], rightSleeve:[57,41],
    opening:[29,25], gap:[41,30], reverse:[82,24], body:[37,55],
    foldedSleeve:[41,12], sleeveEdge:[40,39], besideSleeveEdge:[42,39],
  };
  const fetchResource = () => new Response(paint);
  const equal = (a,b) => a.every((value,index)=>value===b[index]);
  const results = {};
  for (const [key,input] of Object.entries({legacy,registered,ordinary:scene})) {
    const canvas = Object.assign(document.createElement('canvas'),{width,height});
    const gl = canvas.getContext('webgl2',{
      alpha:true,premultipliedAlpha:false,antialias:false,preserveDrawingBuffer:true,stencil:true,
    });
    const live = new Set();
    const create = gl.createBuffer.bind(gl), remove = gl.deleteBuffer.bind(gl);
    gl.createBuffer = () => {const buffer=create();live.add(buffer);return buffer;};
    gl.deleteBuffer = buffer => {live.delete(buffer);remove(buffer);};
    const renderer = await PetModelRenderer.create(canvas,input,{baseURL:location.href,fetchResource});
    function pixels(packet) {
      if (!renderer.render(packet) || gl.getError()) throw Error('Contact depth fixture did not draw');
      return renderer.readPixels();
    }
    const sample = bytes => Object.fromEntries(Object.entries(points).map(([label,[x,y]])=>{
      const offset=4*(y*width+x);
      return [label,Array.from(bytes.slice(offset,offset+4))];
    }));
    try {
      const first = pixels(leftBehind);
      results[key] = {
        leftBehind:sample(first), rightBehind:sample(pixels(rightBehind)),
        physical:sample(pixels(pose(-2,5,useHands))),
        hidden:sample(pixels(pose(-2,5,foreground,'motion.hide-left'))),
      };
      results[key].side=Array.from(pixels({...leftBehind,yaw:Math.PI/4}));
      if (key === 'registered') {
        const lostContext = gl.getExtension('WEBGL_lose_context');
        const event = name => new Promise(resolve=>canvas.addEventListener(name,resolve,{once:true}));
        const lost=event('webglcontextlost');
        lostContext.loseContext();
        await lost;
        live.clear();
        results.lostSkipsDrawing=!renderer.render(leftBehind);
        await new Promise(resolve=>setTimeout(resolve,100));
        const restored=event('webglcontextrestored');
        lostContext.restoreContext();
        await restored;
        results.restored=equal(first,pixels(leftBehind));
      }
    } finally {
      renderer.dispose();
      results[key].released=live.size===0;
      gl.getExtension('WEBGL_lose_context').loseContext();
    }
  }
  results.sideMatches=equal(results.legacy.side,results.registered.side);
  for (const key of ['legacy','registered','ordinary']) delete results[key].side;
  return results;
}

const report = body => fetch('/',{method:'POST',body:JSON.stringify(body)});
inspectContactDepth().then(data=>report({data}),error=>report({error:error.stack}));
`;

test('WebGL front contact respects registered surface depth without replacing the ordinary path', {
  skip: !browser && 'Chrome or Edge is required', timeout: 60000,
}, async t => {
  const profile = mkdtempSync(path.join(os.tmpdir(), 'pet-contact-depth-'));
  const source = path.resolve(__dirname, '../skills/codex-anime-pet/assets/runtime/model-renderer.js');
  const html = `<!doctype html><link rel="icon" href="data:,"><script>${readFileSync(source,'utf8')}</script><script>${fixture}</script>`;
  const server = createServer();
  const payload = new Promise(resolve=>server.on('request',async(request,response)=>{
    if (request.method === 'POST') {
      const chunks=[];
      for await (const chunk of request) chunks.push(chunk);
      response.end();
      resolve(JSON.parse(Buffer.concat(chunks).toString()));
    } else response.writeHead(200,{'Content-Type':'text/html'}).end(html);
  }));
  server.listen(0,'127.0.0.1');
  await once(server,'listening');
  const chrome = spawn(browser,[
    '--headless=new','--no-first-run','--use-angle=swiftshader','--enable-unsafe-swiftshader',
    `--user-data-dir=${profile}`,`http://127.0.0.1:${server.address().port}/`,
  ],{stdio:'ignore',windowsHide:true});
  const exited = once(chrome,'exit');
  try {
    const {data,error} = await Promise.race([
      payload, exited.then(([code])=>({error:`Chromium exited with status ${code}`})),
      delay(45000,{error:'Contact fixture did not yield a WebGL result'},{ref:false}),
    ]);
    assert.ifError(error);
    const {legacy,registered,ordinary} = data;
    const hair=[60,155,230,255], left=[230,90,51,255], right=[220,160,49,255];
    const sleeve=[71,218,180,255], transparent=[0,0,0,0], reverse=[137,81,204,255];
    await t.test('both forced hands can win on one side and lose on the other',()=>{
      assert.deepEqual([legacy.leftBehind.left,legacy.leftBehind.right],[left,right]);
      assert.deepEqual([legacy.rightBehind.left,legacy.rightBehind.right],[left,right]);
      assert.deepEqual([registered.leftBehind.left,registered.leftBehind.right],[hair,right]);
      assert.deepEqual([registered.rightBehind.left,registered.rightBehind.right],[left,hair]);
      assert.deepEqual([registered.leftBehind.leftSleeve,registered.leftBehind.rightSleeve],[hair,sleeve]);
      assert.deepEqual([registered.rightBehind.leftSleeve,registered.rightBehind.rightSleeve],[sleeve,hair]);
    });
    await t.test('hidden faces, the reverse side, and genuine alpha do not become foreground evidence',()=>{
      assert.deepEqual(registered.hidden.left,left);
      assert.deepEqual(registered.rightBehind.reverse,right);
      assert.deepEqual(ordinary.rightBehind.reverse,reverse);
      assert.deepEqual(registered.leftBehind.opening,left);
      assert.deepEqual(registered.leftBehind.gap,transparent);
      assert.deepEqual(registered.leftBehind.body,sleeve);
    });
    await t.test('front of the same folded sleeve protects its forced color',()=>{
      assert.deepEqual(legacy.leftBehind.foldedSleeve,sleeve);
      assert.deepEqual(registered.physical.foldedSleeve,reverse);
      assert.deepEqual(registered.leftBehind.foldedSleeve,sleeve);
    });
    await t.test('a nearer sleeve at a pixel corner blocks isolated hair without blocking adjacent hair',()=>{
      assert.deepEqual(legacy.leftBehind.sleeveEdge,sleeve);
      assert.deepEqual(registered.physical.sleeveEdge,hair);
      assert.deepEqual(registered.leftBehind.sleeveEdge,sleeve);
      assert.deepEqual(registered.leftBehind.besideSleeveEdge,hair);
    });
    await t.test('ordinary and oblique rendering, context restoration, and buffers stay valid',()=>{
      assert.deepEqual(registered.physical,legacy.physical);
      assert.deepEqual(registered.physical,ordinary.physical);
      assert.equal(data.sideMatches,true);
      assert.equal(data.lostSkipsDrawing,true);
      assert.equal(data.restored,true);
      for (const draw of [legacy,registered,ordinary]) assert.equal(draw.released,true);
    });
  } finally {
    chrome.kill();
    server.close();
    server.closeAllConnections();
    await exited;
    assert.equal(path.dirname(path.resolve(profile)),path.resolve(os.tmpdir()));
    rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:100});
  }
});
