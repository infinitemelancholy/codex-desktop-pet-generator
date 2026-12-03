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
async function inspectFaces() {
  const size = 32;
  async function png(pixels,height=1) {
    const width=pixels.length/(4*height);
    const canvas = new OffscreenCanvas(width,height);
    canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels),width,height),0,0);
    return canvas.convertToBlob();
  }
  const atlas = await png([
    190,40,60,128, 40,190,60,255, 200,80,160,64, 100,140,200,192, 0,0,0,0,
  ]);
  const faintDirection = await png([40,100,20,1, 40,100,20,1]);
  const reverseAtlas = await png([36,137,210,255, 202,76,30,255]);
  function stripes(w,h,axis){
    const pixels=Array.from({length:w*h},(_,i)=>{
      const stripe=axis==='x'?i%w:Math.floor(i/w);
      return Math.floor(stripe/7)%2?[200,30,75,255]:[20,120,220,255];
    }).flat();
    return png(pixels,h);
  }
  const wideReverse=await stripes(257,3,'x');
  const tallReverse=await stripes(3,257,'y');
  const uv = column => [(column + .5)/5,.5];
  const base = {
    imageSize:[8,8], textureSize:[5,1], textureURL:'paint.png', joint_rest:[[0,0,0]],
  };
  const square = [[.5,.5,0],[6.5,.5,0],[6.5,6.5,0],[.5,6.5,0]];
  const shared = {
    ...base, positions:square, uv:square.map(()=>uv(0)),
    triangles:[[0,1,2],[0,2,3]], skin_joints:square.map(()=>[0]), skin_weights:square.map(()=>[1]),
  };

  function pixel(bytes, x, y) { return Array.from(bytes.slice(4*(y*size+x),4*(y*size+x+1))); }
  async function run(scene, packet, points, restore = false) {
    const result = {};
    for (const faceIds of [false,true]) {
      const canvas = Object.assign(document.createElement('canvas'), {width:size,height:size});
      const renderer = await PetModelRenderer.create(canvas, scene, {
        faceIds, baseURL:'https://fixture.invalid/',
        fetchResource:url=>new Response({'/reverse.png':reverseAtlas,
          '/wide-reverse.png':wideReverse,'/tall-reverse.png':tallReverse,'/direction.png':faintDirection}[url.pathname]??atlas),
      });
      const gl = canvas.getContext('webgl2');
      try {
        if (!renderer.render(packet) || gl.getError()) throw Error('Face ID fixture did not draw');
        const bytes = renderer.readPixels();
        if (restore) {
          const notice = event => new Promise(resolve=>canvas.addEventListener(event,resolve,{once:true}));
          const context = gl.getExtension('WEBGL_lose_context'), lost = notice('webglcontextlost');
          context.loseContext();
          await lost;
          await new Promise(resolve=>setTimeout(resolve,100));
          const restored = notice('webglcontextrestored');
          context.restoreContext();
          await restored;
          if (!renderer.render(packet) || gl.getError() ||
            !renderer.readPixels().every((byte,i)=>byte===bytes[i])) throw Error('Separate atlas changed after context restore');
        }
        const read = Object.fromEntries(Object.entries(points).map(([name,[x,y]])=>[name,pixel(bytes,x,y)]));
        const alpha = Array.from(bytes).filter((_,i)=>i%4===3);
        if (faceIds) {
          result.ids = read;
          result.auditVertices = renderer.status().gpuVertices;
          result.alphaMatches = result.alpha.every((value,index)=>value===alpha[index]);
        } else {
          result.paint = read;
          result.normalVertices = renderer.status().gpuVertices;
          result.alpha = alpha;
        }
      } finally {
        renderer.dispose();
        gl.getExtension('WEBGL_lose_context').loseContext();
      }
    }
    delete result.alpha;
    return result;
  }
  const samples = {};
  const sharedPoints = {first:[20,8],second:[8,20],outside:[1,1]};
  samples.shared = await run(shared, {}, sharedPoints);
  const codeTriangles = Array.from({length:65537},()=>[0,0,0]);
  codeTriangles[255]=[0,1,2];
  codeTriangles[65536]=[0,2,3];
  const worldPositions = new Float32Array(square.flatMap(([x,y,z])=>[x-1,y,z]));
  const backFaceUV = codeTriangles.map(()=>[uv(1),uv(1),uv(1)]);
  samples.world = await run({
    ...shared, triangles:codeTriangles, positionMode:'world-stream',
    backFaceUV, backKnownFaces:codeTriangles.map(()=>true),
  }, {worldPositions,yaw:Math.PI}, {first:[9,8],second:[30,20],outside:[1,1]});

  const oldBackUV = shared.triangles.map(face=>face.map(()=>uv(0)));
  const originalBack = {
    ...shared, backFaceUV:oldBackUV, backKnownFaces:[true,false],
    filteredMaterialOwners:[1], vertex_owners:[1,1,1,1], face_owners:[1,1],
    opaqueBackingOwners:[1],
  };
  const independentBack = {
    ...originalBack, backTextureURL:'reverse.png', backTextureSha256:'1'.repeat(64),
    backTextureSize:[2,1], backFaceUV:shared.triangles.map(face=>face.map(()=>[.25,.5])),
    backKnownFaces:[false,false], inferredBackMaterialAvailable:[true,false],
  };
  samples.legacyBackFront = await run(originalBack, {}, sharedPoints);
  samples.reverseAtlasFront = await run(independentBack, {}, sharedPoints);
  const rearPoints = {first:[11,8],second:[23,20],outside:[1,1]};
  samples.legacyBackRear = await run(originalBack, {yaw:Math.PI}, rearPoints);
  samples.reverseAtlasRear = await run(independentBack, {yaw:Math.PI}, rearPoints, true);
  for(const [axis,textureSize,stripeUvs] of [
    ['wide',[257,3],[[.05,.5],[.95,.5],[.95,.5],[.05,.5]]],
    ['tall',[3,257],[[.5,.05],[.5,.05],[.5,.95],[.5,.95]]],
  ]){
    const striped={
      ...independentBack,backTextureURL:('/'+axis+'-reverse.png'),backTextureSize:textureSize,
      backKnownFaces:[true,true],backFaceUV:shared.triangles.map(face=>face.map(index=>stripeUvs[index])),
    };
    const scan=Object.fromEntries(Array.from({length:20},(_,i)=>[i,axis==='wide'?[i+5,11]:[11,i+5]]));
    samples[axis+'ReverseFiltered']=await run(striped,{yaw:Math.PI},scan);
    samples[axis+'ReverseUnfiltered']=await run({...striped,filteredMaterialOwners:[]},{yaw:Math.PI},scan);
  }
  const triangle = [[-.5,-.5],[7.5,-.5],[-.5,7.5]];
  const frontParts = [[-.5,-.5],[3.5,-.5],[-.5,3.5],[3.5,-.5],[7.5,-.5],[3.5,3.5]];
  const positions = [...triangle.map(p=>[...p,0]), ...frontParts.map(p=>[...p,2])];
  const backing = {
    ...base, positions, uv:[...triangle.map(()=>uv(1)),...frontParts.map((_,i)=>uv(i<3?2:3))],
    triangles:[[0,1,2],[3,4,5],[6,7,8]],
    face_owners:[1,2,2], opaqueBackingOwners:[1],
    skin_joints:positions.map(()=>[0]), skin_weights:positions.map(()=>[1]),
  };
  samples.backing = await run(backing, {}, {backWins:[5,5],frontWins:[18,3],outside:[30,30]});
  samples.transparent = await run({...shared,uv:square.map(()=>uv(4))}, {}, {discarded:[20,8]});
  samples.quantized = await run({
    ...shared, uv:square.map(()=>uv(4)),
    directionalPaint:{
      textureURL:'direction.png', tileSize:[1,1],columns:2,sampleCount:2,
      projectionBounds:[0,0,8,8],frontFadeDegrees:[0,90],anchorJoint:null,excludedJoints:[],matte:true,
    },
  }, {yaw:-Math.PI/6}, {faint:[20,8]});
  return {encoding:PetModelRenderer.faceIdEncoding,samples};
}
const report = payload => fetch('/', {method:'POST',body:JSON.stringify(payload)});
inspectFaces().then(result=>report({result}), error=>report({error:error.stack}));
`;

test('the WebGL2 audit preserves coverage and writes the visible RGB24 triangle code', {
  skip: !browser && 'Chrome or Edge is needed for the real WebGL test', timeout:60000,
}, async () => {
  const profile = mkdtempSync(path.join(os.tmpdir(), 'pet-face-id-'));
  const source = path.resolve(__dirname, '../skills/codex-anime-pet/assets/runtime/model-renderer.js');
  const html = `<!doctype html><link rel="icon" href="data:,"><script>${readFileSync(source,'utf8')}</script><script>${fixture}</script>`;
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
    `--user-data-dir=${profile}`, `http://127.0.0.1:${server.address().port}/`,
  ], {stdio:'ignore', windowsHide:true});
  const exited = once(chrome,'exit');
  try {
    const {result,error} = await Promise.race([
      payload, exited.then(([code])=>({error:`Chromium exited with status ${code}`})),
      delay(45000,{error:'Fixture did not return pixels'},{ref:false}),
    ]);
    assert.ifError(error);
    assert.equal(result.encoding,'rgb24-le-plus-one');
    const {shared,world,backing,transparent,quantized}=result.samples;
    for (const sample of Object.values(result.samples)) assert(sample.alphaMatches);
    assert.deepEqual(shared.ids, {first:[1,0,0,128],second:[2,0,0,128],outside:[0,0,0,0]});
    const {legacyBackFront,reverseAtlasFront,legacyBackRear,reverseAtlasRear}=result.samples;
    assert.deepEqual(reverseAtlasFront,legacyBackFront);
    assert.deepEqual(reverseAtlasRear.paint.first,[36,137,210,255]);
    assert.deepEqual(reverseAtlasRear.ids.first,[1,0,0,255]);
    assert.deepEqual(reverseAtlasRear.paint.second,legacyBackRear.paint.second);
    assert.deepEqual(reverseAtlasRear.ids.second,legacyBackRear.ids.second);
    assert.notDeepEqual(reverseAtlasRear.paint.first,legacyBackRear.paint.first);
    for(const axis of ['wide','tall']){
      assert.notDeepEqual(result.samples[axis+'ReverseFiltered'].paint,result.samples[axis+'ReverseUnfiltered'].paint);
      assert.deepEqual(result.samples[axis+'ReverseFiltered'].ids,result.samples[axis+'ReverseUnfiltered'].ids);
    }
    assert.equal(shared.normalVertices,4);
    assert.equal(shared.auditVertices,6);
    assert.deepEqual(world.ids, {first:[0,1,0,255],second:[1,0,1,255],outside:[0,0,0,0]});
    assert.equal(world.normalVertices,4);
    assert.equal(world.auditVertices,196611);
    assert.deepEqual(backing.ids, {backWins:[1,0,0,255],frontWins:[3,0,0,255],outside:[0,0,0,0]});
    assert.deepEqual(transparent.ids.discarded,[0,0,0,0]);
    assert.deepEqual(quantized.ids.faint,[0,0,0,0]);
  } finally {
    chrome.kill();
    server.close();
    server.closeAllConnections();
    await exited;
    assert.equal(path.dirname(path.resolve(profile)), path.resolve(os.tmpdir()));
    rmSync(profile, {recursive:true,force:true,maxRetries:5,retryDelay:100});
  }
});
