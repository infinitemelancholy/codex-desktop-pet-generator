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
async function inspect() {
 const digest = async blob => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',await blob.arrayBuffer())),n=>n.toString(16).padStart(2,'0')).join('');
 async function png(pixels) {
  const canvas=new OffscreenCanvas(pixels.length/4,1);
  canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels),pixels.length/4,1),0,0);
  return canvas.convertToBlob();
 }
 const paint=await png([255,0,255,255, 255,0,255,255, 255,0,255,0]);
 const frontMask=await png([0,255,0,255, 255,0,0,255, 255,0,0,255]);
 const reverse=await png([20,180,100,255]);
 const direction=await png([0,100,180,255,0,100,180,255]);
 const reverseMask=await png([0,255,0,255]);
 const evidence=async (url,blob)=>({textureURL:url,textureSha256:await digest(blob)});
 const front=await evidence('front-mask.png',frontMask), back=await evidence('back-mask.png',reverseMask);
 const atlas=({known=255,unknown=255}={})=>png([255,0,255,known,255,0,255,unknown]);
 const square=[[.5,.5,0],[6.5,.5,0],[6.5,6.5,0],[.5,6.5,0]];
 const old={positions:square,triangles:[[0,1,2],[0,2,3]], imageSize:[8,8],textureSize:[3,1],
  textureURL:'paint.png',joint_rest:[[0,0,0]],uv:square.map(()=>[1/6,.5]),face_owners:[1,1],
  skin_joints:square.map(()=>[0]),skin_weights:square.map(()=>[1])};
 async function draw(scene,packet,options={}) {
  const canvas=Object.assign(document.createElement('canvas'),{width:32,height:32});
  const renderer=await PetModelRenderer.create(canvas,scene,{...options,baseURL:'https://fixture.invalid/',
   fetchResource:url=>new Response({'/front-mask.png':frontMask,'/back-mask.png':reverseMask,'/reverse.png':reverse,'/direction.png':direction}[url.pathname]??paint)});
  const gl=canvas.getContext('webgl2');
  try{
   if(!renderer.render(packet)||gl.getError())throw Error('WebGL audit draw failed');
   const pixels=renderer.readPixels();
   return Array.from(pixels);
  }finally{renderer.dispose();gl.getExtension('WEBGL_lose_context').loseContext();}
 }
 const read = (bytes,x,y) => bytes.slice(4*(32*y+x),4*(32*y+x)+4);
 async function test(scene,packet,x=20,y=8){
  const color=await draw(scene,packet);
  const coded=await draw(scene,packet,{materialIds:true});
  const ids=await draw(scene,packet,{faceIds:true});
  const sample=read(coded,x,y);
  return {paint:read(color,x,y),id:read(ids,x,y),code:sample,coverageSame:color.every((v,i)=>i%4!==3||v===coded[i])};
 }
 const unknown={...old,uv:square.map(()=>[.5,.5]),materialEvidence:{front}};
 const transparent={...old,uv:square.map(()=>[5/6,.5]),materialEvidence:{front}};
 const reverseUV=old.triangles.map(tri=>tri.map(()=>[.5,.5]));
 const hasReverse={...old,backFaceUV:reverseUV,backKnownFaces:[true,false],backTextureURL:'reverse.png',backTextureSha256:await digest(reverse),backTextureSize:[1,1],materialEvidence:{front,back}};
 const lining={...old,inferredCoverageFaces:{range:[1,2],liningRange:[1,2],fadeDegrees:[0,90],compositeBehind:true},
  directionalPaint:{textureURL:'direction.png', tileSize:[1,1],columns:2,sampleCount:2,
    projectionBounds:[0,0,8,8],frontFadeDegrees:[0,90],anchorJoint:null,excludedJoints:[],matte:true},
  materialEvidence:{front}};
 return {
  available:await test({...old,materialEvidence:{front}},{}),
  legitimateLegacy:await test(old,{}),
  unknown:await test(unknown,{}),
  transparent:await test(transparent,{}),
  rearUnbound:await test(old,{yaw:Math.PI},11,8),
  rearNew:await test(hasReverse,{yaw:Math.PI},11,8),
  rearUnboundInNew:await test(hasReverse,{yaw:Math.PI},23,20),
  lining:await test(lining,{},8,20)
 };
}
const report=payload=>fetch('/',{method:'POST',body:JSON.stringify(payload)});
inspect().then(result=>report({result}),error=>report({error:error.stack}));
`;

test('the WebGL2 material audit uses provenance and preserves rendered coverage', {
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
    '--headless=new', '--no-first-run', '--disable-http-cache', '--disable-background-networking',
    `--user-data-dir=${profile}`, `http://127.0.0.1:${server.address().port}/`,
  ], {stdio:'ignore', windowsHide:true});
  const exited = once(chrome,'exit');
  try {
    const {result,error} = await Promise.race([
      payload, exited.then(([code])=>({error:`Chromium exited with status ${code}`})),
      delay(45000,{error:'Fixture did not return pixels'},{ref:false}),
    ]);
    assert.ifError(error);
    const pairs=Object.entries(result);
    for(const [key,sample] of pairs)assert(sample.coverageSame,key);
    const flag=(sample)=>sample.code[2]>>5;
    const back=(sample)=>Boolean(sample.code[2]&16);
    assert.deepEqual(result.available.paint,[255,0,255,255]);
    assert.deepEqual(result.unknown.paint,result.available.paint);
    assert.equal(flag(result.available),3);
    assert.equal(flag(result.unknown),2);
    assert.equal(flag(result.legitimateLegacy),0);
    assert.deepEqual(result.transparent.code,[0,0,0,0]);
    assert(back(result.rearUnbound));
    assert.equal(flag(result.rearUnbound),1);
    assert.deepEqual(result.rearNew.paint,[20,180,100,255]);
    assert(back(result.rearNew));
    assert.equal(flag(result.rearNew),3);
    assert.equal(flag(result.rearUnboundInNew),1);
    assert.equal(flag(result.lining),4);
  } finally {
    chrome.kill();
    server.close();
    server.closeAllConnections();
    await exited;
    assert.equal(path.dirname(path.resolve(profile)), path.resolve(os.tmpdir()));
    rmSync(profile, {recursive:true,force:true,maxRetries:15,retryDelay:200});
  }
});
