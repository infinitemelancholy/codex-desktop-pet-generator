'use strict';

const {spawn} = require('node:child_process');
const {once} = require('node:events');
const {existsSync, mkdtempSync, readFileSync, rmSync} = require('node:fs');
const {createServer} = require('node:http');
const path = require('node:path');
const os = require('node:os');
const assert = require('node:assert/strict');
const test = require('node:test');
const {setTimeout: delay} = require('node:timers/promises');

const executable = [process.env.PET_GL_BROWSER, ...[process.env.ProgramFiles,process.env['ProgramFiles(x86)'],process.env.LOCALAPPDATA]
  .filter(Boolean).flatMap(root=>['Google/Chrome/Application/chrome.exe','Microsoft/Edge/Application/msedge.exe']
    .map(file=>path.join(root,file)))].find(file=>file&&existsSync(file));

const fixture = String.raw`
async function verify() {
  const w=96,h=144;
  const scene={positions:[],uv:[],triangles:[],face_owners:[],known_faces:[],skin_joints:[],skin_weights:[],
    imageSize:[w,h],textureSize:[3,1],textureURL:'paint.png',joint_rest:[[0,0,0],[0,0,0]],
    directionalPaint:{textureURL:'direction.png',tileSize:[w,h],columns:2,sampleCount:2,
      projectionBounds:[0,0,w,h],frontFadeDegrees:[0,1],anchorJoint:null,excludedJoints:[1],matte:true}};
  function quad([x,y,right,bottom],owner,ink=0,joint=0,z=0) {
    const i=scene.positions.length;
    scene.positions.push([x,y,z],[right,y,z],[right,bottom,z],[x,bottom,z]);
    scene.triangles.push([i,i+1,i+2],[i,i+2,i+3]);
    scene.face_owners.push(owner,owner);scene.known_faces.push(true,true);
    for(let n=0;n<4;n++){
      scene.uv.push([(ink+.5)/3,.5]);scene.skin_joints.push([joint]);scene.skin_weights.push([1]);
    }
  }
  quad([31,8,66,43],1);quad([29,47,67,84],2);
  quad([15,49,26,83],2);quad([70,49,82,83],2);
  quad([31,83,43,130],6);quad([53,83,65,130],7);
  quad([30,127,44,134],6);quad([52,127,66,134],7);
  quad([46,4,51,8],1,1,1,.5); // Authored transparent antenna.
  quad([34,92,39,103],7,1,1,-8); // A farther rejected fragment under the front leg.
  quad([34,108,39,116],6,2,1,-8); // Real opaque color behind another rejected leg fragment.
  const paint=new OffscreenCanvas(3,1);
  paint.getContext('2d').putImageData(new ImageData(Uint8ClampedArray.from([
    49,119,171,255,0,0,0,0,229,166,40,255]),3,1),0,0);
  const atlas=new OffscreenCanvas(w*2,h),drawing=atlas.getContext('2d');
  drawing.fillStyle='rgb(49,119,171)';drawing.fillRect(0,0,w*2,h);
  for(const x of [0,w]){drawing.clearRect(32+x,93,9,8);drawing.clearRect(33+x,106,8,13);}
  const blobs={'/paint.png':await paint.convertToBlob(),'/direction.png':await atlas.convertToBlob()};
  const options={baseURL:location.href,fetchResource:url=>new Response(blobs[url.pathname])};
  const contexts=await Promise.all([0,1,2].map(coverageWitness=>{
    const canvas=Object.assign(document.createElement('canvas'),{width:w*2,height:h*2});
    return PetModelRenderer.create(canvas,scene,{...options,coverageWitness});
  }));
  try {
    return [0,2].map(dx=>{
      const packet={yaw:Math.PI/90,rootMatrix:[1,0,0,0,0,1,0,0,0,0,1,0,dx,0,0,1]};
      const pixels=contexts.map(renderer=>{
        if(!renderer.render(packet))throw Error('Failed to draw transparency control');
        return renderer.readPixels();
      });
      const read=(x,y)=>{
        const start=4*((2*y+1)*w*2+2*x+2+2*dx);
        return pixels.map(buffer=>Array.from(buffer.slice(start,start+4)));
      };
      return {hole:read(36,96),gap:read(48,98),covered:read(36,112),authored:read(48,6)};
    });
  } finally {contexts.forEach(renderer=>renderer.dispose());}
}

async function verifyRegisteredSurfaceAlpha() {
  const w=120,h=120;
  const positions=[],uv=[],triangles=[],skin_joints=[],skin_weights=[],face_owners=[],known_faces=[];
  function quad(left,right,bottom,joint,owner,known) {
    const first=positions.length;
    for(const [x,y] of [[left,32],[right,32],[right,bottom],[left,bottom]]){
      positions.push([x,y,0]);uv.push([(x+.5)/w,(y+.5)/h]);
      skin_joints.push([joint]);skin_weights.push([1]);
    }
    triangles.push([first,first+1,first+2],[first,first+2,first+3]);
    face_owners.push(owner,owner);known_faces.push(known,known);
  }
  quad(28,48,92,0,0,true);
  quad(67,87,92,1,2,true);
  quad(92,108,68,1,3,false);

  async function makePaint(width,pixel) {
    const canvas=new OffscreenCanvas(width,h),context=canvas.getContext('2d');
    const image=context.createImageData(width,h);
    for(let y=0;y<h;y++)for(let x=0;x<width;x++)image.data.set(pixel(x%w,y),4*(y*width+x));
    context.putImageData(image,0,0);
    return canvas.convertToBlob();
  }
  const within=(x,y,left,top,right,bottom)=>x>=left&&x<right&&y>=top&&y<bottom;
  function material(x,y) {
    const boot=within(x,y,28,32,48,92)||within(x,y,67,32,87,92)||within(x,y,92,32,108,68);
    const strapOpening=within(x,y,72,47,79,54)||(x===38&&y===79);
    const lace=within(x,y,68,60,85,65)||within(x,y,68,68,85,73);
    return [42,129,160,!boot||strapOpening?0:lace?96:255];
  }
  const blobs={
    '/paint.png':await makePaint(w,material),
    '/direction.png':await makePaint(2*w,(x,y)=>{
      const texel=material(x,y);
      if(within(x,y,32,42,44,54)||within(x,y,68,68,85,73)||within(x,y,95,41,104,54))texel[3]=0;
      if(within(x,y,32,55,44,61))texel[3]=96;
      if(x===38&&y===75||x===28&&y===75)texel[3]=0;
      return texel;
    }),
    '/cutout.png':await makePaint(2*w,(x,y)=>[within(x,y,72,78,80,84)?255:0,0,0,255]),
  };
  const base={positions,uv,triangles,skin_joints,skin_weights,face_owners,known_faces,
    opaqueBackingOwners:[0],
    inferredMaterialAvailable:[false,false,false,false,true,true],
    imageSize:[w,h],textureSize:[w,h],textureURL:'paint.png',joint_rest:[[0,0,0],[0,0,0]],
    directionalCutout:{textureURL:'cutout.png',owners:[2],top:0,height:h,threshold:.5}};
  const directionalPaint={textureURL:'direction.png',tileSize:[w,h],columns:2,sampleCount:2,
    projectionBounds:[0,0,w,h],frontFadeDegrees:null,anchorJoint:null,excludedJoints:[],matte:true};
  const options={baseURL:location.href,fetchResource:url=>new Response(blobs[url.pathname])};
  const translation=(x,y)=>[1,0,0,0,0,1,0,0,0,0,1,0,x,y,0,1];
  const poses={
    rest:{packet:{},points:{repair:[36,45]}},
    rigid:{packet:{rootMatrix:translation(4,3)},points:{repair:[40,48]}},
    belowHalfTexel:{packet:{rootMatrix:translation(0,0),jointMatrices:[translation(.25,0),translation(0,0)]},
      points:{repair:[39,48]}},
    diagonalInsideFootprint:{packet:{rootMatrix:translation(0,0),jointMatrices:[translation(.4,.4),translation(0,0)]},
      points:{repair:[39,48]}},
    depthOnly:{packet:{rootMatrix:translation(0,0),jointMatrices:[translation(0,0).map((v,i)=>i===14?.75:v),translation(0,0)]},
      points:{repair:[39,48]}},
    aboveHalfTexel:{packet:{rootMatrix:translation(0,0),jointMatrices:[translation(.75,0),translation(0,0)]},
      points:{repair:[39,48],projectedCoverage:[39,57]}},
    stationaryHole:{packet:{yaw:1e-5,rootMatrix:translation(0,0),
      jointMatrices:[translation(0,0),translation(0,0)]},points:{small:[38,75]}},
    movingHole:{packet:{yaw:1e-5,rootMatrix:translation(0,-.25),
      jointMatrices:[translation(0,.25),translation(0,0)]},points:{
      small:[38,75],authored:[38,79],exterior:[28,75],larger:[38,48],legGap:[57,68],
    }},
    skinned:{packet:{yaw:0,rootMatrix:translation(0,0),jointMatrices:[translation(4,3),translation(-4,3)]},points:{
      repair:[40,48],strapOpening:[71,52],lace:[71,64],missingLace:[71,73],
      legGap:[57,68],explicitCutout:[71,83],weakMaterial:[96,48],opaqueBoot:[72,77],
    }},
  };
  function drawCheck(renderer,packet){
    if(!renderer.render(packet))throw Error('Failed to draw registered alpha control');
    return renderer.readPixels();
  }
  const result={};
  for(const registered of [false,true]){
    const scene={...base,directionalPaint:{...directionalPaint,registeredSurfaceAlpha:registered}};
    const contexts=[],canvases=[];
    try {
      for(const pass of [{},{faceIds:true},{coverageWitness:1},{coverageWitness:2}]){
        const canvas=Object.assign(document.createElement('canvas'),{width:w,height:h});
        canvases.push(canvas);
        contexts.push(await PetModelRenderer.create(canvas,scene,{...options,...pass}));
      }
      result[registered?'registered':'projected']=Object.fromEntries(Object.entries(poses).map(([name,{packet,points}])=>{
        const pixels=contexts.map(renderer=>drawCheck(renderer,packet));
        const out=Object.fromEntries(Object.entries(points).map(([key,[x,y]])=>{
          const start=4*(y*w+x);
          return [key,pixels.map(buffer=>Array.from(buffer.slice(start,start+4)))];
        }));
        out.alphaMatches=pixels[0].every((value,index)=>index%4!==3||value===pixels[1][index]);
        out.rejectionMatches=pixels[2].every((value,index)=>index%4!==3||value===pixels[3][index]);
        return [name,out];
      }));
      if(registered){
        const packet=poses.movingHole.packet;
        const canvas=canvases[0],renderer=contexts[0],gl=canvas.getContext('webgl2');
        const before=drawCheck(renderer,packet);
        const notice=event=>new Promise(resolve=>canvas.addEventListener(event,resolve,{once:true}));
        const loss=gl.getExtension('WEBGL_lose_context');
        const lost=notice('webglcontextlost');
        loss.loseContext();
        await lost;
        await new Promise(resolve=>setTimeout(resolve,100));
        const restored=notice('webglcontextrestored');
        loss.restoreContext();
        await restored;
        result.recreated=drawCheck(renderer,packet).every((byte,i)=>byte===before[i])&&gl.getError()===0;

        const constrained=Object.assign(document.createElement('canvas'),{width:w,height:h});
        const constrainedGL=constrained.getContext('webgl2',{alpha:true,premultipliedAlpha:false,
          antialias:false,preserveDrawingBuffer:true,stencil:true});
        const limit=constrainedGL.getParameter.bind(constrainedGL);
        const baselineCanvas=Object.assign(document.createElement('canvas'),{width:w,height:h});
        const projected=await PetModelRenderer.create(baselineCanvas,{...base,directionalPaint},options);
        const expected=drawCheck(projected,packet);
        projected.dispose();
        result.limits=[];
        for(const parameter of [constrainedGL.MAX_TEXTURE_IMAGE_UNITS,constrainedGL.MAX_COMBINED_TEXTURE_IMAGE_UNITS]){
          constrainedGL.getParameter=name=>name===parameter?1:limit(name);
          const fallback=await PetModelRenderer.create(constrained,scene,options);
          try {
            result.limits.push(drawCheck(fallback,packet).every((byte,i)=>byte===expected[i])&&constrainedGL.getError()===0);
          }finally{fallback.dispose();}
        }
      }
    } finally {contexts.forEach(renderer=>renderer.dispose());}
  }
  return result;
}

(async()=>({diagnostics:await verify(),registered:await verifyRegisteredSurfaceAlpha()}))()
  .then(data=>fetch('/',{method:'POST',body:JSON.stringify({data})}),
        error=>fetch('/',{method:'POST',body:JSON.stringify({error:error.stack})}));
`;

test('WebGL transparency and registered surface alpha',
  {skip: !executable && 'Chrome or Edge is required',timeout:60000},async t=>{
  const script=path.resolve(__dirname,'../skills/codex-anime-pet/assets/runtime/model-renderer.js');
  const html='<!doctype html><link rel="icon" href="data:,"><script>'+readFileSync(script,'utf8')+'</script><script>'+fixture+'</script>';
  const profile=mkdtempSync(path.join(os.tmpdir(),'pet-transparent-audit-'));
  const server=createServer();
  const message=new Promise(resolve=>server.on('request',async(request,response)=>{
    if(request.method==='POST'){
      const buffers=[];for await(const chunk of request)buffers.push(chunk);
      response.end();resolve(JSON.parse(Buffer.concat(buffers).toString()));
    }else response.writeHead(200,{'Content-Type':'text/html'}).end(html);
  }));
  server.listen(0,'127.0.0.1');await once(server,'listening');
  const browser=spawn(executable,['--headless=new','--no-first-run','--disable-background-networking',
    '--use-angle=swiftshader','--enable-unsafe-swiftshader',`--user-data-dir=${profile}`,
    `http://127.0.0.1:${server.address().port}/`],{stdio:'ignore',windowsHide:true});
  const exited=once(browser,'exit');
  try {
    const {data,error}=await Promise.race([message,exited.then(([code])=>({error:`Browser exited ${code}`})),
      delay(45000,{error:'No WebGL coverage result'},{ref:false})]);
    assert.ifError(error);
    await t.test('The witness separates source transparency, projected holes, covered fragments, and gaps',()=>{
      assert.equal(data.diagnostics.length,2);
      for(const {hole,gap,covered,authored} of data.diagnostics){
        assert.deepEqual(hole[0],[0,0,0,0]);
        assert.deepEqual(hole[1],[9,0,0,164]);
        assert.equal(hole[2][3],164);
        assert.notEqual(hole[2].slice(0,3).join(),hole[1].slice(0,3).join());
        assert.deepEqual(gap,Array.from({length:3},()=>[0,0,0,0]));
        assert.deepEqual(covered[0],[229,166,40,255]);
        assert.equal(covered[1][3],164);
        assert.deepEqual(authored[0],[0,0,0,0]);
        assert.equal(authored[1][3],21);
      }
    });
    await t.test('Only skinned, registered, opaque surfaces recover coverage',()=>{
      const {projected,registered}=data.registered;
      const transparent=[0,0,0,0];
      for(const result of [projected,registered]){
        for(const pose of Object.values(result)){
          assert.equal(pose.alphaMatches,true);
          assert.equal(pose.rejectionMatches,true);
        }
        for(const pose of ['rest','rigid','belowHalfTexel','diagonalInsideFootprint','depthOnly']){
          const [paint,id,witness,depth]=result[pose].repair;
          assert.deepEqual(paint,transparent);
          assert.deepEqual(id,transparent);
          assert.deepEqual(witness,[1,0,0,164]);
          assert.equal(depth[3],164);
        }
      }
      assert.deepEqual(registered.aboveHalfTexel.repair,[[42,129,160,255],[1,0,0,255],transparent,transparent]);
      assert.deepEqual(projected.aboveHalfTexel.repair.slice(0,3),[transparent,transparent,[1,0,0,164]]);
      assert.equal(projected.aboveHalfTexel.repair[3][3],164);
      assert.deepEqual(registered.aboveHalfTexel.projectedCoverage,projected.aboveHalfTexel.projectedCoverage);
      assert.equal(registered.aboveHalfTexel.projectedCoverage[0][3],96);

      const [paint,id,witness,depth]=registered.skinned.repair;
      assert.deepEqual(projected.skinned.repair.slice(0,3),[transparent,transparent,[1,0,0,164]]);
      assert.equal(projected.skinned.repair[3][3],164);
      assert.deepEqual(paint,[42,129,160,255]);
      assert.deepEqual(id,[1,0,0,255]);
      assert.deepEqual(witness,transparent);
      assert.deepEqual(depth,transparent);

      const rejectedCases={strapOpening:20,missingLace:132,explicitCutout:166,weakMaterial:164};
      for(const [point,evidence] of Object.entries(rejectedCases)){
        assert.deepEqual(registered.skinned[point],projected.skinned[point]);
        const [paint,id,witness,depth]=registered.skinned[point];
        assert.deepEqual(paint,transparent);
        assert.deepEqual(id,transparent);
        assert.equal(witness[3],evidence);
        assert.equal(depth[3],evidence);
      }
      for(const [point,alpha] of Object.entries({legGap:0,lace:96,opaqueBoot:255})){
        assert.deepEqual(registered.skinned[point],projected.skinned[point]);
        const [paint,id,witness,depth]=registered.skinned[point];
        assert.equal(paint[3],alpha);
        assert.equal(id[3],alpha);
        assert.deepEqual(witness,transparent);
        assert.deepEqual(depth,transparent);
      }
    });
    await t.test('A moving registered matte repairs only isolated same-owner coverage',()=>{
      const {projected,registered}=data.registered;
      const transparent=[0,0,0,0];
      assert.equal(data.registered.recreated,true);
      assert.deepEqual(data.registered.limits,[true,true]);
      assert.deepEqual(registered.stationaryHole.small,projected.stationaryHole.small);
      assert.deepEqual(registered.stationaryHole.small.slice(0,3),[transparent,transparent,[2,0,0,164]]);
      assert.deepEqual(registered.movingHole.small.slice(0,3),[[42,129,160,255],[2,0,0,255],[2,0,0,164]]);
      for(const key of ['authored','exterior','larger','legGap']){
        assert.deepEqual(registered.movingHole[key],projected.movingHole[key]);
        assert.equal(registered.movingHole[key][0][3],0);
      }
    });
  } finally {
    browser.kill();server.close();server.closeAllConnections();await exited;
    rmSync(profile,{recursive:true,force:true,maxRetries:15,retryDelay:200});
  }
});
