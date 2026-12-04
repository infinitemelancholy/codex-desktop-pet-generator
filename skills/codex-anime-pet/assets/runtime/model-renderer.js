/* Source-pixel mesh skinning. The host owns animation time and its only RAF. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.PetModelRenderer=api;})(globalThis,()=>{
 'use strict';
 function validViewVisibility(samples){
  return Array.isArray(samples)&&samples.length>=2&&samples.every((p,i)=>Array.isArray(p)&&p.length===2&&
   p.every(Number.isFinite)&&p[1]>=0&&p[1]<=1&&(!i||p[0]>samples[i-1][0]))&&
   samples[0][0]===0&&samples.at(-1)[0]===360&&samples[0][1]===samples.at(-1)[1];
 }
 function viewVisibility(samples,degrees){
  const high=samples.findIndex(point=>point[0]>degrees);
  const [a,levelA]=samples[high-1],[b,levelB]=samples[high];
  const u=(degrees-a)/(b-a);
  return levelA+(levelB-levelA)*u*u*(3-2*u);
 }
 const identity=()=>[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
 async function decodeSceneJSON(text,{onPhase}={}){
  // Scene JSON contains hundreds of thousands of tiny rows. Decode off-thread
  // and transfer bounded row batches so deserialization also leaves frame time.
  function decodeWorker(){
   let scene,fields=[],field=0,index=0;
   self.onmessage=event=>{
    if(event.data.type==='start'){
     const start=performance.now();
     try{scene=JSON.parse(event.data.text);}catch(error){self.postMessage({type:'error',message:error.message});return;}
     const header={...scene};for(const [key,value]of Object.entries(scene))if(Array.isArray(value)&&value.length>4096){fields.push(key);header[key]=[];}
     self.postMessage({type:'header',scene:header,decodeMs:performance.now()-start});return;
    }
    if(field>=fields.length){self.postMessage({type:'done'});return;}
    const key=fields[field],rows=scene[key].slice(index,index+4096);index+=rows.length;
    if(index===scene[key].length){field++;index=0;}
    self.postMessage({type:'rows',key,rows});
   };
  }
  const url=URL.createObjectURL(new Blob(['('+decodeWorker.toString()+')()'],{type:'text/javascript'})),worker=new Worker(url);
  return new Promise((resolve,reject)=>{
   let scene;const cleanup=()=>{worker.terminate();URL.revokeObjectURL(url);};
   worker.onerror=event=>{cleanup();reject(Error(event.message));};
   worker.onmessage=event=>{
    const data=event.data;if(data.type==='error'){cleanup();reject(Error(data.message));return;}
    if(data.type==='done'){cleanup();resolve(scene);return;}
    if(data.type==='header'){scene=data.scene;onPhase?.({name:'scene-json-worker-decode',durationMs:data.decodeMs,kind:'off-thread'});}
    else scene[data.key].push(...data.rows);
    setTimeout(()=>worker.postMessage({type:'next'}),0);
   };
   worker.postMessage({type:'start',text});
  });
 }
 function flatRows(value,width,label){
  if(!Array.isArray(value)||!value.length)throw Error(label+' must be nonempty rows');
  if(value.some(row=>!Array.isArray(row)||row.length!==width||row.some(x=>typeof x!=='number'||!Number.isFinite(x))))throw Error(label+' row shape/range mismatch');
  return value.flat();
 }
 // A sleeve cross section rotates as one rigid ring around its skinned center.
 // Interpolating the limb bend independently of its radius prevents collapse at the elbow.
 function prepareSleeveRings(binding,rest,skinIds,weights,count){
  const {rings,actionIds}=binding;
  const membership=new Int32Array(count);
  const transforms=new Float32Array(rings.length*12);
  const difference=(a,b)=>a.map((v,i)=>v-b[i]);
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const normalize=v=>{const length=Math.hypot(...v);return v.map(x=>x/length);};
  const basis=[[1,0,0],[0,1,0],[0,0,1]];
  function swing(from,to,amount,front){
   const cosine=Math.max(-1,Math.min(1,dot(from,to)));
   const axis=cross(from,to),sine=Math.hypot(...axis);
   if(sine<1e-7&&cosine>0)return v=>v;
   let pole=axis;
   if(sine<1e-7){
    pole=cross(front,from);
    if(Math.hypot(...pole)<1e-7)pole=cross(Math.abs(from[0])<.8?basis[0]:basis[1],from);
   }
   const unit=normalize(pole),angle=amount*Math.atan2(sine,cosine),c=Math.cos(angle),s=Math.sin(angle);
   return v=>{
    const perpendicular=cross(unit,v),along=(1-c)*dot(unit,v);
    return v.map((x,i)=>x*c+perpendicular[i]*s+unit[i]*along);
   };
  }
  function rotate(matrix,j,v){
   const m=16*j;
   return [0,1,2].map(i=>matrix[m+i]*v[0]+matrix[m+i+4]*v[1]+matrix[m+i+8]*v[2]);
  }
  const prepared=rings.map((ring,index)=>{
   const {firstVertex,vertexCount,center,front,frontOffset,joints:[,shoulder,elbow,wrist]}=ring;
   membership.fill(index+1,firstVertex,firstVertex+vertexCount);
   const start=4*firstVertex;
   const inputs=Array.from(skinIds.subarray(start,start+4),(joint,i)=>({
    joint,weight:weights[start+i],offset:center.map((v,k)=>v-frontOffset*front[k]-rest[joint][k])
   })).filter(input=>input.weight>0);
   const turnWeight=inputs.reduce((sum,{joint,weight})=>sum+((joint===elbow||joint===wrist)?weight:0),0);
   const unbend=swing(normalize(difference(rest[elbow],rest[shoulder])),
                      normalize(difference(rest[wrist],rest[elbow])),-turnWeight,front);
   return {center,front,frontOffset,shoulder,elbow,wrist,inputs,turnWeight,axes:basis.map(unbend)};
  });
  function sample(matrix){
   const pos=j=>Array.from(matrix.subarray(16*j+12,16*j+15));
   for(const [index,ring] of prepared.entries()){
    const {center,front,frontOffset,shoulder,elbow,wrist,inputs,turnWeight,axes}=ring;
    const bend=swing(normalize(difference(pos(elbow),pos(shoulder))),normalize(difference(pos(wrist),pos(elbow))),
                     turnWeight,rotate(matrix,shoulder,front));
    const worldAxes=axes.map(axis=>bend(rotate(matrix,shoulder,axis)));
    const posedCenter=[0,0,0];
    for(const {joint,weight,offset} of inputs){
     const delta=rotate(matrix,joint,offset);
     for(let i=0;i<3;i++)posedCenter[i]+=weight*(delta[i]+matrix[16*joint+12+i]);
    }
    // GLSL multiplies a homogeneous row vector by three packed output rows.
    for(let i=0;i<3;i++){
     const row=worldAxes.map(axis=>axis[i]);
     transforms.set([...row,posedCenter[i]+frontOffset*dot(row,front)-dot(row,center)],12*index+4*i);
    }
   }
   return transforms;
  }
  return {membership,sample,actions:new Set(actionIds),count:rings.length};
 }
 function compile(gl,type,text,deferStatus=false){const shader=gl.createShader(type);gl.shaderSource(shader,text);gl.compileShader(shader);if(!deferStatus&&!gl.getShaderParameter(shader,gl.COMPILE_STATUS)){const error=gl.getShaderInfoLog(shader);gl.deleteShader(shader);throw Error(error);}return shader;}
 async function create(canvas,scene,options={}){
  if(!canvas||typeof canvas.getContext!=='function')throw Error('Explicit canvas required');
  let active=null,lastPacket=null,disposed=false,frames=0,generation=0,commits=0;
  const prepared=new Map();
  const lost=event=>{event.preventDefault();generation++;active?.contextLost();for(const resource of prepared.values())resource.dispose();prepared.clear();};
  const restored=()=>active?.contextRestored();
  canvas.addEventListener('webglcontextlost',lost);canvas.addEventListener('webglcontextrestored',restored);
  try{active=await prepareResources(canvas,scene,{...options,isCurrent:()=>!disposed&&generation===0});}catch(error){canvas.removeEventListener('webglcontextlost',lost);canvas.removeEventListener('webglcontextrestored',restored);throw error;}
  function status(){return {...active.status(),frames,commits,preparedScenes:prepared.size,rendererCount:disposed?0:1,contextCount:1,initialization:active.initialization};}
  return {
   render(packet={}){if(disposed)throw Error('Renderer disposed');const drawn=active.draw(packet);if(drawn){frames++;lastPacket=packet;}return drawn;},
   setJointMatrices(rows){active.setJointMatrices(rows);},readPixels(){return active.readPixels();},status,
   async prepareScene(nextScene,nextOptions={}){
    if(disposed)throw Error('Renderer disposed');const startGeneration=generation;
    const resources=await prepareResources(canvas,nextScene,{...options,...nextOptions,isCurrent:()=>!disposed&&generation===startGeneration});
    if(disposed||generation!==startGeneration){resources.dispose();throw Error('Renderer/context changed during scene preparation');}
    const handle={scene:nextScene,timings:resources.initialization};prepared.set(handle,resources);return handle;
   },
   hasPreparedScene(handle){return prepared.has(handle);},
   commitScene(handle,firstPacket={}, {retainPrevious=false}={}){
    if(disposed)throw Error('Renderer disposed');const next=prepared.get(handle);if(!next)throw Error('Prepared scene is absent or already consumed');
    const previous=active;
    try{if(next.draw(firstPacket)!==true)throw Error('Prepared scene cannot draw its first packet');}
    catch(error){prepared.delete(handle);next.dispose();if(lastPacket)previous.draw(lastPacket);throw error;}
    active=next;prepared.delete(handle);frames++;lastPacket=firstPacket;commits++;
    if(!retainPrevious){previous.dispose();return status();}
    const retainedScene={};
    prepared.set(retainedScene,previous);
    return {...status(),retainedScene};
   },
   abortPrepared(handle){const resources=prepared.get(handle);if(resources){prepared.delete(handle);resources.dispose();}},
   dispose(){if(disposed)return;disposed=true;canvas.removeEventListener('webglcontextlost',lost);canvas.removeEventListener('webglcontextrestored',restored);for(const resource of prepared.values())resource.dispose();prepared.clear();active.dispose();}
  };
 }
 async function prepareResources(canvas,scene,{baseURL,onInitializationPhase,isCurrent,jointWeightChannels,faceIds=false,materialIds=false,coverageWitness=0,fetchResource=globalThis.fetch.bind(globalThis)}={}){
  if(typeof fetchResource!=='function')throw Error('fetchResource must be a function');
  const initialization=[];
  const measured=(name,start,kind='synchronous')=>{const record={name,startMs:start,endMs:performance.now(),kind};record.durationMs=record.endMs-start;initialization.push(record);onInitializationPhase?.(record);};
  const slices=[];let sliceStart=performance.now(),deadline=sliceStart+3;
  async function yieldPreparation(){
   const now=performance.now();slices.push(now-sliceStart);
   await new Promise(resolve=>setTimeout(resolve,0));
   if(isCurrent&&!isCurrent())throw Error('Scene preparation was superseded or its context changed');
   sliceStart=performance.now();deadline=sliceStart+3;
  }
  async function flatSceneRows(value,width,label,indexLimit){
   if(!Array.isArray(value)||!value.length)throw Error(label+' must be nonempty rows');
   const result=new Float64Array(value.length*width);
   for(let i=0;i<value.length;i++){
    const row=value[i];if(!Array.isArray(row)||row.length!==width)throw Error(label+' row shape/range mismatch');
    for(let k=0;k<width;k++){const v=row[k];if(typeof v!=='number'||!Number.isFinite(v)||(indexLimit!==undefined&&(!Number.isInteger(v)||v<0||v>=indexLimit)))throw Error(label+' row shape/range mismatch');result[i*width+k]=v;}
    if((i&255)===0&&performance.now()>=deadline)await yieldPreparation();
   }
   return result;
  }
  let phaseStart=performance.now();
  if(!baseURL)throw Error('Explicit texture baseURL required');
  const size=scene.imageSize;
  if(!Array.isArray(size)||size.length!==2||size.some(x=>!Number.isInteger(x)||x<=0))throw Error('Positive integer imageSize required');
  const textureSize=scene.textureSize??size;if(!Array.isArray(textureSize)||textureSize.length!==2||textureSize.some(x=>!Number.isInteger(x)||x<=0))throw Error('Positive integer textureSize required');
  const viewBox=scene.renderBounds??[0,0,...size];if(!Array.isArray(viewBox)||viewBox.length!==4||viewBox.some(x=>typeof x!=='number'||!Number.isFinite(x))||viewBox[2]<=viewBox[0]||viewBox[3]<=viewBox[1])throw Error('Finite ordered renderBounds required');
  if(scene.positionMode!==undefined&&!['skinned','world-stream'].includes(scene.positionMode))throw Error('Unknown positionMode');
  const streamed=scene.positionMode==='world-stream';
  if(scene.worldMorphMode!==undefined&&(!streamed||scene.worldMorphMode!=='skinned-rest-delta-v1'))throw Error('Unsupported world morph mode');
  const worldMorph=scene.worldMorphMode==='skinned-rest-delta-v1',skinned=!streamed||worldMorph;
  const positions=await flatSceneRows(scene.positions,3,'positions'),uv=await flatSceneRows(scene.uv,2,'uv'),triangles=await flatSceneRows(scene.triangles,3,'triangles',scene.positions.length),rest=flatRows(scene.joint_rest,3,'joint_rest');
  const count=positions.length/3,jointCount=rest.length/3,restUniform=new Float32Array(rest);
  // Project skinned surface weights through the same material, depth and coverage passes as the character.
  let weightAssignments='';
  if(jointWeightChannels!==undefined){
   if(!skinned)throw Error('Joint weight channels require skinned geometry');
   if(!Array.isArray(jointWeightChannels)||jointWeightChannels.length<1||jointWeightChannels.length>3||
      new Set(jointWeightChannels).size!==jointWeightChannels.length)throw Error('Choose one to three distinct joint weight channels');
   weightAssignments=jointWeightChannels.map((name,i)=>{
    const joint=scene.joint_names?.indexOf(name)??-1;
    if(typeof name!=='string'||joint<0||joint>=jointCount)throw Error('Unknown joint weight channel: '+name);
    return 'if(int(joints[k])=='+joint+') visibleWeights['+i+']+=weights[k];';
   }).join('\n');
  }
  faceIds ||= materialIds || coverageWitness>0;
  if(materialIds&&triangles.length/3>0xfffff)throw Error('Material ID readback exceeds RGB20 capacity');
  if(faceIds&&triangles.length/3>0xffffff)throw Error('Face ID readback exceeds RGB24 capacity');
  const auditColor=materialIds?`uint encoded=faceCode|(gl_FrontFacing?0u:1048576u)|(materialState<<21u);
     color.rgb=vec3(float(encoded&255u),float((encoded>>8u)&255u),float(encoded>>16u))/255.0;`:faceIds?'color.rgb=vec3(float(faceCode & 255u),float((faceCode >> 8u) & 255u),float(faceCode >> 16u))/255.0;':
    weightAssignments?'color.rgb=visibleWeights;':'';
  const materialMasks=materialIds?[scene.materialEvidence?.front,scene.materialEvidence?.back]:[];
  const directional=scene.directionalPaint,coverage=scene.inferredCoverageFaces;
  const registeredSurfaceAlpha=directional?.matte&&directional?.registeredSurfaceAlpha===true;
  const backingOwners=scene.opaqueBackingOwners??[];
  if(!Array.isArray(backingOwners)||backingOwners.some(owner=>!Number.isSafeInteger(owner)||owner<0)){
   throw Error('opaqueBackingOwners requires material owner IDs');
  }
  const compositeBehind=coverage?.compositeBehind??false;
  const resolveBacking=compositeBehind||backingOwners.length>0;
  const liningRange=coverage?.liningRange;
  const viewLining=coverage?.viewLining;
  if(typeof compositeBehind!=='boolean')throw Error('compositeBehind must be boolean');
  const filteredOwners=scene.filteredMaterialOwners??[];
  if(!Array.isArray(filteredOwners)||filteredOwners.some(owner=>!Number.isSafeInteger(owner)||owner<0)){
   throw Error('filteredMaterialOwners requires material owner IDs');
  }
  if(coverage!==undefined){
   const {range,fadeDegrees}=coverage??{};
   if(!directional?.matte||streamed||!Array.isArray(range)||range.length!==2||!range.every(Number.isSafeInteger)
      ||range[0]<1||range[0]>=range[1]||range[1]!==triangles.length/3
      ||!Array.isArray(fadeDegrees)||fadeDegrees.length!==2||!fadeDegrees.every(Number.isFinite)
      ||fadeDegrees[0]<0||fadeDegrees[0]>=fadeDegrees[1]||fadeDegrees[1]>180)throw Error('Inferred coverage requires an ordered final face range and directional matte');
   if(liningRange!==undefined&&(!Array.isArray(liningRange)||liningRange.length!==2||!liningRange.every(Number.isSafeInteger)
      ||liningRange[0]<range[0]||liningRange[0]>=liningRange[1]||liningRange[1]!==range[1])){
    throw Error('liningRange must end the inferred coverage range');
   }
   if(viewLining!==undefined){
    const samples=viewLining?.visibility;
    if(!liningRange||!compositeBehind||!Number.isInteger(viewLining?.firstFace)||
       viewLining.firstFace<liningRange[0]||viewLining.firstFace>=range[1]||!validViewVisibility(samples))throw Error('Invalid directional lining exposure');
   }
  }
  const standardFaceCount=coverage?.range[0]??triangles.length/3;
  const frontOnlyFacesFrom=scene.frontOnlyFacesFrom;
  if(frontOnlyFacesFrom!==undefined&&(!Number.isInteger(frontOnlyFacesFrom)||frontOnlyFacesFrom<0||frontOnlyFacesFrom>=standardFaceCount))throw Error('frontOnlyFacesFrom must index an existing base face');
  // Packing assigns vertex IDs per corner but preserves the original face order.
  const allAngleIndices=(frontOnlyFacesFrom??standardFaceCount)*3;
  const underpaint=scene.frontUnderpaint;
  const underpaintNames=underpaint?new Set(underpaint.layers.map(layer=>layer.weight)):null;
  const underpaintWeightCount=(underpaint?.layers.length??0)+1;
  const underpaintWeights=underpaint?new Float32Array(underpaintWeightCount):null;
  const lidBand=directional?.eyelidBand;
  const gazeBand=directional?.gazeBand;
  const raisedBand=directional?.raisedArmBand;
  const depthBands=directional?.surfaceDepthBands??[];
  const correspondences=directional?.viewCorrespondences??[];
  const viewMaterialBlend=directional?.viewMaterialBlend;
  const flow=scene.directionalFlow;
  if(flow&&(!directional||typeof flow.textureURL!=='string'||!flow.textureURL))throw Error('Directional flow needs a registered paint atlas and flow image');
  const flowSize=flow?directional.tileSize.map(n=>Math.ceil(n/4)):null;
  const cutouts=directional?.surfaceCutouts??[];
  const excludedOwners=directional?.excludeOwners??[];
  if(!Array.isArray(excludedOwners)||excludedOwners.some(n=>!Number.isSafeInteger(n)||n<0))throw Error('Invalid directional paint owner exclusion');
  const cutoutMask=scene.directionalCutout;
  const cutoutOverlay=cutoutMask?.overlay;
  if(cutoutOverlay&&(!Array.isArray(cutoutOverlay.owners)||!cutoutOverlay.owners.length||
     cutoutOverlay.owners.some(n=>!Number.isSafeInteger(n)||n<0)||!validViewVisibility(cutoutOverlay.visibility))){
   throw Error('Invalid directional cutout overlay');
  }
  if(cutoutMask&&(!directional?.matte||typeof cutoutMask.textureURL!=='string'||!cutoutMask.textureURL||
     !Array.isArray(cutoutMask.owners)||!cutoutMask.owners.length||cutoutMask.owners.some(n=>!Number.isSafeInteger(n)||n<0)||
     !Number.isSafeInteger(cutoutMask.top)||!Number.isSafeInteger(cutoutMask.height)||cutoutMask.top<0||
     cutoutMask.height<1||cutoutMask.top+cutoutMask.height>directional.tileSize[1]||
     !Number.isFinite(cutoutMask.threshold)||cutoutMask.threshold<=0||cutoutMask.threshold>=1)){
   throw Error('Invalid directional cutout mask binding');
  }
  const revealedSurface=coverage?.revealUnderRaisedArm;
  if(revealedSurface!==undefined&&(typeof revealedSurface!=='boolean'||(revealedSurface&&!raisedBand))){
   throw Error('Raised-arm surface coverage requires a raised-arm paint binding');
  }
  if(directional!==undefined){
   const validJoint=index=>Number.isInteger(index)&&index>=0&&index<jointCount;
   const bounds=directional?.projectionBounds,fade=directional?.frontFadeDegrees;
   if(!directional||typeof directional.textureURL!=='string'||!directional.textureURL
      ||!Array.isArray(directional.tileSize)||directional.tileSize.length!==2
      ||directional.tileSize.some(value=>!Number.isSafeInteger(value)||value<=0)
      ||!Number.isSafeInteger(directional.columns)||directional.columns<=0
      ||!Number.isSafeInteger(directional.sampleCount)||directional.sampleCount<2||directional.columns>directional.sampleCount
      ||!Array.isArray(bounds)||bounds.length!==4||!bounds.every(Number.isFinite)||bounds[2]<=bounds[0]||bounds[3]<=bounds[1]
      ||(fade!==null&&(!Array.isArray(fade)||fade.length!==2||!fade.every(Number.isFinite)||fade[0]<0||fade[1]<=fade[0]||fade[1]>180))
      ||(directional.anchorJoint!==null&&(!skinned||!validJoint(directional.anchorJoint)))
      ||!Array.isArray(directional.excludedJoints)||!directional.excludedJoints.every(validJoint)
      ||(!skinned&&directional.excludedJoints.length)||typeof directional.matte!=='boolean'
      ||(directional.transparentOutside!==undefined&&(typeof directional.transparentOutside!=='boolean'
         ||(directional.transparentOutside&&!directional.matte)))){
    throw Error('Invalid directional paint atlas layout, projection or joint binding');
   }
   if(!Array.isArray(correspondences)||correspondences.some(region=>{
    if(!region||!Number.isInteger(region.fromSample)||region.fromSample<0||region.fromSample>=directional.sampleCount)return true;
    const {innerBox,outerBox,displacement}=region;
    if([innerBox,outerBox,displacement].some((value,i)=>!Array.isArray(value)||value.length!==(i===2?2:4)||!value.every(Number.isFinite)))return true;
    return [0,1].some(i=>outerBox[i]<0||outerBox[i]>=innerBox[i]||innerBox[i]>=innerBox[i+2]||
      innerBox[i+2]>=outerBox[i+2]||outerBox[i+2]>directional.tileSize[i]);
   }))throw Error('Invalid directional view correspondence');
   if(viewMaterialBlend!==undefined){
    const range=(value,low,high)=>Array.isArray(value)&&value.length===2&&value.every(Number.isFinite)
       &&low<=value[0]&&value[0]<value[1]&&value[1]<=high;
    const box=value=>Array.isArray(value)&&value.length===4&&value.every(Number.isFinite);
    const {outerBox,innerBox,keyRanges,displacementRows,coverageRange,phaseFeather,samples}=viewMaterialBlend??{};
    if(!directional.matte||!box(outerBox)||!box(innerBox)||
       ![0,1].every(i=>0<=outerBox[i]&&outerBox[i]<innerBox[i]&&innerBox[i]<innerBox[i+2]&&
          innerBox[i+2]<outerBox[i+2]&&outerBox[i+2]<=directional.tileSize[i])||
       !range(displacementRows,0,directional.tileSize[1])||!range(coverageRange,0,1)||
       !Number.isFinite(phaseFeather)||phaseFeather<=0||phaseFeather>.5||
       !Array.isArray(keyRanges)||keyRanges.length!==5||!keyRanges.every(pair=>range(pair,-1,1))||
       !Array.isArray(samples)||!samples.length||samples.some(entry=>!entry||
          !Number.isInteger(entry.fromSample)||entry.fromSample<0||entry.fromSample>=directional.sampleCount||
          !Number.isFinite(entry.horizontalShift)||Math.abs(entry.horizontalShift)>=directional.tileSize[0]||
          entry.horizontalShift===0)||new Set(samples.map(entry=>entry.fromSample)).size!==samples.length)
      throw Error('Invalid directional view material blend');
   }
   if(!Array.isArray(cutouts)||cutouts.some(b=>!directional.matte||!b||!Array.isArray(b.owners)||!b.owners.length||
      b.owners.some(owner=>!Number.isSafeInteger(owner)||owner<0)||!['front','back','both'].includes(b.facing)||
      !Number.isSafeInteger(b.top)||!Number.isSafeInteger(b.height)||b.top<0||b.height<1||b.top+b.height>directional.tileSize[1])){
    throw Error('Invalid directional surface cutout');
   }
   if(!Array.isArray(depthBands)||(depthBands.length&&(!directional.matte||!Number.isFinite(directional.surfaceDepthRadius)
      ||directional.surfaceDepthRadius<=0||depthBands.some(b=>!b||!Array.isArray(b.owners)||!b.owners.length
        ||b.owners.some(owner=>!Number.isSafeInteger(owner)||owner<0)||!Number.isInteger(b.top)||!Number.isInteger(b.height)
        ||b.top<0||b.height<1||b.top+b.height>directional.tileSize[1]||!Number.isFinite(b.tolerance)||b.tolerance<=0
        ||!Number.isInteger(b.bottomFeatherRows??0)||(b.bottomFeatherRows??0)<0||(b.bottomFeatherRows??0)>b.height)))){
    throw Error('Invalid directional surface depth band');
   }
   if(lidBand!==undefined&&(!lidBand||![lidBand.top,lidBand.height,lidBand.steps].every(Number.isSafeInteger)
      ||lidBand.top<0||lidBand.height<1||lidBand.top+lidBand.height>directional.tileSize[1]||lidBand.steps<1)){
    throw Error('Invalid directional eyelid band');
   }
   if(gazeBand!==undefined&&(!gazeBand||![gazeBand.top,gazeBand.height].every(Number.isSafeInteger)
      ||gazeBand.top<0||gazeBand.height<1||gazeBand.top+gazeBand.height>directional.tileSize[1])){
    throw Error('Invalid directional gaze band');
   }
   if(raisedBand!==undefined&&(!raisedBand||!skinned||!validJoint(raisedBand.torsoJoint)
      ||!Array.isArray(raisedBand.handJoints)||raisedBand.handJoints.length!==2||!raisedBand.handJoints.every(validJoint)
      ||new Set([raisedBand.torsoJoint,...raisedBand.handJoints]).size!==3
      ||![raisedBand.top,raisedBand.height].every(Number.isSafeInteger)||raisedBand.top<0
      ||raisedBand.height<1||raisedBand.top+raisedBand.height>directional.tileSize[1]
      ||!Array.isArray(raisedBand.liftRange)||raisedBand.liftRange.length!==2
      ||!raisedBand.liftRange.every(Number.isFinite)||raisedBand.liftRange[0]<0||raisedBand.liftRange[1]<=raisedBand.liftRange[0])){
    throw Error('Invalid raised-arm directional paint binding');
   }
  }
  if(scene.expressionMorphs&&!globalThis.PetExpressionRuntime)throw Error('expression-runtime.js required for declared morphs');
  const expressions=scene.expressionMorphs?globalThis.PetExpressionRuntime.create(scene):null;
  const morphNames=expressions?.names??[],morphCount=Math.max(1,morphNames.length);
  const viewMorphs=[];
  for(const [index,name] of morphNames.entries()){
   const visibility=scene.expressionMorphs.channels[name].viewVisibility;
   if(visibility===undefined)continue;
   if(streamed||!validViewVisibility(visibility))throw Error('Invalid view-driven surface morph');
   viewMorphs.push({index,visibility});
  }
  const eyes=scene.gazeEyes??[],eyeCount=Math.max(1,eyes.length),semanticOwners=scene.vertex_owners??Array(count).fill(0);
  if(!Array.isArray(eyes)||eyes.length>4||semanticOwners.length!==count)throw Error('Gaze eyes/semantic vertex contract mismatch');
  for(const eye of eyes){
   if(!Array.isArray(eye.opening)||eye.opening.length<3||eye.opening.length>32||eye.opening.some(p=>!Array.isArray(p)||p.length!==2||p.some(v=>!Number.isFinite(v)||v<0||v>1))||!Number.isInteger(eye.ownerId)||eye.ownerId<=0)throw Error('Explicit 3–32 point eye aperture and semantic owner required');
   for(const key of ['irisCenter','irisRadii','travel'])if(!Array.isArray(eye[key])||eye[key].length!==2||eye[key].some(v=>!Number.isFinite(v)))throw Error('Gaze '+key+' mismatch');
   if(eye.irisRadii.some(v=>v<=0)||eye.travel.some((v,i)=>v<0||v>eye.irisRadii[i]*.5)||!Array.isArray(eye.whiteRGBA)||eye.whiteRGBA.length!==4||eye.whiteRGBA.some(v=>!Number.isFinite(v)||v<0||v>255))throw Error('Gaze source sampling contract mismatch');
  }
  const eyeOpenings=[],eyeRanges=[];
  for(const {opening} of eyes){
   eyeRanges.push(eyeOpenings.length/2,opening.length);
   for(const [x,y] of opening)eyeOpenings.push(x,y);
  }
  const maxEyePoints=Math.max(1,...eyes.map(eye=>eye.opening.length));
  if(uv.length!==count*2)throw Error('Mesh UV or triangle index mismatch');
  if(skinned&&(!Array.isArray(scene.skin_joints)||!Array.isArray(scene.skin_weights)||scene.skin_joints.length!==count||scene.skin_weights.length!==count))throw Error('Skin arrays must match vertex count');
  const known=scene.known_faces??scene.triangles.map(()=>true);
  if(!Array.isArray(known)||known.length!==scene.triangles.length||known.some(x=>typeof x!=='boolean'))throw Error('known_faces must be per-face booleans');
  const inferredMaterial=scene.inferredMaterialAvailable;
  if(inferredMaterial!==undefined&&(!Array.isArray(inferredMaterial)||inferredMaterial.length!==scene.triangles.length||inferredMaterial.some(x=>typeof x!=='boolean')))throw Error('inferredMaterialAvailable must be per-face booleans');
  let backUV=null,backKnown=null;
  if((scene.backFaceUV!==undefined)!==(scene.backKnownFaces!==undefined))throw Error('Back material requires both per-corner UV and per-face availability');
  if(scene.backFaceUV!==undefined){
   if(!Array.isArray(scene.backFaceUV)||scene.backFaceUV.length!==scene.triangles.length||scene.backFaceUV.some(face=>!Array.isArray(face)||face.length!==3)||!Array.isArray(scene.backKnownFaces)||scene.backKnownFaces.length!==scene.triangles.length||scene.backKnownFaces.some(value=>typeof value!=='boolean'))throw Error('Back material face shape mismatch');
   backUV=await flatSceneRows(scene.backFaceUV.flat(),2,'backFaceUV');
   if(backUV.some(value=>value<0||value>1))throw Error('Back material UV must lie in the declared atlas');
   backKnown=scene.backKnownFaces;
  }
  const inferredBackMaterial=scene.inferredBackMaterialAvailable;
  if(inferredBackMaterial!==undefined&&(!backUV||!Array.isArray(inferredBackMaterial)||inferredBackMaterial.length!==scene.triangles.length||inferredBackMaterial.some(x=>typeof x!=='boolean')))throw Error('inferredBackMaterialAvailable requires back material and per-face booleans');
  const backAvailable=inferredBackMaterial===undefined?backKnown:backKnown.map((value,face)=>value||inferredBackMaterial[face]);
  const separateBack=['backTextureURL','backTextureSha256','backTextureSize'].some(key=>scene[key]!==undefined);
  if(separateBack&&(!backUV||typeof scene.backTextureURL!=='string'||!scene.backTextureURL||
     typeof scene.backTextureSha256!=='string'||!(/^[a-f0-9]{64}$/).test(scene.backTextureSha256)||
     !Array.isArray(scene.backTextureSize)||scene.backTextureSize.length!==2||
     scene.backTextureSize.some(size=>!Number.isSafeInteger(size)||size<1))){
   throw Error('Independent back material requires its texture URL, SHA256, size and per-face UV');
  }
  const skinIds=new Uint32Array(count*4),skinWeights=new Float64Array(count*4);
  for(let i=0;skinned&&i<count;i++){
   const ids=scene.skin_joints[i],weights=scene.skin_weights[i];
   if(!Array.isArray(ids)||!ids.length||ids.length>4||!Array.isArray(weights)||weights.length!==ids.length||ids.some(j=>!Number.isInteger(j)||j<0||j>=jointCount)||weights.some(w=>typeof w!=='number'||!Number.isFinite(w)||w<0)||Math.abs(weights.reduce((a,b)=>a+b,0)-1)>1e-6)throw Error('Skin influences need 1..4 valid joints and normalized weights');
   skinIds.set(ids,i*4);skinWeights.set(weights,i*4);
   if((i&255)===0&&performance.now()>=deadline)await yieldPreparation();
  }
  if(typeof scene.textureURL!=='string'||!scene.textureURL)throw Error('Explicit textureURL required');
  measured('scene-validation',phaseStart,'cooperative');phaseStart=performance.now();
  const response=await fetchResource(new URL(scene.textureURL,baseURL));if(!response.ok)throw Error('Texture HTTP '+response.status);
  const sourceBlob=await response.blob();measured('source-texture-fetch',phaseStart,'asynchronous');phaseStart=performance.now();
  const image=await createImageBitmap(sourceBlob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});measured('source-texture-decode',phaseStart,'asynchronous');
  if(image.width!==textureSize[0]||image.height!==textureSize[1]){image.close();throw Error('Texture dimensions differ from textureSize');}
  const groups=scene.expressionMaterialGroups??[{actorPrefix:'',materials:scene.expressionMaterials??{}}];
  if(!Array.isArray(groups)||!groups.length||groups.length>2||new Set(groups.map(g=>g.actorPrefix)).size!==groups.length||groups.some(g=>typeof g.actorPrefix!=='string'||!/^([A-Za-z][A-Za-z0-9_]*)?$/.test(g.actorPrefix)||!g.materials||typeof g.materials!=='object'))throw Error('Explicit one/two actor material groups required');
  const expressionKey=(prefix,name)=>prefix?prefix+'.'+name:name;
  const mouthImages=[],lidImages=[];
  for(const group of groups){
   const materials=group.materials,blush=materials.blush,mouth=materials.mouthOpen,lids=materials.eyelidClose;
   const painted=lids?.renderMode==='painted-closure-v1';
  for(const[name,row]of Object.entries(materials)){
   const regions=name==='mouthOpen'||(name==='eyelidClose'&&painted)?1:2;
   if(!['blush','mouthOpen','eyelidClose'].includes(name)||!Number.isInteger(row.ownerId)||row.ownerId<=0||!Array.isArray(row.regions)||row.regions.length!==regions||row.regions.some(r=>!Array.isArray(r)||r.length!==4||r.some(v=>!Number.isFinite(v)||v<0||v>1)||r[0]>=r[2]||r[1]>=r[3]))throw Error('Invalid explicit face material '+name);
  }
  if(lids?.renderMode!==undefined&&!painted&&lids.renderMode!=='source-compression-v1')throw Error('Unsupported eyelid rendering mode');
  if(painted&&(!Number.isInteger(lids.samples)||lids.samples<2||typeof lids.textureURL!=='string'||!lids.textureURL))throw Error('Painted eyelid sample count and texture required');
  if(lids&&!painted&&(!Array.isArray(lids.skinColor)||lids.skinColor.length!==3||lids.skinColor.some(v=>!Number.isFinite(v)||v<0||v>1)))throw Error('Explicit same-source eyelid skin color required');
  if(blush&&(!Array.isArray(blush.color)||blush.color.length!==3||blush.color.some(v=>!Number.isFinite(v)||v<0||v>1)))throw Error('Blush observed color required');
  if(mouth&&(!Array.isArray(mouth.skinOffset)||mouth.skinOffset.length!==2||mouth.skinOffset.some(v=>!Number.isFinite(v))||!Array.isArray(mouth.sampleRect)||mouth.sampleRect.length!==4||mouth.sampleRect.some(v=>!Number.isFinite(v)||v<0||v>1)||typeof mouth.textureURL!=='string'))throw Error('Mouth interior material and source skin offset required');
   let mouthImage=null;
   if(mouth){phaseStart=performance.now();const response=await fetchResource(new URL(mouth.textureURL,baseURL));if(!response.ok)throw Error('Mouth material HTTP '+response.status);const blob=await response.blob();measured('mouth-fetch-'+group.actorPrefix,phaseStart,'asynchronous');phaseStart=performance.now();mouthImage=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});measured('mouth-decode-'+group.actorPrefix,phaseStart,'asynchronous');}
   mouthImages.push(mouthImage);
   let lidImage=null;
   if(painted){
    const response=await fetchResource(new URL(lids.textureURL,baseURL));
    if(!response.ok)throw Error('Eyelid material HTTP '+response.status);
    lidImage=await createImageBitmap(await response.blob(),{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    if(lidImage.height%lids.samples!==0){lidImage.close();throw Error('Painted eyelid texture requires equal-height samples');}
   }
   lidImages.push(lidImage);
  }
  const handFaces=scene.frontContactFaces,upperArms=scene.frontContactUpperArmFaces;
  const contactDepthFaces=scene.frontContactDepthFaces??[];
  if(!Array.isArray(contactDepthFaces)||contactDepthFaces.some(face=>!handFaces||!Number.isInteger(face)||
     face<handFaces.base[0]||face>=handFaces.base[1]||!scene.known_faces[face]))throw Error('Contact depth faces require registered base artwork');
  const obliqueContactActions=new Set(scene.obliqueContactActions);
  const obliqueContact=obliqueContactActions.size>0;
  const occlusion=scene.frontOcclusionGroups,rearFill=scene.frontBackgroundFill;
  const palmMaterials=scene.frontContactPalmMaterials;
  const sleeves=scene.frontSleeveSkinRings?prepareSleeveRings(scene.frontSleeveSkinRings,scene.joint_rest,skinIds,skinWeights,count):null;
  // Outfit changes reuse this WebGL context. Its stencil capacity is fixed
  // by the first creation, even if the first outfit has no masked layers.
  const gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:false,antialias:false,preserveDrawingBuffer:true,stencil:true});
  if(!gl)throw Error('WebGL2 unavailable');
  const requiredStencilBits=contactDepthFaces.length?3:occlusion?2:upperArms?1:0;
  if(requiredStencilBits&&gl.getParameter(gl.STENCIL_BITS)<requiredStencilBits)throw Error('Registered layers need a stencil buffer');
  const depthBits=gl.getParameter(gl.DEPTH_BITS);
  const backfaceDepthOffset=2**-depthBits;
  // Four depth-buffer steps break LEQUAL ties for unpainted backs.
  // Registered reverse paint and explicit two-sided layers retain their depth.
  const unboundBackfaceDepthOffset=4*backfaceDepthOffset;
  if(skinned&&jointCount*5+morphCount+10+3*(sleeves?.count??0)>gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS))throw Error('Skin binding exceeds this GPU uniform budget');
  const lidTextureBase=2+groups.length,worldTextureUnit=lidTextureBase+(lidImages.some(Boolean)?groups.length:0);
  const directionalTextureUnit=worldTextureUnit+Number(streamed);
  const flowTextureUnit=directionalTextureUnit+Number(Boolean(directional));
  const cutoutTextureUnit=flowTextureUnit+Number(Boolean(flow));
  const underpaintTextureUnit=cutoutTextureUnit+Number(Boolean(cutoutMask));
  const coverageTextureUnit=underpaintTextureUnit+Number(Boolean(underpaint));
  const backTextureUnit=coverageTextureUnit+Number(resolveBacking);
  const materialMaskUnit=backTextureUnit+Number(separateBack);
  const worldWidth=streamed?Math.min(4096,gl.getParameter(gl.MAX_TEXTURE_SIZE),count):0,worldHeight=streamed?Math.ceil(count/worldWidth):0;
  // Material corners can share a GPU vertex only when their complete skin,
  // source UV, owner, visibility and morph response are identical. Keep the
  // first source ID for its unchanged morph texture lookup.
  phaseStart=performance.now();const morphSignatures=new Map();
  for(const name of morphNames){const channel=scene.expressionMorphs.channels[name];for(let i=0;i<channel.indices.length;i++){const id=channel.indices[i];morphSignatures.set(id,(morphSignatures.get(id)||'')+'|'+name+':'+channel.deltas[i].join(','));}}
  const repairUnit=materialMaskUnit+materialMasks.length;
  const fragmentTextureCount=1+groups.length+lidImages.filter(Boolean).length+Number(Boolean(directional))+
   Number(Boolean(flow))+Number(Boolean(cutoutMask))+Number(Boolean(underpaint))+Number(resolveBacking)+
   Number(separateBack)+materialMasks.filter(Boolean).length;
  const repairMatte=registeredSurfaceAlpha&&!coverageWitness&&scene.face_owners?.length*3===triangles.length&&
   fragmentTextureCount<gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)&&
   repairUnit<gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS);
  const repairViewportLimit=repairMatte?Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE),gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)):0;
  const useFaceOwner=Boolean(cutoutMask||excludedOwners.length||repairMatte);
  if(useFaceOwner&&(!scene.face_owners||scene.face_owners.length*3!==triangles.length))throw Error('Directional material selection requires one owner per triangle');
  let alternate=null;
  if(scene.canonicalElevationPaint){
   const {vertices,charts}=scene.canonicalElevationPaint;
   const corners=await flatSceneRows(charts,3,'canonicalElevationPaint.charts');
   if(!Array.isArray(vertices)||corners.length!==vertices.length*3)throw Error('Invalid canonical elevation paint');
   alternate=new Float32Array(count*3).fill(-1);
   let previous=-1;
   for(let i=0;i<vertices.length;i++){
    const vertex=vertices[i], x=corners[i*3], y=corners[i*3+1], cutoff=corners[i*3+2];
    if(!Number.isInteger(vertex)||vertex<=previous||vertex>=count||x<0||x>1||y<0||y>1||cutoff<=0||cutoff>=1)
     throw Error('Invalid canonical elevation paint vertex or UV');
    alternate.set([x,y,cutoff],vertex*3);previous=vertex;
   }
  }
  const stride=(useFaceOwner?20:19)+Number(faceIds);
  const faceStates=registeredSurfaceAlpha?3:2;
  const vertexCapacity=faceIds||backUV||useFaceOwner?triangles.length:Math.min(triangles.length,count*faceStates);
  const underpaintCorners=underpaint?.layers.reduce((total,layer)=>total+layer.faces.length*3,0)??0;
  const streamedBack=streamed&&backUV;
  const packedVertices=new Float32Array((vertexCapacity+underpaintCorners)*stride),vertexIds=streamed&&!backUV?null:new Map(),indices=new Uint32Array(triangles.length),sourceCorners=new Int32Array(count*faceStates);let gpuVertexCount=0;sourceCorners.fill(-1);
  sliceStart=performance.now();deadline=sliceStart+3;
  for(let i=0;i<triangles.length;i++){
   const f=Math.floor(i/3),v=triangles[i],observed=registeredSurfaceAlpha&&known[f]?2:(known[f]||inferredMaterial?.[f])?1:0,slot=v*faceStates+observed;
   const first=streamedBack&&!faceIds?sourceCorners[slot]:-1;
   let id=faceIds||backUV?-1:sourceCorners[slot];
   const faceOwner=useFaceOwner?scene.face_owners[Math.floor(i/3)]:0;
   if(first>=0&&backUV[first*2]===backUV[i*2]&&backUV[first*2+1]===backUV[i*2+1]&&!!backAvailable?.[Math.floor(first/3)]===!!backAvailable?.[f])id=indices[first];
   if(id>=0&&useFaceOwner&&packedVertices[id*stride+19]!==faceOwner)id=-1;
   if(id<0){const p=v*3,u=v*2,s=v*4;
    const row=[positions[p],positions[p+1],positions[p+2],uv[u],uv[u+1],skinIds[s],skinIds[s+1],skinIds[s+2],skinIds[s+3],skinWeights[s],skinWeights[s+1],skinWeights[s+2],skinWeights[s+3],observed,v,semanticOwners[v],backUV?backUV[i*2]:uv[u],backUV?backUV[i*2+1]:uv[u+1],backAvailable?.[f]?1:0];
    if(useFaceOwner)row.push(faceOwner);
    if(faceIds){
     row.push(Math.floor(i/3)+1);
     id=gpuVertexCount++;packedVertices.set(row,id*stride);
    }else if(streamedBack){
     // World streams already keep each input vertex's dynamic identity. Only
     // its front visibility and per-corner back material can create variants.
     if(first<0){id=gpuVertexCount++;sourceCorners[slot]=i;packedVertices.set(row,id*stride);}
     else{const key=[v,observed,...row.slice(16)].join(',');id=vertexIds.get(key);if(id===undefined){id=gpuVertexCount++;vertexIds.set(key,id);packedVertices.set(row,id*stride);}}
    }else if(vertexIds){
     const key=row.slice(0,14).concat(row[15],row.slice(16)).join(',')+(morphSignatures.get(v)||'')+(sleeves?.membership[v]?'|ring:'+sleeves.membership[v]:'')+(streamed?'|stream:'+v:'')+(alternate?'|front:'+alternate[v*3]+','+alternate[v*3+1]+','+alternate[v*3+2]:'');
     id=vertexIds.get(key);if(id===undefined){id=gpuVertexCount++;vertexIds.set(key,id);packedVertices.set(row,id*stride);}
    }else{id=gpuVertexCount++;packedVertices.set(row,id*stride);}
    if(!backUV)sourceCorners[slot]=id;
   }indices[i]=id;
   if((i&255)===0&&performance.now()>=deadline)await yieldPreparation();
  }
  // Keep face order. Split underpainted corners without losing the canonical
  // vertex ID that indexes morph deltas and streamed positions.
  const underpaintCoordinates=underpaint?new Float32Array((gpuVertexCount+underpaintCorners)*3):null;
  if(underpaint){
   for(let layer=0;layer<underpaint.layers.length;layer++){
    for(const{face,uv:corners}of underpaint.layers[layer].faces){
     for(let i=0;i<3;i++){
      const corner=3*face+i,base=indices[corner]*stride,index=gpuVertexCount++;
      packedVertices.copyWithin(index*stride,base,base+stride);
      packedVertices[index*stride+14]=triangles[corner];
      underpaintCoordinates.set([corners[i][0],corners[i][1],layer+1],index*3);
      indices[corner]=index;
     }
     if(performance.now()>=deadline)await yieldPreparation();
    }
   }
  }
  const expanded=packedVertices.subarray(0,gpuVertexCount*stride);vertexIds?.clear();morphSignatures.clear();
  const sleeveIndices=sleeves?new Float32Array(gpuVertexCount):null;
  if(sleeves)for(let i=0;i<gpuVertexCount;i++)sleeveIndices[i]=sleeves.membership[expanded[stride*i+14]];
  measured('scene-packing',phaseStart,'cooperative');
  const vertex=`#version 300 es
precision highp float;
${sleeves?`layout(location=10)in float sleeveIndex;
uniform mat3x4 sleeveTransforms[${sleeves.count}];uniform bool sleeveActive;`:''}
layout(location=0)in vec3 position;layout(location=1)in vec2 uv;
layout(location=2)in vec4 joints;layout(location=3)in vec4 weights;layout(location=4)in float known;layout(location=5)in float vertexId;
layout(location=6)in float ownerId;layout(location=7)in vec2 backUV;layout(location=8)in float backKnown;
${weightAssignments?'out vec3 visibleWeights;':''}
${useFaceOwner?'layout(location=11)in float materialOwnerId;flat out float materialOwner;':''}
${alternate?'layout(location=13)in vec3 canonicalElevationChart;out vec2 facingPaintUV;flat out float facingPaintCutoff;':''}
${faceIds?'layout(location=12)in float triangleCode;flat out highp uint faceCode;':''}
${underpaint?`layout(location=9)in vec3 underpaintCoordinates;
out vec2 underpaintUV;flat out int underpaintLayer;`:''}
uniform mat4 jointMatrices[${jointCount}];uniform vec3 jointRest[${jointCount}];uniform mat4 rootMatrix;uniform vec2 imageSize;uniform vec4 viewBox;uniform float yaw;
uniform highp sampler2DArray morphDeltas;uniform float morphWeights[${morphCount}];uniform int morphWidth;
${streamed?'uniform highp sampler2D worldPoints;':''}
 ${directional?`
uniform vec2 directionalBasis;
uniform vec4 directionalBounds;
uniform float directionalFade;
out vec2 directionalUV;
${registeredSurfaceAlpha?"out vec3 surfaceMotion;":""}
${depthBands.length?'uniform vec3 depthView;out vec2 referenceSample;':''}
${raisedBand?'out float raisedSide;':''}
out float directionalEligibility;
`:''}
out vec2 sourceUV;out vec2 backSourceUV;flat out float observed;flat out float backObserved;flat out float semanticOwner;
void main(){vec3 morphed=position;int id=int(vertexId);for(int channel=0;channel<${morphCount};channel++)morphed+=texelFetch(morphDeltas,ivec3(id%morphWidth,id/morphWidth,channel),0).xyz*morphWeights[channel];vec4 p=${streamed?'vec4(texelFetch(worldPoints,ivec2(id%'+worldWidth+',id/'+worldWidth+'),0).xyz,1.0)':'vec4(0.0)'};${worldMorph?'for(int k=0;k<4;k++){int j=int(joints[k]);p.xyz+=weights[k]*(mat3(jointMatrices[j])*(morphed-position));}':streamed?'':'for(int k=0;k<4;k++){int j=int(joints[k]);p+=weights[k]*(jointMatrices[j]*vec4(morphed-jointRest[j],1.0));}'}
 ${sleeves?'if(sleeveActive&&sleeveIndex>0.0)p.xyz=vec4(morphed,1.0)*sleeveTransforms[int(sleeveIndex)-1];':''}
 ${registeredSurfaceAlpha?"surfaceMotion=p.xyz-position;":""}
 p=rootMatrix*p;
 ${weightAssignments?`visibleWeights=vec3(0.0);for(int k=0;k<4;k++){${weightAssignments}}`:''}
 ${useFaceOwner?'materialOwner=materialOwnerId;':''}
 ${alternate?'facingPaintUV=canonicalElevationChart.xy;facingPaintCutoff=canonicalElevationChart.z;':''}
 ${faceIds?'faceCode=uint(triangleCode);':''}
 vec3 center=vec3((imageSize-1.0)*0.5,0.0);vec3 q=p.xyz-center;float c=cos(yaw),s=sin(yaw);q=vec3(c*q.x+s*q.z,q.y,-s*q.x+c*q.z)+center;
 ${directional?`
 directionalUV=vec2(-1.0);
 directionalEligibility=0.0;
 ${raisedBand?`raisedSide=position.x-0.5*(jointRest[${raisedBand.handJoints[0]}].x+jointRest[${raisedBand.handJoints[1]}].x);`:''}
 {
  vec2 projected=vec2(center.x+dot(directionalBasis,position.xz-center.xz),position.y)+0.5;
  directionalUV=(projected-directionalBounds.xy)/(directionalBounds.zw-directionalBounds.xy);
  ${depthBands.length?`vec2 restXZ=position.xz-center.xz;
  float referenceX=center.x+dot(depthView.xy,restXZ)+0.5;
  referenceSample=vec2((referenceX-directionalBounds.x)/(directionalBounds.z-directionalBounds.x),dot(vec2(-depthView.y,depthView.x),restXZ));`:''}
  float excludedWeight=0.0;
  ${directional.excludedJoints.length?`
  for(int i=0;i<4;i++){
   int joint=int(joints[i]);
   if(${directional.excludedJoints.map(index=>'joint=='+index).join('||')})excludedWeight+=weights[i];
  }`:''}
  directionalEligibility=1.0-smoothstep(0.05,0.55,excludedWeight);
  ${excludedOwners.length?`if(${excludedOwners.map(n=>'materialOwnerId=='+n+'.0').join('||')})directionalEligibility=0.0;`:''}
 }
 `:''}
 gl_Position=vec4((q.x+0.5-viewBox.x)/(viewBox.z-viewBox.x)*2.0-1.0,1.0-(q.y+0.5-viewBox.y)/(viewBox.w-viewBox.y)*2.0,-q.z/(max(imageSize.x,imageSize.y)*4.0),1.0);sourceUV=uv;backSourceUV=backUV;observed=known;backObserved=backKnown;semanticOwner=ownerId;
 ${underpaint?'underpaintUV=underpaintCoordinates.xy;underpaintLayer=int(underpaintCoordinates.z);':''}}`;
  const angularRows=directional?Math.ceil(directional.sampleCount/directional.columns):0;
  const colorTileHeight=directional?directional.tileSize[1]+(lidBand?lidBand.height*lidBand.steps:0)
    +4*(gazeBand?.height??0)+(raisedBand?.height??0):0;
  let atlasHeight=colorTileHeight*angularRows;
  const alignViews=correspondences.map(({fromSample,outerBox,innerBox,displacement})=>{
   return `if(lower==${fromSample}){
    vec2 edge=smoothstep(vec2(${outerBox.slice(0,2)}),vec2(${innerBox.slice(0,2)}),localPixel)
      *(1.0-smoothstep(vec2(${innerBox.slice(2)}),vec2(${outerBox.slice(2)}),localPixel));
    float weight=edge.x*edge.y;
    shift+=weight*vec2(${displacement});totalWeight+=weight;
   }`;
  }).join('\n');
  const materialBlendGLSL=viewMaterialBlend?(() => {
   const {outerBox,innerBox,displacementRows,coverageRange,keyRanges,phaseFeather,samples}=viewMaterialBlend;
   const ramp=([low,high],value)=>`smoothstep(${low.toExponential(12)},${high.toExponential(12)},${value})`;
   const features=['color.r','color.g','color.r-color.b','color.g-color.b','color.b-color.r'];
   const mask=`float directionalMaterialKey(vec3 color){return ${keyRanges.map((pair,i)=>ramp(pair,features[i])).join('*')};}`;
   const sampleShift=samples.map(({fromSample,horizontalShift})=>
    `if(lower==${fromSample})horizontalShift=${horizontalShift.toExponential(12)};`).join('\n');
   const mixLayer=`
    float horizontalShift=0.0;
    ${sampleShift}
    if(horizontalShift!=0.0&&phase>0.0&&phase<1.0){
     vec2 local=directionalUV*tileSize;
     vec2 limits=smoothstep(vec2(${outerBox.slice(0,2)}),vec2(${innerBox.slice(0,2)}),local)*
       (1.0-smoothstep(vec2(${innerBox.slice(2)}),vec2(${outerBox.slice(2)}),local));
     if(limits.x*limits.y>0.0&&atlasInk.a>.5){
      vec2 shift=vec2(horizontalShift*${ramp(displacementRows,'local.y')}/tileSize.x,0.0);
      vec4 movedFirst=filterDirectionalTile(lower,firstUV-phase*shift,footX,footY);
      vec4 movedSecond=filterDirectionalTile(upper,secondUV+(1.0-phase)*shift,footX,footY);
      vec3 firstColor=first.rgb/max(.001,first.a),secondColor=second.rgb/max(.001,second.a);
      vec3 firstMaterial=movedFirst.rgb/max(.001,movedFirst.a),secondMaterial=movedSecond.rgb/max(.001,movedSecond.a);
      vec2 weights=vec2(1.0-phase,phase);
      vec2 paint=weights*vec2(directionalMaterialKey(firstMaterial)*movedFirst.a,
                              directionalMaterialKey(secondMaterial)*movedSecond.a);
      vec2 backing=weights*vec2((1.0-smoothstep(.03,.58,directionalMaterialKey(firstColor)))*first.a,
                                (1.0-smoothstep(.03,.58,directionalMaterialKey(secondColor)))*second.a);
      float paintWeight=paint.x+paint.y,backingWeight=backing.x+backing.y;
      vec3 behind=(backing.x*firstColor+backing.y*secondColor)/max(.001,backingWeight);
      behind=mix(atlasInk.rgb/atlasInk.a,behind,smoothstep(.001,.085,backingWeight));
      vec3 feature=(paint.x*firstMaterial+paint.y*secondMaterial)/max(.001,paintWeight);
      vec3 blended=mix(behind,feature,${ramp(coverageRange,'paintWeight')});
      float fade=${ramp([0,phaseFeather],'phase')}*${ramp([0,phaseFeather],'1.0-phase')};
      atlasInk.rgb=mix(atlasInk.rgb,blended*atlasInk.a,fade*limits.x*limits.y);
     }
    }`;
   return {mask,mixLayer};
  })():null;
  const featheredDepth=depthBands.some(band=>band.bottomFeatherRows>0);
  const cutoutRules=cutouts.map(({owners,top,height,facing})=>{
   const surfaces=owners.map(owner=>'semanticOwner=='+owner+'.0').join('||');
   const side=facing==='both'?'':facing==='back'?'&&!gl_FrontFacing':'&&gl_FrontFacing';
   return `if((${surfaces})${side}&&directionalUV.y*tileSize.y>=${top}.0&&directionalUV.y*tileSize.y<${top+height}.0){${coverageWitness?`coverageReport(10u,ink.a);return;`:`discard;`}}`;
  }).join('\n');
  const depthComparisons=depthBands.map(band=>{
   const offset=atlasHeight;
   atlasHeight+=band.height*angularRows;
   const owners=band.owners.map(owner=>'semanticOwner=='+owner+'.0').join('||');
   const end=band.top+band.height;
   const hide=band.bottomFeatherRows?`depthCoverage=min(depthCoverage,
      smoothstep(${end-band.bottomFeatherRows}.0,${end}.0,directionalUV.y*float(size.y)));
     if(depthCoverage<=0.0){${coverageWitness?`coverageReport(7u,ink.a);return;`:`discard;`}}`:(coverageWitness?`coverageReport(7u,ink.a);return;`:'discard;');
   return `if((${owners})&&pixel.y>=${band.top}&&pixel.y<${band.top+band.height}){
    ivec2 coord=ivec2(tile.x*size.x+pixel.x,${offset}+tile.y*${band.height}+pixel.y-${band.top});
    vec4 nearest=texelFetch(directionalAtlas,coord,0);
    float encoded=round(nearest.r*255.0)*256.0+round(nearest.g*255.0);
    float depth=(encoded/32767.5-1.0)*${directional.surfaceDepthRadius.toExponential(12)};
    if(nearest.a>0.5&&referenceSample.y<depth-${band.tolerance.toExponential(12)}){${hide}}
   }`;
  }).join('\n');
  const fragment=`#version 300 es
precision highp float;uniform sampler2D paint;${coverage?'uniform float inferredCoverageWeight;':''}${palmMaterials?'uniform vec3 palmMaterial;':''}${upperArms?'uniform float faceMaskOwner;':''}in vec2 sourceUV;in vec2 backSourceUV;flat in float observed;flat in float backObserved;flat in float semanticOwner;layout(location=0)out vec4 color;
${separateBack?'uniform sampler2D backPaint;vec4 surfacePaint(vec2 uv,bool reverse){return reverse?texture(backPaint,uv):texture(paint,uv);}':''}
${occlusion?'uniform bool occlusionMask;':''}
${faceIds?'flat in highp uint faceCode;':''}
${coverageWitness?`
void coverageReport(uint reason,float sampledAlpha){
  bool bound=(gl_FrontFacing?observed:backObserved)>0.5;
  gl_FragDepth=gl_FragCoord.z+(!gl_FrontFacing?(bound?${backfaceDepthOffset.toExponential(16)}:${unboundBackfaceDepthOffset.toExponential(16)}):0.0);
  uint info=(bound&&sampledAlpha>=0.5/255.0?128u:0u)+reason+(!gl_FrontFacing?64u:0u)+(bound&&sampledAlpha>=254.5/255.0?32u:0u)+(sampledAlpha<0.5/255.0?16u:0u);
  highp uint value=${coverageWitness===2?'uint(round(clamp(gl_FragDepth,0.0,1.0)*16777215.0))':'faceCode'};
  color=vec4(float(value&255u),float((value>>8u)&255u),float((value>>16u)&255u),float(info))/255.0;
}`:''}

${materialMasks.map((mask,index)=>mask?'uniform highp sampler2D materialMask'+index+';':'').join(' ')}
${materialIds?'bool auditPaintAdjusted=false;':''}
${weightAssignments?'in vec3 visibleWeights;':''}
${revealedSurface?'uniform bool drawingRevealedSurface;':''}
${liningRange?'uniform bool drawingLining;':''}
${resolveBacking?'uniform sampler2D coverageImage;uniform bool hasCoverageImage;':''}
${backingOwners.length?'uniform bool opaqueBackingPass;':''}
${obliqueContact?'uniform bool obliqueContactPaint;':''}
${underpaint?`uniform sampler2D underpaintAtlas;
uniform float underpaintWeights[${underpaintWeightCount}];
in vec2 underpaintUV;flat in int underpaintLayer;`:''}
uniform vec4 eyeIris[${eyeCount}],eyeWhite[${eyeCount}];uniform vec2 eyeTravel[${eyeCount}],eyeOpening[${Math.max(1,eyeOpenings.length/2)}];uniform ivec2 eyeRanges[${eyeCount}];uniform float eyeOwner[${eyeCount}],eyeWideWeights[${eyeCount}];uniform vec2 eyeGaze[${eyeCount}];
struct FaceMaterial{vec4 lidRegions[2];vec3 lidSkinColor;float lidOwner,lidWeight;vec4 blushRegions[2],mouthRegion,mouthSampleRect;vec3 blushColor;vec2 faceMaterialWeights,mouthSkinOffset;float blushOwner,mouthOwner;};uniform FaceMaterial faceGroups[${groups.length}];
${groups.map((_,i)=>'uniform sampler2D mouthPaint'+i+';').join('\n')}
${lidImages.map((image,i)=>image?'uniform sampler2D lidPaint'+i+';':'').join('\n')}
 ${directional?`
uniform highp sampler2D directionalAtlas;
${useFaceOwner?'flat in float materialOwner;':''}
${flow?'uniform highp sampler2D viewFlow;':''}
${cutoutMask?`uniform highp sampler2D cutoutAtlas;
${cutoutOverlay?'uniform float cutoutGain;':''}
vec2 cutoutAt(int view,vec2 uv){
 vec2 pixel=uv*vec2(${directional.tileSize});
 pixel.y-=${cutoutMask.top}.0;
 vec2 size=vec2(${directional.tileSize[0]}.0,${cutoutMask.height}.0);
 if(any(lessThan(pixel,vec2(0.0)))||any(greaterThanEqual(pixel,size)))return vec2(0.0);
 vec2 origin=vec2(view%${directional.columns},view/${directional.columns})*size;
 return texture(cutoutAtlas,(origin+clamp(pixel,vec2(.5),size-.5))/vec2(textureSize(cutoutAtlas,0))).rg;
}`:''}
uniform float directionalFade,directionalSample;
${registeredSurfaceAlpha?"uniform vec4 directionalBounds;uniform vec2 directionalBasis;":""}
in vec2 directionalUV;
${registeredSurfaceAlpha?"in vec3 surfaceMotion;":""}
${raisedBand?'in float raisedSide;uniform vec2 raisedWeights;':''}
in float directionalEligibility;
${depthBands.length?'uniform vec3 depthView;in vec2 referenceSample;':''}
${lidBand||gazeBand?`
vec3 bandColor(float start,float top,float stripHeight,ivec2 tile,vec2 local){
 float origin=${Math.ceil(directional.sampleCount/directional.columns)}.0*start;
 vec2 pixel=vec2(float(tile.x)*${directional.tileSize[0]}.0+local.x,
                 origin+float(tile.y)*stripHeight+clamp(local.y-top,0.5,stripHeight-0.5));
 return texture(directionalAtlas,pixel/vec2(textureSize(directionalAtlas,0))).rgb;
}`:''}
${gazeBand?'uniform vec2 directionalGaze;':''}
${lidBand?`
uniform float directionalClosure;
vec3 lidPhase(int step,ivec2 tile,vec2 local,vec4 openInk){
 if(step==0)return openInk.rgb;
 return openInk.a*bandColor(${directional.tileSize[1]}.0+float(step-1)*${lidBand.height}.0,${lidBand.top}.0,${lidBand.height}.0,tile,local);
}`:''}
${materialBlendGLSL?.mask??''}
vec4 sampleDirectionalTile(int index,vec2 uv){
 ivec2 tile=ivec2(index%${directional.columns},index/${directional.columns});
 vec2 size=vec2(${directional.tileSize.join(',')});
 vec2 local=clamp(uv*size,vec2(0.5),size-0.5);
 vec2 pixel=vec2(tile)*size+local;
 vec4 ink=texture(directionalAtlas,pixel/vec2(textureSize(directionalAtlas,0)));
 ${gazeBand?`
 if(any(notEqual(directionalGaze,vec2(0.0)))&&local.y>=${gazeBand.top}.0&&local.y<${gazeBand.top+gazeBand.height}.0){
  float origin=${directional.tileSize[1]+(lidBand?lidBand.height*lidBand.steps:0)}.0;
  float top=${gazeBand.top}.0,height=${gazeBand.height}.0;
  vec3 horizontal=bandColor(origin+(directionalGaze.x<0.0?0.0:height),top,height,tile,local);
  vec3 vertical=bandColor(origin+(directionalGaze.y<0.0?2.0:3.0)*height,top,height,tile,local);
  vec2 weights=abs(directionalGaze)/max(1.0,abs(directionalGaze.x)+abs(directionalGaze.y));
  ink.rgb=ink.rgb*(1.0-weights.x-weights.y)+ink.a*(weights.x*horizontal+weights.y*vertical);
 }`:''}
 ${lidBand?`
 if(directionalClosure>0.0&&local.y>=${lidBand.top}.0&&local.y<${lidBand.top+lidBand.height}.0){
  float phase=directionalClosure*${lidBand.steps}.0;
  int lower=int(floor(phase));
  ink.rgb=mix(lidPhase(lower,tile,local,ink),lidPhase(min(lower+1,${lidBand.steps}),tile,local,ink),fract(phase));
 }`:''}
 ${raisedBand?`
 float weight=raisedSide<0.0?raisedWeights.x:raisedWeights.y;
 if(weight>0.0&&local.y>=${raisedBand.top}.0&&local.y<${raisedBand.top+raisedBand.height}.0){
  float start=${Math.ceil(directional.sampleCount/directional.columns)*(directional.tileSize[1]+(lidBand?lidBand.height*lidBand.steps:0)+(gazeBand?4*gazeBand.height:0))}.0;
  pixel.y=start+float(tile.y)*${raisedBand.height}.0+clamp(local.y-${raisedBand.top}.0,0.5,${raisedBand.height}.0-0.5);
  vec4 alternate=texture(directionalAtlas,pixel/vec2(textureSize(directionalAtlas,0)));
  vec4 exposed=mix(ink,alternate,weight);
  // A nearly transparent new surface would still write depth over opaque cloth behind it.
  if(ink.a>1.0/255.0||exposed.a>=32.0/255.0)ink=exposed;
 }`:''}
 return ink;
}
vec4 filterDirectionalTile(int tile,vec2 uv,vec2 dx,vec2 dy){
 if(all(equal(dx,vec2(0.0)))&&all(equal(dy,vec2(0.0))))return sampleDirectionalTile(tile,uv);
 return 0.25*(sampleDirectionalTile(tile,uv-dx-dy)+sampleDirectionalTile(tile,uv+dx-dy)
              +sampleDirectionalTile(tile,uv-dx+dy)+sampleDirectionalTile(tile,uv+dx+dy));
}
 `:''}
${lidImages.some(Boolean)?`
vec4 paintedLid(sampler2D strip,vec2 q,float weight,float samples){
 vec2 dims=vec2(textureSize(strip,0));
 float rows=dims.y/samples,phase=clamp(weight,0.0,1.0)*(samples-1.0);
 float lower=floor(phase),upper=min(lower+1.0,samples-1.0);
 vec2 pixel=vec2(0.5)+q*vec2(dims.x-1.0,rows-1.0);
 vec4 a=texture(strip,(pixel+vec2(0.0,lower*rows))/dims);
 vec4 b=texture(strip,(pixel+vec2(0.0,upper*rows))/dims);
 return mix(a,b,fract(phase));
}
`:''}
bool aperture(vec2 p,int eye){ivec2 span=eyeRanges[eye];bool inside=false;int j=span.y-1;for(int k=0;k<${maxEyePoints};k++){if(k>=span.y)break;vec2 a=eyeOpening[span.x+k],b=eyeOpening[span.x+j];if((a.y>p.y)!=(b.y>p.y)){float crossX=(b.x-a.x)*(p.y-a.y)/(b.y-a.y)+a.x;if(p.x<crossX)inside=!inside;}j=k;}return inside;}
${filteredOwners.length?`
vec3 filterMaterial(vec4 center,vec2 uv,vec2 dx,vec2 dy${separateBack?',bool reverse':''}){
 vec2 size=vec2(${separateBack?'reverse?textureSize(backPaint,0):textureSize(paint,0)':'textureSize(paint,0)'});
 float footprint=max(length(dx*size),length(dy*size));
 float strength=clamp((footprint-1.0)*0.5,0.0,1.0);
 if(strength==0.0||center.a==0.0)return center.rgb;
 ${materialIds?'auditPaintAdjusted=true;':''}
 vec3 sum=center.rgb*center.a*4.0;
 float weight=center.a*4.0;
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
  if(i==0&&j==0)continue;
  vec4 sampleInk=${separateBack?'surfacePaint(uv+0.4*(float(i)*dx+float(j)*dy),reverse)':'texture(paint,uv+0.4*(float(i)*dx+float(j)*dy))'};
  float amount=sampleInk.a*(i==0||j==0?2.0:1.0);
  sum+=sampleInk.rgb*amount;
  weight+=amount;
 }
 return mix(center.rgb,sum/weight,strength);
}`:''}
vec4 applyGaze(vec2 lookupUV,vec4 ink){
 for(int eye=0;eye<${eyeCount};eye++){vec2 gaze=eyeGaze[eye];float eyeWide=eyeWideWeights[eye];if(dot(abs(gaze),vec2(1.0))<=0.000001&&eyeWide<=0.000001)continue;if(eyeRanges[eye].y<3||semanticOwner!=eyeOwner[eye]||!aperture(lookupUV,eye))continue;vec2 original=(lookupUV-eyeIris[eye].xy)/eyeIris[eye].zw,from=lookupUV-gaze*eyeTravel[eye],shifted=(from-eyeIris[eye].xy)/(eyeIris[eye].zw*(1.0-eyeWide*0.18));bool originalIris=dot(original,original)<1.0,movedIris=dot(shifted,shifted)<1.0&&aperture(from,eye);if(originalIris||movedIris){${materialIds?'auditPaintAdjusted=true;':''}vec3 rgb=eyeWhite[eye].rgb;if(movedIris)rgb=texture(paint,eyeIris[eye].xy+(from-eyeIris[eye].xy)/(1.0-eyeWide*0.18)).rgb;ink=vec4(rgb,ink.a);}}
return ink;}
vec4 sampleEyePaint(vec2 lookupUV){return applyGaze(lookupUV,texture(paint,lookupUV));}
${resolveBacking?`vec4 overBacking(vec4 front){
 if(!hasCoverageImage||front.a>=1.0)return front;
 vec4 behind=texelFetch(coverageImage,ivec2(gl_FragCoord.xy),0);
 float through=behind.a*(1.0-front.a);
 if(through<=0.0)return front;
 return vec4(${faceIds?'(front.a>=through?front.rgb:behind.rgb)':'(front.rgb*front.a+behind.rgb*through)/(front.a+through)'},front.a+through);
}`:''}
${alternate?'in vec2 facingPaintUV;flat in float facingPaintCutoff;uniform float canonicalElevationFacing;':''}
vec4 applyFrontFaceMaterials(vec2 faceUV,vec4 ink){
${groups.map((group,i)=>(lidImages[i]?` if(faceGroups[${i}].lidWeight>0.0&&semanticOwner==faceGroups[${i}].lidOwner){
   vec4 box=faceGroups[${i}].lidRegions[0];
   vec2 q=(faceUV-box.xy)/(box.zw-box.xy);
   if(all(greaterThanEqual(q,vec2(0.0)))&&all(lessThanEqual(q,vec2(1.0)))){
     vec4 lidInk=paintedLid(lidPaint${i},q,faceGroups[${i}].lidWeight,${group.materials.eyelidClose.samples}.0);
     ${materialIds?'if(lidInk.a>0.0)auditPaintAdjusted=true;':''}ink.rgb=ink.rgb*(1.0-lidInk.a)+lidInk.rgb;
   }
 }
`:` if(faceGroups[${i}].lidWeight>0.0&&semanticOwner==faceGroups[${i}].lidOwner&&(${eyes.map((eye,j)=>(eye.actorPrefix??"")===(groups[i].actorPrefix??"")?"aperture(faceUV,"+j+")":null).filter(Boolean).join("||")||"false"})){for(int i=0;i<2;i++){vec4 box=faceGroups[${i}].lidRegions[i];vec2 q=(faceUV-box.xy)/(box.zw-box.xy);if(all(greaterThanEqual(q,vec2(0.0)))&&all(lessThanEqual(q,vec2(1.0)))){${group.materials.eyelidClose?.renderMode==='source-compression-v1'?`float closure=faceGroups[${i}].lidWeight;float scale=1.0-0.985*closure;float sampleY=0.18+(q.y-0.18)/scale;if(q.y>0.18){${materialIds?'auditPaintAdjusted=true;':''}if(sampleY<=1.0){vec2 lidUV=vec2(faceUV.x,mix(box.y,box.w,sampleY));ink.rgb=sampleEyePaint(lidUV).rgb;}else{ink.rgb=faceGroups[${i}].lidSkinColor;}}`:`float cover=smoothstep(0.65,0.98,faceGroups[${i}].lidWeight)*smoothstep(0.18,0.38,q.y);${materialIds?'if(cover>0.0)auditPaintAdjusted=true;':''}ink.rgb=mix(ink.rgb,faceGroups[${i}].lidSkinColor,cover);`}}}}`)+`
 if(faceGroups[${i}].faceMaterialWeights.x>0.0&&semanticOwner==faceGroups[${i}].blushOwner){for(int i=0;i<2;i++){vec4 box=faceGroups[${i}].blushRegions[i];vec2 q=(faceUV-box.xy)/(box.zw-box.xy)*2.0-1.0;float mask=max(0.0,1.0-dot(q,q));${materialIds?'if(mask>0.0)auditPaintAdjusted=true;':''}ink.rgb=mix(ink.rgb,faceGroups[${i}].blushColor,mask*mask*faceGroups[${i}].faceMaterialWeights.x*0.5);}}
 if(faceGroups[${i}].faceMaterialWeights.y>0.0&&semanticOwner==faceGroups[${i}].mouthOwner){float open=faceGroups[${i}].faceMaterialWeights.y*(2.0-faceGroups[${i}].faceMaterialWeights.y);vec2 q=(faceUV-faceGroups[${i}].mouthRegion.xy)/(faceGroups[${i}].mouthRegion.zw-faceGroups[${i}].mouthRegion.xy);if(all(greaterThanEqual(q,vec2(0.0)))&&all(lessThanEqual(q,vec2(1.0)))){vec2 centered=(q-0.5)*vec2(1.0,1.0/max(open,0.001))+0.5;if(centered.y>=0.0&&centered.y<=1.0){vec4 lip=texture(mouthPaint${i},mix(faceGroups[${i}].mouthSampleRect.xy,faceGroups[${i}].mouthSampleRect.zw,centered));float edge=1.0-smoothstep(0.7,1.0,length(q*2.0-1.0));vec3 skin=texture(paint,faceUV+faceGroups[${i}].mouthSkinOffset).rgb;${materialIds?'if(edge>0.0)auditPaintAdjusted=true;':''}ink.rgb=mix(ink.rgb,skin,edge*open);ink.rgb=mix(ink.rgb,lip.rgb,lip.a*open);}}}
`).join('\n')}
 return ink;
}
${repairMatte?`layout(location=1)out vec4 matteOwner;
uniform sampler2D matteEvidence;
uniform bool repairMattePass;
bool supportsMatteRepair(){
 ivec2 p=ivec2(gl_FragCoord.xy);
 ivec2 size=textureSize(matteEvidence,0);
 if(any(lessThan(p,ivec2(1)))||any(greaterThanEqual(p,size-1)))return false;
 if(texelFetch(matteEvidence,p,0).a>0.0)return false;
 uint owner=uint(materialOwner+1.0);
 vec4 expected=vec4(float(owner&255u),float((owner>>8u)&255u),float(owner>>16u),255.0)/255.0;
 for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
  if((x!=0||y!=0)&&texelFetch(matteEvidence,p+ivec2(x,y),0)!=expected)return false;
 }
 return true;
}`:''}
void main(){
${repairMatte?'matteOwner=vec4(0.0,0.0,0.0,0.5);bool matteRejected=false;':''}
${materialIds?'uint materialState=0u;':''}
${directional?`
 // Filter in tile coordinates so a screen pixel cannot pull from an adjacent pose or eye strip.
 vec2 tileSize=vec2(${directional.tileSize.join(',')});
 vec2 dx=dFdx(directionalUV),dy=dFdy(directionalUV);
 vec2 footX=dx*(0.25*clamp(length(dx*tileSize)-1.0,0.0,1.0));
 vec2 footY=dy*(0.25*clamp(length(dy*tileSize)-1.0,0.0,1.0));`:''}
${separateBack?'bool reverse=!gl_FrontFacing&&backObserved>0.5;':''}
${filteredOwners.length?`vec2 paintUV=${separateBack?'reverse?backSourceUV:sourceUV':'gl_FrontFacing?sourceUV:backSourceUV'};
 vec2 paintDx=dFdx(paintUV),paintDy=dFdy(paintUV);`:''}
${upperArms?`if(faceMaskOwner>0.0 && semanticOwner!=faceMaskOwner){${coverageWitness?`coverageReport(8u,0.0);return;`:`discard;`}}`:''}
 ${filteredOwners.length?`vec4 ink=${separateBack?'surfacePaint(paintUV,reverse)':'texture(paint,paintUV)'};
 if(${filteredOwners.map(owner=>'semanticOwner=='+owner+'.0').join('||')})ink.rgb=filterMaterial(ink,paintUV,paintDx,paintDy${separateBack?',reverse':''});
 if(gl_FrontFacing)ink=applyGaze(sourceUV,ink);`:separateBack?
 'vec4 ink=gl_FrontFacing?sampleEyePaint(sourceUV):surfacePaint(reverse?backSourceUV:sourceUV,reverse);':
 'vec4 ink=gl_FrontFacing?sampleEyePaint(sourceUV):texture(paint,backSourceUV);'}
 ${revealedSurface||liningRange?`if(${[revealedSurface&&'drawingRevealedSurface',liningRange&&'drawingLining'].filter(Boolean).join('||')}){
  float opacity=ink.a*inferredCoverageWeight;
  ${revealedSurface?'if(drawingRevealedSurface)opacity*=raisedSide<0.0?raisedWeights.x:raisedWeights.y;':''}
  if(opacity<0.5/255.0){${coverageWitness?`coverageReport(2u,ink.a);return;`:`discard;`}}
  ${coverageWitness?`discard;`:``}
  color=vec4(ink.rgb,opacity);
  ${materialIds?'materialState=4u;':''}
  ${auditColor}
  ${viewLining?'color=overBacking(color);':''}
  gl_FragDepth=gl_FragCoord.z+(!gl_FrontFacing?${backfaceDepthOffset.toExponential(16)}:0.0);
  return;
 }`:''}
${palmMaterials?`if(palmMaterial.z>0.0${separateBack?'&&!reverse':''}){
 vec2 uv=${separateBack?'sourceUV':'gl_FrontFacing?sourceUV:backSourceUV'};
 vec4 poseInk=texture(paint,uv+palmMaterial.xy/vec2(textureSize(paint,0)));
 float a=mix(ink.a,poseInk.a,palmMaterial.z);
 if(a<=0.0){${coverageWitness?`coverageReport(3u,ink.a);return;`:`discard;`}}
 ${coverageWitness?`if(a<0.5/255.0){coverageReport(12u,ink.a);return;}discard;`:``}
 color=vec4(mix(ink.rgb*ink.a,poseInk.rgb*poseInk.a,palmMaterial.z)/a,a);
 ${materialIds?'materialState=4u;':''}
 ${auditColor}
 ${resolveBacking?'color=overBacking(color);':''}
 gl_FragDepth=gl_FragCoord.z+(!gl_FrontFacing?${backfaceDepthOffset.toExponential(16)}:0.0);
 return;
}`:''}${directional?.matte?'':`if(ink.a==0.0){${coverageWitness?`coverageReport(1u,ink.a);return;`:`discard;`}}`}
if(gl_FrontFacing){
 ink=applyFrontFaceMaterials(sourceUV,ink);
 ${alternate?`if(facingPaintUV.x>=0.0 && canonicalElevationFacing>facingPaintCutoff+0.0000008){
   float weight=smoothstep(facingPaintCutoff+0.0000008,1.0,canonicalElevationFacing);
   vec4 canonical=texture(paint,facingPaintUV);
   ${filteredOwners.length?`if(${filteredOwners.map(owner=>'semanticOwner=='+owner+'.0').join('||')})
     canonical.rgb=filterMaterial(canonical,facingPaintUV,dFdx(facingPaintUV),dFdy(facingPaintUV)${separateBack?',false':''});`:''}
   canonical=applyFrontFaceMaterials(facingPaintUV,applyGaze(facingPaintUV,canonical));
   ink.rgb=mix(ink.rgb,canonical.rgb,weight);
 }`:''}
 }
 // Prefer the source front at quantized silhouette ties; unsupplied sides stay unknown.
 bool bound=(gl_FrontFacing?observed:backObserved)>0.5${obliqueContact&&!backUV?'||obliqueContactPaint':''};
 gl_FragDepth=gl_FragCoord.z+(!gl_FrontFacing?(bound?${backfaceDepthOffset.toExponential(16)}:${unboundBackfaceDepthOffset.toExponential(16)}):0.0);
 color=bound?ink:vec4(1.0,0.0,1.0,ink.a);
 ${materialIds?`if(!bound)materialState=1u;
  else{
   vec2 coverageMark=gl_FrontFacing?${materialMasks[0]?'texture(materialMask0,sourceUV).rg':'vec2(0.0)'}:${materialMasks[1]?'texture(materialMask1,backSourceUV).rg':'vec2(0.0)'};
   // A label records the same registered footprint as its paint. More
   // complex paths without a matching mask stay explicitly unassessed.
   if(auditPaintAdjusted)coverageMark=vec2(0.0);
   materialState=coverageMark.r>0.5/255.0?2u:coverageMark.g>=1.0-0.5/255.0?3u:0u;
  }`:''}
 ${directional?`
 float amount=${obliqueContact?'obliqueContactPaint?0.0:':''}((gl_FrontFacing?observed:backObserved)>0.5?directionalFade:1.0)*directionalEligibility;
 if(amount>0.0&&all(greaterThanEqual(directionalUV,vec2(0.0)))&&all(lessThanEqual(directionalUV,vec2(1.0)))){
  ${featheredDepth?'float depthCoverage=1.0;':''}
  ${depthBands.length?`ivec2 size=ivec2(${directional.tileSize.join(',')});
  // Compare both coordinates and depth in the camera that baked this tile.
  if(referenceSample.x>=0.0&&referenceSample.x<=1.0){
   ivec2 pixel=clamp(ivec2(floor(vec2(referenceSample.x,directionalUV.y)*vec2(size))),ivec2(0),size-1);
   int view=int(depthView.z);
   ivec2 tile=ivec2(view%${directional.columns},view/${directional.columns});
   ${depthComparisons}
  }`:''}
  int lower=int(floor(directionalSample))%${directional.sampleCount};
  ${alignViews||flow||materialBlendGLSL?'float phase=fract(directionalSample);':''}
  ${alignViews||flow?'vec2 firstShift=vec2(0.),secondShift=vec2(0.);':''}
  ${alignViews?`vec2 localPixel=directionalUV*tileSize,shift=vec2(0.0);float totalWeight=0.0;
  ${alignViews}
  shift/=tileSize*max(1.0,totalWeight);
  firstShift=shift;secondShift=-shift;`:''}
  ${flow?`vec2 fieldSize=vec2(${flowSize});
  vec2 fieldUV=vec2(lower%${directional.columns},lower/${directional.columns})*fieldSize+
               clamp(directionalUV*fieldSize,vec2(0.5),fieldSize-0.5);
  vec4 field=(texture(viewFlow,fieldUV/vec2(textureSize(viewFlow,0)))*255.0-128.0)*
             ${Math.max(.25,Math.max(...directional.tileSize)/1536).toExponential(12)}/tileSize.xyxy;
  ${alignViews?'field*=1.0-min(1.0,totalWeight);':''}
  firstShift+=field.xy;secondShift+=field.zw;`:''}
  int upper=(lower+1)%${directional.sampleCount};
  vec2 firstUV=directionalUV${alignViews||flow?'-phase*firstShift':''};
  vec2 secondUV=directionalUV${alignViews||flow?'-(1.0-phase)*secondShift':''};
  ${cutoutMask?`vec2 masks=mix(cutoutAt(lower,firstUV),cutoutAt(upper,secondUV),fract(directionalSample));
  float cut=(${cutoutMask.owners.map(n=>'materialOwner=='+n+'.0').join('||')})?masks.r:0.0;
  ${cutoutOverlay?`if(${cutoutOverlay.owners.map(n=>'materialOwner=='+n+'.0').join('||')})
   cut=mix(cut,masks.g,cutoutGain);`:''}
  if(cut*amount>${cutoutMask.threshold.toExponential(12)}){${coverageWitness?`coverageReport(6u,ink.a);return;`:`discard;`}}`:''}
  vec4 first=filterDirectionalTile(lower,firstUV,footX,footY);
  vec4 second=filterDirectionalTile(upper,secondUV,footX,footY);
  ${flow&&directional.matte?`
  // Favor the nearer registered view where the warped silhouettes disagree.
  // Blend the premultiplied paint and its coverage with the same weight.
  float coverageDifference=abs(first.a-second.a)/max(1.0/255.0,max(first.a,second.a));
  float silhouetteWeight=smoothstep(0.25,0.75,coverageDifference);
  float viewWeight=mix(phase,smoothstep(0.12,0.88,phase),silhouetteWeight);
  vec4 atlasInk=mix(first,second,viewWeight);`:'vec4 atlasInk=mix(first,second,fract(directionalSample));'}
  ${materialBlendGLSL?.mixLayer??''}
  ${materialIds&&!directional.matte?'if(amount*atlasInk.a>=1.0-0.5/255.0||(materialState==3u&&amount*atlasInk.a>0.5/255.0))materialState=0u;':''}
  ${directional.matte?`
  float baseCoverage=(1.0-amount)*color.a;
  ${materialIds?'if(amount*atlasInk.a>0.5/255.0&&(materialState==3u||baseCoverage<=0.5/255.0))materialState=0u;':''}
  float opacity=baseCoverage+amount*atlasInk.a;
${registeredSurfaceAlpha?`  vec3 premultiplied=baseCoverage*color.rgb+amount*atlasInk.rgb;
  float alpha=opacity;
  ${repairMatte?'bool movedInView=false;':''}
  if(gl_FrontFacing&&observed>1.5){
   // Registered UV owns coverage where skinning moves its independently
   // painted surface beyond a directional tile's pixel footprint.
   vec2 scale=tileSize/(directionalBounds.zw-directionalBounds.xy);
   float texels=length(surfaceMotion*vec3(scale,scale.x));
   // A partial-alpha rescue can write depth and hide a fully drawn face.
   // Replace only projected coverage from an opaque, registered part of
   // the moving surface. The directional sample can still contribute paint.
   // A half-texel shift can expose otherwise completely rejected coverage.
   // Require a full texel before overriding any existing view coverage.
   vec2 projectedMotion=abs(vec2(dot(directionalBasis,surfaceMotion.xz),surfaceMotion.y)*scale);
   ${repairMatte?'movedInView=dot(projectedMotion,projectedMotion)>1.e-8;':''}
   bool movedEnough=texels>=1.0||(max(projectedMotion.x,projectedMotion.y)>=0.5&&alpha<=0.0);
   if(alpha<color.a&&color.a>=254.5/255.0&&movedEnough){
    vec3 surface=(1.0-amount*atlasInk.a)*color.rgb+amount*atlasInk.rgb;
    premultiplied=color.a*surface;
    alpha=color.a;
   }
  }
  if(alpha<=0.0){
   ${repairMatte?`if(repairMattePass&&movedInView&&color.a>=254.5/255.0&&materialOwner>=0.0&&supportsMatteRepair()){
    matteRejected=true;
    alpha=1.0;
    premultiplied=color.rgb;
   }else `:''}{${coverageWitness?`coverageReport(4u,ink.a);return;`:`discard;`}}
  }
  color.rgb=premultiplied/alpha;
  color.a=alpha`:`  if(opacity<=0.0){${coverageWitness?`coverageReport(4u,ink.a);return;`:`discard;`}}
  color.rgb=(baseCoverage*color.rgb+amount*atlasInk.rgb)/opacity;
  color.a=opacity`}${featheredDepth?'*depthCoverage':''};`:'color.rgb=color.rgb*(1.0-amount*atlasInk.a)+atlasInk.rgb*amount;'}
 }
 ${directional.transparentOutside?'else if(amount>0.0){color.a*=1.0-amount;}':''}
 ${directional.matte?`if(color.a==0.0){${coverageWitness?`coverageReport(5u,ink.a);return;`:`discard;`}}`:''}`:''}
 ${underpaint?`
 float underpaintWeight=underpaintWeights[underpaintLayer];
 if(underpaintWeight>0.0){
  float halfStart=gl_FrontFacing?0.0:0.5;
  float inset=0.5/float(textureSize(underpaintAtlas,0).y);
  // Prevent bilinear filtering across the front/back atlas seam.
  float v=clamp(underpaintUV.y*0.5+halfStart,halfStart+inset,halfStart+0.5-inset);
  vec4 correction=texture(underpaintAtlas,vec2(underpaintUV.x,v));
  ${materialIds?'if(correction.a*underpaintWeight>=1.0-0.5/255.0||(materialState==3u&&correction.a*underpaintWeight>0.5/255.0))materialState=0u;':''}
  color.rgb=mix(color.rgb,correction.rgb,correction.a*underpaintWeight);
 }`:''}
 ${occlusion?`if(occlusionMask && color.a<0.45){${coverageWitness?`coverageReport(9u,ink.a);return;`:`discard;`}}`:''}
 ${coverage?'color.a*=inferredCoverageWeight;':''}
 ${cutoutRules}
 ${backingOwners.length?`if(opaqueBackingPass&&color.a<254.5/255.0){${coverageWitness?`coverageReport(11u,ink.a);return;`:`discard;`}}`:''}
 ${coverageWitness?`if(color.a<0.5/255.0){coverageReport(12u,ink.a);return;}discard;`:``}
 ${auditColor}
 ${resolveBacking?'color=overBacking(color);':''}
 ${repairMatte?`if(repairMattePass&&(!matteRejected||color.a<254.5/255.0))discard;
 if(color.a>=254.5/255.0&&materialOwner>=0.0){
  uint owner=uint(materialOwner+1.0);
  matteOwner=vec4(float(owner&255u),float((owner>>8u)&255u),float(owner>>16u),255.0)/255.0;
 }`:''}
 }`;
  let program,buffer,indexBuffer,vao,texture,morphTexture,worldTexture,worldTextureData,mouthTextures,lidTextures,groupLocations,morphWidth,locations,ready=false,disposed=false,frames=0,rebuilds=0;
  const actionIndexBuffers=new Map(),occlusionBuffers=new Map();
  const contactDepthBuffers=new Map();
  const directionalImages=[];
  let directionalTexture,backImage,backTexture,backSampler;
  const materialMaskImages=[],materialMaskTextures=[],materialMaskSamplers=[];
  let flowImage,flowTexture,flowSampler;
  let cutoutImage,cutoutTexture,cutoutSampler,cutoutGainUniform;
  let underpaintImage,underpaintTexture,underpaintBuffer,sleeveBuffer;
  let coverageTexture,coverageWidth,coverageHeight,coverageSampler,coverageEnabled,liningUniform,backingUniform;
  const backingBuffers=new Map();
  let matteTarget,matteSampler,mattePass;
  let unavailableMatteSize;
  function beginMatteEvidence(){
   const {width,height}=canvas;
   if(unavailableMatteSize?.[0]===width&&unavailableMatteSize[1]===height)return false;
   if(matteTarget?.width!==width||matteTarget?.height!==height){
    releaseMatteTarget();
    const framebuffer=gl.createFramebuffer();
    const depth=gl.createRenderbuffer();
    const colors=[gl.createTexture(),gl.createTexture()];
    matteTarget={framebuffer,depth,colors,width,height};
    gl.bindFramebuffer(gl.FRAMEBUFFER,framebuffer);
    gl.bindRenderbuffer(gl.RENDERBUFFER,depth);
    gl.renderbufferStorage(gl.RENDERBUFFER,gl.DEPTH24_STENCIL8,width,height);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER,gl.DEPTH_STENCIL_ATTACHMENT,gl.RENDERBUFFER,depth);
    gl.activeTexture(gl.TEXTURE0+repairUnit);
    colors.forEach((texture,index)=>{
     gl.bindTexture(gl.TEXTURE_2D,texture);
     gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,width,height);
     gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
     gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
     gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0+index,gl.TEXTURE_2D,texture,0);
    });
    gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1]);
    gl.bindTexture(gl.TEXTURE_2D,null);
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE){
     unavailableMatteSize=[width,height];
     gl.bindFramebuffer(gl.FRAMEBUFFER,null);
     releaseMatteTarget();
     return false;
    }
   }else gl.bindFramebuffer(gl.FRAMEBUFFER,matteTarget.framebuffer);
   return true;
  }
  function releaseMatteTarget(){
   if(!matteTarget)return;
   const {framebuffer,depth,colors}=matteTarget;
   matteTarget=null;
   gl.deleteFramebuffer(framebuffer);
   gl.deleteRenderbuffer(depth);
   colors.forEach(texture=>gl.deleteTexture(texture));
  }
  let canonicalElevationBuffer=null;
  let matrices,rootMatrix=identity(),yaw=0;
  function setJointMatrices(rows){matrices=new Float32Array(flatRows(rows,16,'jointMatrices'));if(matrices.length!==jointCount*16)throw Error('jointMatrices must match joint_rest');}
  function skinMatrices(stretches){
   if(!stretches?.some(([,row])=>row.some(value=>value!==0)))return matrices;
   const result=matrices.slice();
   for(const [joint,[xx,xy,xz,yy,yz,zz]] of stretches){
    const start=joint*16;
    for(let row=0;row<3;row++){
     const x=matrices[start+row],y=matrices[start+4+row],z=matrices[start+8+row];
     result[start+row]=x*(1+xx)+y*xy+z*xz;
     result[start+4+row]=x*xy+y*(1+yy)+z*yz;
     result[start+8+row]=x*xz+y*yz+z*(1+zz);
    }
   }
   return result;
  }
  setJointMatrices(scene.jointMatrices??scene.joint_rest.map(p=>{const m=identity();m[12]=p[0];m[13]=p[1];m[14]=p[2];return m;}));
  function startProgram(deferStatus=false){
   const vs=compile(gl,gl.VERTEX_SHADER,vertex,deferStatus),fs=compile(gl,gl.FRAGMENT_SHADER,fragment,deferStatus);program=gl.createProgram();gl.attachShader(program,vs);gl.attachShader(program,fs);gl.linkProgram(program);gl.deleteShader(vs);gl.deleteShader(fs);
  }
  function* uploadResources(){
   if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
   phaseStart=performance.now();
   matteTarget=null;unavailableMatteSize=null;
   if(repairMatte){
    matteSampler=gl.getUniformLocation(program,'matteEvidence');
    mattePass=gl.getUniformLocation(program,'repairMattePass');
   }
   buffer=gl.createBuffer();vao=gl.createVertexArray();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,expanded,gl.STATIC_DRAW);
   indexBuffer=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
   actionIndexBuffers.clear();
   contactDepthBuffers.clear();
   if(contactDepthFaces.length){
    const actions=new Set([null,...Object.keys(scene.frontActionHiddenFaces??{}),...(occlusion?.actionIds??[])]);
    for(const action of actions){
     const excluded=new Set(scene.frontActionHiddenFaces?.[action]);
     if(occlusion?.actionIds.includes(action))for(const face of occlusion.rearFaces)excluded.add(face);
     const packed=[];
     for(const face of contactDepthFaces){
      if(!excluded.has(face))packed.push(indices[face*3],indices[face*3+1],indices[face*3+2]);
     }
     const elementBuffer=gl.createBuffer();
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elementBuffer);
     gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(packed),gl.STATIC_DRAW);
     contactDepthBuffers.set(action,{elementBuffer,count:packed.length});
    }
   }
   for(const [action,faces] of Object.entries(scene.frontActionHiddenFaces??{})){
    if(!faces.length)continue;
    const visible=indices.slice();
    for(const face of faces){
     const start=3*face;
     visible[start+1]=visible[start+2]=visible[start];
    }
    const elementBuffer=gl.createBuffer();
    actionIndexBuffers.set(action,elementBuffer);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elementBuffer);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,visible,gl.STATIC_DRAW);
   }
   if(backingOwners.length){
    const owners=new Set(backingOwners),faces=[];
    let sideCount=0;
    // Pose-selected replacement hands and sleeves draw only in their active
    // foreground pass. A hidden replacement must never become a backing.
    const backingEnd=handFaces?.base[1]??standardFaceCount;
    for(let face=0;face<backingEnd;face++){
     if(!owners.has(scene.face_owners[face]))continue;
     faces.push(face);
     if(face<(frontOnlyFacesFrom??standardFaceCount))sideCount++;
    }
    for(const [action,hidden] of [[null,[]],...Object.entries(scene.frontActionHiddenFaces??{})]){
     if(action!==null&&!hidden.length)continue;
     const exclude=new Set(hidden),packed=[];
     for(const face of faces){
      if(exclude.has(face))continue;
      packed.push(indices[face*3],indices[face*3+1],indices[face*3+2]);
     }
     const elementBuffer=gl.createBuffer();
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elementBuffer);
     gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint32Array(packed),gl.STATIC_DRAW);
     backingBuffers.set(action,{elementBuffer,frontCount:packed.length,sideCount:sideCount*3});
    }
   }
   occlusionBuffers.clear();
   if(occlusion){
    const baseEnd=handFaces?.base[1]??standardFaceCount;
    const armStart=upperArms?.left[0]??baseEnd;
    const rearFaces=new Set(occlusion.rearFaces);
    const coverEnd=occlusion.coverFaces.length*3,rearEnd=coverEnd+rearFaces.size*3;
    for(const action of occlusion.actionIds){
     const hidden=new Set(scene.frontActionHiddenFaces?.[action]);
     const packed=new Uint32Array(baseEnd*3+coverEnd);
     let cover=0,rear=coverEnd,ordinary=rearEnd,ordinaryBeforeArms=rearEnd;
     const copy=(face,to)=>{
      const from=face*3,collapsed=hidden.has(face);
      packed[to]=indices[from];
      packed[to+1]=indices[from+(collapsed?0:1)];
      packed[to+2]=indices[from+(collapsed?0:2)];
     };
     for(const face of occlusion.coverFaces){copy(face,cover);cover+=3;}
     for(let face=0;face<baseEnd;face++){
      if(rearFaces.has(face)){copy(face,rear);rear+=3;}
      else{copy(face,ordinary);ordinary+=3;if(face<armStart)ordinaryBeforeArms=ordinary;}
     }
     const elementBuffer=gl.createBuffer();
     occlusionBuffers.set(action,{elementBuffer,coverEnd,rearEnd,ordinaryBeforeArms,end:ordinary});
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elementBuffer);
     gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,packed,gl.STATIC_DRAW);
    }
   }
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer);
   const attributes=[[0,3,0],[1,2,3],[2,4,5],[3,4,9],[4,1,13],[5,1,14],[6,1,15],[7,2,16],[8,1,18]];
   if(useFaceOwner)attributes.push([11,1,19]);
   if(faceIds)attributes.push([12,1,stride-1]);
   for(const[index,width,offset]of attributes){gl.enableVertexAttribArray(index);gl.vertexAttribPointer(index,width,gl.FLOAT,false,stride*4,offset*4);}
   if(alternate){
    canonicalElevationBuffer=gl.createBuffer();
    const mapped=new Float32Array(gpuVertexCount*3);
    for(let i=0;i<gpuVertexCount;i++){const id=expanded[i*stride+14];mapped.set(alternate.subarray(id*3,id*3+3),i*3);}
    gl.bindBuffer(gl.ARRAY_BUFFER,canonicalElevationBuffer);gl.bufferData(gl.ARRAY_BUFFER,mapped,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(13);gl.vertexAttribPointer(13,3,gl.FLOAT,false,0,0);
   }
   if(sleeves){
    sleeveBuffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,sleeveBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,sleeveIndices,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(10);gl.vertexAttribPointer(10,1,gl.FLOAT,false,0,0);
   }
   if(underpaintCoordinates){
    underpaintBuffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,underpaintBuffer);
    gl.bufferData(gl.ARRAY_BUFFER,underpaintCoordinates,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(9);gl.vertexAttribPointer(9,3,gl.FLOAT,false,0,0);
   }
   measured('buffer-upload',phaseStart);yield;phaseStart=performance.now();
   gl.activeTexture(gl.TEXTURE0);texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
   const mipmappedSource=scene.mipmappedSource===true;
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,mipmappedSource?gl.LINEAR_MIPMAP_LINEAR:gl.NEAREST);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
   gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
   gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
   if(mipmappedSource)gl.generateMipmap(gl.TEXTURE_2D);
   measured('source-texture-upload',phaseStart);yield;phaseStart=performance.now();
   if(streamed){
    worldTextureData=new Float32Array(worldWidth*worldHeight*4);worldTexture=gl.createTexture();gl.activeTexture(gl.TEXTURE0+worldTextureUnit);gl.bindTexture(gl.TEXTURE_2D,worldTexture);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA32F,worldWidth,worldHeight);measured('world-position-allocation',phaseStart);yield;phaseStart=performance.now();
   }
   morphWidth=Math.min(4096,gl.getParameter(gl.MAX_TEXTURE_SIZE),count);const morphHeight=Math.ceil(count/morphWidth),data=new Float32Array(morphWidth*morphHeight*morphCount*4);
   for(let channel=0;channel<morphNames.length;channel++){const row=scene.expressionMorphs.channels[morphNames[channel]];for(let i=0;i<row.indices.length;i++)data.set(row.deltas[i],(channel*morphWidth*morphHeight+row.indices[i])*4);}
   measured('morph-packing',phaseStart);yield;phaseStart=performance.now();
   gl.activeTexture(gl.TEXTURE1);morphTexture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D_ARRAY,morphTexture);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MIN_FILTER,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D_ARRAY,gl.TEXTURE_MAG_FILTER,gl.NEAREST);gl.texStorage3D(gl.TEXTURE_2D_ARRAY,1,gl.RGBA32F,morphWidth,morphHeight,morphCount);
   measured('morph-texture-allocation',phaseStart);yield;
   const layerSize=morphWidth*morphHeight*4;
   for(let channel=0;channel<morphCount;channel++){
    phaseStart=performance.now();gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D_ARRAY,morphTexture);gl.texSubImage3D(gl.TEXTURE_2D_ARRAY,0,0,0,channel,morphWidth,morphHeight,1,gl.RGBA,gl.FLOAT,data.subarray(channel*layerSize,(channel+1)*layerSize));
    measured('morph-texture-layer-'+channel,phaseStart);yield;
   }
   phaseStart=performance.now();
   const uploadFaceTexture=(bitmap,unit,size,filter=gl.LINEAR)=>{
    gl.activeTexture(gl.TEXTURE0+unit);
    const texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,filter);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filter);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    if(bitmap)gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,bitmap);
    else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,size?.[0]??1,size?.[1]??1,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
    return texture;
   };
   for(let index=0;index<materialMaskImages.length;index++){
    if(!materialMaskImages[index])continue;
    materialMaskTextures[index]=uploadFaceTexture(materialMaskImages[index],materialMaskUnit+index);
    materialMaskSamplers[index]=gl.getUniformLocation(program,'materialMask'+index);
   }
   if(backImage){
    // Small donor patches cannot share an atlas-wide mip pyramid.
    backTexture=uploadFaceTexture(backImage,backTextureUnit,undefined,gl.NEAREST);
    backSampler=gl.getUniformLocation(program,'backPaint');
   }
   mouthTextures=mouthImages.map((image,i)=>uploadFaceTexture(image,2+i));
   lidTextures=lidImages.map((image,i)=>image?uploadFaceTexture(image,lidTextureBase+i):null);
   measured('mouth-texture-upload',phaseStart);yield;phaseStart=performance.now();
   if(directionalImages.length){
    const first=directionalImages[0].image;
    directionalTexture=uploadFaceTexture(directionalImages.length===1?first:null,directionalTextureUnit,[first.width,atlasHeight]);
    if(directionalImages.length>1){
     for(const {top,image} of directionalImages)gl.texSubImage2D(gl.TEXTURE_2D,0,0,top,gl.RGBA,gl.UNSIGNED_BYTE,image);
    }
    measured('directional-texture-upload',phaseStart);yield;phaseStart=performance.now();
   }
   if(flowImage){
    flowTexture=uploadFaceTexture(flowImage,flowTextureUnit);
    flowSampler=gl.getUniformLocation(program,'viewFlow');
   }
   if(liningRange)liningUniform=gl.getUniformLocation(program,'drawingLining');
   if(cutoutImage){
    cutoutTexture=uploadFaceTexture(cutoutImage,cutoutTextureUnit);
    cutoutSampler=gl.getUniformLocation(program,'cutoutAtlas');
    if(cutoutOverlay)cutoutGainUniform=gl.getUniformLocation(program,'cutoutGain');
   }
   if(backingOwners.length)backingUniform=gl.getUniformLocation(program,'opaqueBackingPass');
   if(resolveBacking){
    coverageTexture=uploadFaceTexture(null,coverageTextureUnit);
    coverageWidth=1;coverageHeight=1;
    coverageSampler=gl.getUniformLocation(program,'coverageImage');
    coverageEnabled=gl.getUniformLocation(program,'hasCoverageImage');
   }
   if(underpaintImage){
    underpaintTexture=uploadFaceTexture(underpaintImage,underpaintTextureUnit);
    measured('underpaint-texture-upload',phaseStart);yield;phaseStart=performance.now();
   }
   locations=Object.fromEntries(['jointMatrices[0]','jointRest[0]','rootMatrix','imageSize','viewBox','yaw',...(alternate?['canonicalElevationFacing']:[]),'paint','morphDeltas','morphWeights[0]','morphWidth','eyeIris[0]','eyeWhite[0]','eyeTravel[0]','eyeOpening[0]','eyeRanges[0]','eyeOwner[0]','eyeGaze[0]','eyeWideWeights[0]',...(coverage?['inferredCoverageWeight']:[]),...(revealedSurface?['drawingRevealedSurface']:[]),...(sleeves?['sleeveActive','sleeveTransforms[0]']:[]),...(palmMaterials?['palmMaterial']:[]),...(upperArms?['faceMaskOwner']:[]),...(obliqueContact?['obliqueContactPaint']:[]),...(occlusion?['occlusionMask']:[]),...(streamed?['worldPoints']:[]),...(directional?['directionalAtlas','directionalBounds','directionalBasis','directionalFade','directionalSample',...(raisedBand?['raisedWeights']:[]),...(lidBand?['directionalClosure']:[]),...(gazeBand?['directionalGaze']:[])]:[]),...(underpaint?['underpaintAtlas','underpaintWeights[0]']:[])].map(name=>[name,gl.getUniformLocation(program,name)]));
   gl.useProgram(program);groupLocations=groups.map((group,i)=>{const {blush,mouthOpen:mouth,eyelidClose:lids}=group.materials;const loc=Object.fromEntries(['lidRegions[0]','lidSkinColor','lidOwner','lidWeight','blushRegions[0]','blushColor','blushOwner','mouthRegion','mouthSampleRect','mouthSkinOffset','mouthOwner','faceMaterialWeights'].map(key=>[key,gl.getUniformLocation(program,'faceGroups['+i+'].'+key)]));loc.mouthPaint=gl.getUniformLocation(program,'mouthPaint'+i);loc.lidPaint=lidTextures[i]?gl.getUniformLocation(program,'lidPaint'+i):null;   gl.uniform4fv(loc['lidRegions[0]'],new Float32Array(lids?lids.regions.flat():[0,0,1,1,0,0,1,1]));gl.uniform3fv(loc.lidSkinColor,new Float32Array(lids?.skinColor??[0,0,0]));gl.uniform1f(loc.lidOwner,lids?.ownerId??-1);gl.uniform4fv(loc['blushRegions[0]'],new Float32Array(blush?blush.regions.flat():[0,0,1,1,0,0,1,1]));gl.uniform3fv(loc.blushColor,new Float32Array(blush?.color??[0,0,0]));gl.uniform1f(loc.blushOwner,blush?.ownerId??-1);gl.uniform4fv(loc.mouthRegion,new Float32Array(mouth?.regions[0]??[0,0,1,1]));gl.uniform4fv(loc.mouthSampleRect,new Float32Array(mouth?.sampleRect??[0,0,1,1]));gl.uniform2fv(loc.mouthSkinOffset,new Float32Array(mouth?.skinOffset??[0,0]));gl.uniform1f(loc.mouthOwner,mouth?.ownerId??-1);
return loc;});
   if(depthBands.length)locations.depthView=gl.getUniformLocation(program,'depthView');
   gl.useProgram(program);gl.uniform4fv(locations['eyeIris[0]'],new Float32Array(eyes.length?eyes.flatMap(e=>[...e.irisCenter,...e.irisRadii]):[0,0,1,1]));gl.uniform4fv(locations['eyeWhite[0]'],new Float32Array(eyes.length?eyes.flatMap(e=>e.whiteRGBA.map(v=>v/255)):[1,1,1,1]));gl.uniform2fv(locations['eyeTravel[0]'],new Float32Array(eyes.length?eyes.flatMap(e=>e.travel):[0,0]));gl.uniform2fv(locations['eyeOpening[0]'],new Float32Array(eyeOpenings.length?eyeOpenings:[0,0]));gl.uniform2iv(locations['eyeRanges[0]'],new Int32Array(eyeRanges.length?eyeRanges:[0,0]));gl.uniform1fv(locations['eyeOwner[0]'],new Float32Array(eyes.length?eyes.map(e=>e.ownerId):[0]));ready=true;
  }
  let parallelShaderCompile=false;
  function buildSync(){startProgram();for(const step of uploadResources()){};}
  async function buildCold(){
   const parallel=gl.getExtension('KHR_parallel_shader_compile');parallelShaderCompile=Boolean(parallel);sliceStart=performance.now();deadline=sliceStart+3;
   const start=performance.now();startProgram(Boolean(parallel));measured('shader-submit',start);
   if(parallel)while(!gl.getProgramParameter(program,parallel.COMPLETION_STATUS_KHR))await yieldPreparation();
   measured('shader-compile-link',start,parallel?'asynchronous':'synchronous');
   for(const step of uploadResources())await yieldPreparation();
   measured('uniform-setup',phaseStart);
  }
  function disposeResources(){
   if(disposed)return;disposed=true;ready=false;image.close();materialMaskImages.forEach(bitmap=>bitmap?.close());backImage?.close();directionalImages.forEach(({image})=>image.close());flowImage?.close();underpaintImage?.close();[...mouthImages,...lidImages].forEach(image=>image?.close());
   if(!gl.isContextLost())releaseMatteTarget();
   if(flowTexture&&!gl.isContextLost())gl.deleteTexture(flowTexture);
   cutoutImage?.close();
   if(cutoutTexture&&!gl.isContextLost())gl.deleteTexture(cutoutTexture);
   if(!gl.isContextLost()){for(const value of [buffer,indexBuffer,sleeveBuffer,underpaintBuffer,canonicalElevationBuffer,...actionIndexBuffers.values()])if(value)gl.deleteBuffer(value);for(const {elementBuffer} of [...occlusionBuffers.values(),...backingBuffers.values(),...contactDepthBuffers.values()])gl.deleteBuffer(elementBuffer);if(vao)gl.deleteVertexArray(vao);for(const value of [texture,morphTexture,worldTexture,directionalTexture,underpaintTexture,coverageTexture,backTexture,...materialMaskTextures,...(mouthTextures||[]),...(lidTextures||[])])if(value)gl.deleteTexture(value);if(program)gl.deleteProgram(program);}
  }
  try{
   const maskCount=materialMasks.filter(Boolean).length;
   if(maskCount){
    const occupiedUnits=1+Number(separateBack)+mouthImages.filter(Boolean).length+lidImages.filter(Boolean).length+
      Number(Boolean(directional))+Number(Boolean(flow))+Number(Boolean(cutoutMask))+Number(Boolean(underpaint))+Number(resolveBacking);
    if(occupiedUnits+maskCount>gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)||
       materialMaskUnit+materialMasks.findLastIndex(Boolean)>=gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS)){
     throw Error('Material evidence exceeds available GPU texture units');
    }
   }
   for(let index=0;index<materialMasks.length;index++){
    const record=materialMasks[index];
    if(!record)continue;
    const response=await fetchResource(new URL(record.textureURL,baseURL));
    if(!response.ok)throw Error('Material evidence HTTP '+response.status);
    const blob=await response.blob();
    const bytes=await crypto.subtle.digest('SHA-256',await blob.arrayBuffer());
    const digest=Array.from(new Uint8Array(bytes),byte=>byte.toString(16).padStart(2,'0')).join('');
    if(digest!==record.textureSha256)throw Error('Material evidence hash mismatch');
    const bitmap=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    const expected=index===1&&separateBack?scene.backTextureSize:[image.width,image.height];
    if(bitmap.width!==expected[0]||bitmap.height!==expected[1]){
     bitmap.close();throw Error('Material evidence must use the paint atlas dimensions');
    }
    materialMaskImages[index]=bitmap;
   }
   if(separateBack){
    const fragmentTextures=2+mouthImages.filter(Boolean).length+lidImages.filter(Boolean).length+
     Number(Boolean(directional))+Number(Boolean(flow))+Number(Boolean(cutoutMask))+Number(Boolean(underpaint))+Number(resolveBacking);
    if(fragmentTextures>gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS)||
       backTextureUnit>=gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS)){
     throw Error('Independent back material exceeds available GPU texture units');
    }
    phaseStart=performance.now();
    const response=await fetchResource(new URL(scene.backTextureURL,baseURL));
    if(!response.ok)throw Error('Back material HTTP '+response.status);
    const blob=await response.blob();measured('back-texture-fetch',phaseStart,'asynchronous');
    phaseStart=performance.now();
    backImage=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    const [width,height]=scene.backTextureSize,maxSize=gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if(backImage.width!==width||backImage.height!==height||width>maxSize||height>maxSize){
     throw Error('Back material dimensions differ from backTextureSize or exceed the GPU limit');
    }
    measured('back-texture-decode',phaseStart,'asynchronous');
   }
   if(directional){
    phaseStart=performance.now();
    const response=await fetchResource(new URL(directional.textureURL,baseURL));
    if(!response.ok)throw Error('Directional paint HTTP '+response.status);
    const blob=await response.blob();
    measured('directional-texture-fetch',phaseStart,'asynchronous');phaseStart=performance.now();
    const [tileWidth,tileHeight]=directional.tileSize;
    const width=tileWidth*directional.columns;
    const maxSize=gl.getParameter(gl.MAX_TEXTURE_SIZE);
    // Premultiply before filtering painted rows. Eye strips replace only RGB
    // and depth rows carry numeric bytes, so those rows keep straight RGBA.
    const eyeRows=angularRows*((lidBand?lidBand.height*lidBand.steps:0)+4*(gazeBand?.height??0));
    const raisedRows=angularRows*(raisedBand?.height??0),baseRows=tileHeight*angularRows;
    const colorRows=baseRows+eyeRows+raisedRows;
    const regions=eyeRows?[[0,baseRows,'premultiply'],[baseRows,eyeRows,'none'],[baseRows+eyeRows,raisedRows,'premultiply']]
                         :[[0,colorRows,'premultiply']];
    regions.push([colorRows,atlasHeight-colorRows,'none']);
    const slices=regions.filter(([,height])=>height>0);
    const multipart=slices.length>1;
    const atlas=await createImageBitmap(blob,{premultiplyAlpha:multipart?'none':'premultiply',colorSpaceConversion:'none'});
    try{
     if(atlas.width!==width||atlas.height!==atlasHeight||width>maxSize||atlasHeight>maxSize){
      throw Error('Directional paint texture dimensions differ from the declared tile layout or exceed the GPU limit');
     }
     if(multipart){
      for(const [top,height,premultiplyAlpha] of slices){
       const image=await createImageBitmap(atlas,0,top,width,height,{premultiplyAlpha,colorSpaceConversion:'none'});
       directionalImages.push({top,image});
      }
     }else directionalImages.push({top:0,image:atlas});
    }finally{
     if(multipart||!directionalImages.length)atlas.close();
    }
    measured('directional-texture-decode',phaseStart,'asynchronous');
   }
   if(flow){
    const response=await fetchResource(new URL(flow.textureURL,baseURL));
    if(!response.ok)throw Error('Directional flow HTTP '+response.status);
    flowImage=await createImageBitmap(await response.blob(),{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    if(flowImage.width!==flowSize[0]*directional.columns||flowImage.height!==flowSize[1]*angularRows){
     throw Error('Directional flow image dimensions differ from the view grid');
    }
   }
   if(cutoutMask){
    const response=await fetchResource(new URL(cutoutMask.textureURL,baseURL));
    if(!response.ok)throw Error('Directional cutout HTTP '+response.status);
    cutoutImage=await createImageBitmap(await response.blob(),{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    if(cutoutImage.width!==directional.tileSize[0]*directional.columns||cutoutImage.height!==cutoutMask.height*angularRows){
     throw Error('Directional cutout image dimensions differ from the view grid');
    }
   }
   if(underpaint){
    phaseStart=performance.now();
    const response=await fetchResource(new URL(underpaint.textureURL,baseURL));
    if(!response.ok)throw Error('Front underpaint HTTP '+response.status);
    const blob=await response.blob();
    measured('underpaint-texture-fetch',phaseStart,'asynchronous');phaseStart=performance.now();
    underpaintImage=await createImageBitmap(blob,{premultiplyAlpha:'none',colorSpaceConversion:'none'});
    const maxSize=gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if(underpaintImage.height%2||underpaintImage.width>maxSize||underpaintImage.height>maxSize)throw Error('Front underpaint needs two equal atlas halves within the GPU texture limit');
    measured('underpaint-texture-decode',phaseStart,'asynchronous');
   }
   await buildCold();
  }catch(error){disposeResources();throw error;}

  function drawOccludedBase({elementBuffer,coverEnd,rearEnd,ordinaryBeforeArms,end},baseBuffer,splitArms){
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,elementBuffer);
   // Use stencil bit 2 for the posed cover and preserve bit 1 for face protection.
   gl.enable(gl.STENCIL_TEST);gl.stencilMask(2);gl.clearStencil(0);gl.clear(gl.STENCIL_BUFFER_BIT);
   gl.stencilFunc(gl.ALWAYS,2,2);gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);
   gl.disable(gl.DEPTH_TEST);gl.depthMask(false);gl.colorMask(false,false,false,false);
   gl.uniform1i(locations.occlusionMask,1);
   gl.drawElements(gl.TRIANGLES,coverEnd,gl.UNSIGNED_INT,0);
   gl.uniform1i(locations.occlusionMask,0);
   gl.colorMask(true,true,true,true);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);
   gl.stencilMask(0);gl.stencilOp(gl.KEEP,gl.KEEP,gl.KEEP);gl.stencilFunc(gl.EQUAL,0,2);
   gl.drawElements(gl.TRIANGLES,rearEnd-coverEnd,gl.UNSIGNED_INT,coverEnd*4);
   gl.disable(gl.STENCIL_TEST);gl.stencilFunc(gl.EQUAL,0,1);
   gl.drawElements(gl.TRIANGLES,(splitArms?ordinaryBeforeArms:end)-rearEnd,gl.UNSIGNED_INT,rearEnd*4);
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,baseBuffer);
  }
  function draw(packet={}){
   if(disposed)throw Error('Renderer disposed');if(!ready||gl.isContextLost())return false;
   if(worldMorph&&packet.jointMatrices===undefined)throw Error('World morph draw requires same-clock jointMatrices');
   if(packet.jointMatrices!==undefined)setJointMatrices(packet.jointMatrices);
   if(packet.rootMatrix!==undefined){if(!Array.isArray(packet.rootMatrix)||packet.rootMatrix.length!==16||packet.rootMatrix.some(x=>typeof x!=='number'||!Number.isFinite(x)))throw Error('Finite column-major rootMatrix required');rootMatrix=packet.rootMatrix.slice();}
   if(packet.yaw!==undefined){if(typeof packet.yaw!=='number'||!Number.isFinite(packet.yaw))throw Error('Finite yaw radians required');yaw=packet.yaw;}
   if(streamed){
    const points=packet.worldPositions;if(!(points instanceof Float32Array||points instanceof Float64Array)||points.length!==count*3)throw Error('world-stream requires complete typed worldPositions for every draw');
    for(let i=0;i<count;i++){const from=i*3,to=i*4;for(let axis=0;axis<3;axis++){const value=points[from+axis];if(!Number.isFinite(value))throw Error('worldPositions must be finite');worldTextureData[to+axis]=value;}}
    gl.activeTexture(gl.TEXTURE0+worldTextureUnit);gl.bindTexture(gl.TEXTURE_2D,worldTexture);gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,worldWidth,worldHeight,gl.RGBA,gl.FLOAT,worldTextureData);
   }
   const frontView=Math.abs(Math.sin(yaw))<=1e-7&&Math.cos(yaw)>0;
   const contact=obliqueContactActions.has(packet.actionId)&&
    (packet.expression?.useLeftHand>.5||packet.expression?.useRightHand>.5);
   if(repairMatte){
    gl.activeTexture(gl.TEXTURE0+repairUnit);
    gl.bindTexture(gl.TEXTURE_2D,null);
   }
   // Front-only occlusion groups and active authored oblique contacts keep
   // their specialized passes. Only the ordinary indexed draw is replayed.
   const safeRepair=repairMatte&&!frontView&&!contact&&canvas.width>2&&canvas.height>2&&
    Math.max(canvas.width,canvas.height)<=repairViewportLimit&&beginMatteEvidence();
   gl.viewport(0,0,canvas.width,canvas.height);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);gl.disable(gl.DITHER);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.frontFace(gl.CW);gl.clearColor(0,0,0,0);gl.clearDepth(1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);gl.bindVertexArray(vao);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,texture);
   const morphWeights=expressions?expressions.weights(packet.expression??{}):new Float32Array(1);
   if(viewMorphs.length){
    const degrees=((yaw*180/Math.PI)%360+360)%360;
    for(const {index,visibility} of viewMorphs)morphWeights[index]=viewVisibility(visibility,degrees);
   }
   for(let index=0;index<materialMaskTextures.length;index++){
    if(!materialMaskTextures[index])continue;
    gl.activeTexture(gl.TEXTURE0+materialMaskUnit+index);
    gl.bindTexture(gl.TEXTURE_2D,materialMaskTextures[index]);
    gl.uniform1i(materialMaskSamplers[index],materialMaskUnit+index);
   }
   if(backTexture){
    gl.activeTexture(gl.TEXTURE0+backTextureUnit);gl.bindTexture(gl.TEXTURE_2D,backTexture);
    gl.uniform1i(backSampler,backTextureUnit);
   }
   gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D_ARRAY,morphTexture);gl.uniform1i(locations.morphDeltas,1);gl.uniform1i(locations.morphWidth,morphWidth);gl.uniform1fv(locations['morphWeights[0]'],morphWeights);
   for(let i=0;i<groups.length;i++){
    const group=groups[i],loc=groupLocations[i],expression=packet.expression??{},key=name=>expressionKey(group.actorPrefix,name);
    const {blush,mouthOpen:mouth,eyelidClose:lids}=group.materials;
    gl.uniform1f(loc.lidWeight,lids?Math.max(expression[key('blink')]??0,expression[key('eyelid')]??0):0);
    gl.activeTexture(gl.TEXTURE2+i);gl.bindTexture(gl.TEXTURE_2D,mouthTextures[i]);gl.uniform1i(loc.mouthPaint,2+i);
    if(lidTextures[i]){
     gl.activeTexture(gl.TEXTURE0+lidTextureBase+i);gl.bindTexture(gl.TEXTURE_2D,lidTextures[i]);
     gl.uniform1i(loc.lidPaint,lidTextureBase+i);
    }
    gl.uniform2f(loc.faceMaterialWeights,blush?(expression[key('blush')]??0):0,mouth?(expression[key('mouthOpen')]??0):0);
   }
   const gazeValues=[],wideValues=[];
   for(const eye of eyes){const key=name=>expressionKey(eye.actorPrefix??'',name),expression=packet.expression??{},yaw=expression[key('eyeYaw')]??0,pitch=expression[key('eyePitch')]??0;if(!Number.isFinite(yaw)||!Number.isFinite(pitch)||Math.abs(yaw)>1||Math.abs(pitch)>1)throw Error('Eye yaw/pitch must be finite normalized [-1,1]');gazeValues.push(yaw,pitch);wideValues.push(expression[key('eyesWide')]??0);}
   gl.uniform2fv(locations['eyeGaze[0]'],new Float32Array(gazeValues.length?gazeValues:[0,0]));gl.uniform1fv(locations['eyeWideWeights[0]'],new Float32Array(wideValues.length?wideValues:[0]));
   if(streamed)gl.uniform1i(locations.worldPoints,worldTextureUnit);
   if(directional){
    let bearing=yaw;
    if(directional.anchorJoint!==null){
     const start=directional.anchorJoint*16+8;
     const [x,y,z]=matrices.subarray(start,start+3);
     // The joint's local +Z is its forward vector. Matrix translation does
     // not affect how the angular atlas is aligned.
     bearing+=Math.atan2(rootMatrix[0]*x+rootMatrix[4]*y+rootMatrix[8]*z,
                         rootMatrix[2]*x+rootMatrix[6]*y+rootMatrix[10]*z);
    }
    const degrees=((-bearing*180/Math.PI)%360+360)%360;
    let fade=1;
    if(directional.frontFadeDegrees!==null){
     const [start,end]=directional.frontFadeDegrees;
     fade=Math.min(1,Math.max(0,(Math.min(degrees,360-degrees)-start)/(end-start)));
    }
    gl.activeTexture(gl.TEXTURE0+directionalTextureUnit);gl.bindTexture(gl.TEXTURE_2D,directionalTexture);
    gl.uniform1i(locations.directionalAtlas,directionalTextureUnit);
    if(flow){
     gl.activeTexture(gl.TEXTURE0+flowTextureUnit);gl.bindTexture(gl.TEXTURE_2D,flowTexture);
     gl.uniform1i(flowSampler,flowTextureUnit);
    }
    if(cutoutTexture){
     gl.activeTexture(gl.TEXTURE0+cutoutTextureUnit);gl.bindTexture(gl.TEXTURE_2D,cutoutTexture);
     gl.uniform1i(cutoutSampler,cutoutTextureUnit);
     if(cutoutOverlay)gl.uniform1f(cutoutGainUniform,viewVisibility(cutoutOverlay.visibility,degrees));
    }
    if(raisedBand){
     const chest=raisedBand.torsoJoint,offset=chest*16;
     const down=matrices.subarray(offset+4,offset+7);
     const scale=Math.hypot(...down);
     const weights=raisedBand.handJoints.map(hand=>{
      let gap=0;
      for(let axis=0;axis<3;axis++)gap+=(matrices[hand*16+12+axis]-matrices[offset+12+axis])*down[axis]/scale;
      const lift=rest[hand*3+1]-rest[chest*3+1]-gap;
      const [start,end]=raisedBand.liftRange;
      const t=Math.min(1,Math.max(0,(lift-start)/(end-start)));
      return t*t*(3-2*t);
     });
     gl.uniform2fv(locations.raisedWeights,weights);
    }
    gl.uniform4fv(locations.directionalBounds,directional.projectionBounds);
    gl.uniform2f(locations.directionalBasis,Math.cos(bearing),Math.sin(bearing));
    gl.uniform1f(locations.directionalFade,fade*fade*(3-2*fade));
    const sample=degrees*directional.sampleCount/360;
    gl.uniform1f(locations.directionalSample,sample);
    if(depthBands.length){
     const view=Math.round(sample)%directional.sampleCount;
     const angle=-2*Math.PI*view/directional.sampleCount;
     gl.uniform3f(locations.depthView,Math.cos(angle),Math.sin(angle),view);
    }
    if(lidBand)gl.uniform1f(locations.directionalClosure,Math.min(1,Math.max(0,packet.expression?.blink??0,packet.expression?.eyelid??0)));
    if(gazeBand)gl.uniform2f(locations.directionalGaze,packet.expression?.eyeYaw??0,packet.expression?.eyePitch??0);
   }
   if(alternate){
    const s=Math.sin(yaw),c=Math.cos(yaw);
    const facing=[0,4,8].map(i=>-s*rootMatrix[i]+c*rootMatrix[i+2]);
    gl.uniform1f(locations.canonicalElevationFacing,facing[2]/Math.hypot(...facing));
   }
   gl.uniform1i(locations.paint,0);gl.uniformMatrix4fv(locations['jointMatrices[0]'],false,skinMatrices(packet.skinStretch));gl.uniform3fv(locations['jointRest[0]'],restUniform);gl.uniformMatrix4fv(locations.rootMatrix,false,rootMatrix);gl.uniform2f(locations.imageSize,...size);gl.uniform4fv(locations.viewBox,viewBox);gl.uniform1f(locations.yaw,yaw);
   if(repairMatte){
    gl.uniform1i(matteSampler,repairUnit);
    gl.uniform1i(mattePass,0);
   }
   if(obliqueContact)gl.uniform1i(locations.obliqueContactPaint,0);
   if(sleeves){
    const enabled=frontView&&sleeves.actions.has(packet.actionId);
    gl.uniform1i(locations.sleeveActive,Number(enabled));
    if(enabled)gl.uniformMatrix3x4fv(locations['sleeveTransforms[0]'],false,sleeves.sample(matrices));
   }
   if(underpaint){
    underpaintWeights.fill(0);
    if(frontView)for(const[i,layer]of underpaint.layers.entries()){
     if(!layer.actions.includes(packet.actionId))continue;
     const weight=packet.expression?.[layer.weight]??0;
     if(!Number.isFinite(weight)||weight<0||weight>1)throw Error('Underpaint weight must be in [0,1]: '+layer.weight);
     underpaintWeights[i+1]=weight;
    }
    gl.activeTexture(gl.TEXTURE0+underpaintTextureUnit);gl.bindTexture(gl.TEXTURE_2D,underpaintTexture);
    gl.uniform1i(locations.underpaintAtlas,underpaintTextureUnit);
    gl.uniform1fv(locations['underpaintWeights[0]'],underpaintWeights);
   }
   if(resolveBacking){
    gl.uniform1i(coverageEnabled,0);
    gl.uniform1i(coverageSampler,coverageTextureUnit);
   }
   let drewCoverage=false;
   if(coverage){
    const degrees=Math.abs(Math.atan2(Math.sin(yaw),Math.cos(yaw)))*(180/Math.PI);
    const [start,end]=coverage.fadeDegrees;
    const ramp=Math.min(1,Math.max(0,(degrees-start)/(end-start)));
    const opacity=ramp*ramp*(3-2*ramp);
    const [first,last]=coverage.range;
    const conditionalEnd=liningRange?.[0]??last;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer);
    if(opacity>=0.5/255&&conditionalEnd>first){
     gl.uniform1f(locations.inferredCoverageWeight,opacity);
     if(revealedSurface)gl.uniform1i(locations.drawingRevealedSurface,1);
     gl.drawElements(gl.TRIANGLES,(conditionalEnd-first)*3,gl.UNSIGNED_INT,first*12);
     if(revealedSurface)gl.uniform1i(locations.drawingRevealedSurface,0);
     drewCoverage=true;
    }
    gl.uniform1f(locations.inferredCoverageWeight,1);
    if(liningRange){
     gl.uniform1i(liningUniform,1);
     const endLining=viewLining?.firstFace??last;
     gl.drawElements(gl.TRIANGLES,(endLining-conditionalEnd)*3,gl.UNSIGNED_INT,conditionalEnd*12);
     gl.uniform1i(liningUniform,0);
     drewCoverage=true;
    }
   }
   if(backingOwners.length){
    const backing=(frontView&&backingBuffers.get(packet.actionId))||backingBuffers.get(null);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,backing.elementBuffer);
    gl.uniform1i(backingUniform,1);
    gl.drawElements(gl.TRIANGLES,frontView?backing.frontCount:backing.sideCount,gl.UNSIGNED_INT,0);
    gl.uniform1i(backingUniform,0);
   }
   if(resolveBacking&&(drewCoverage||backingOwners.length)){
    // All translucent fragments see the same resolved material underneath.
    gl.activeTexture(gl.TEXTURE0+coverageTextureUnit);gl.bindTexture(gl.TEXTURE_2D,coverageTexture);
    if(coverageWidth!==canvas.width||coverageHeight!==canvas.height){
     coverageWidth=canvas.width;coverageHeight=canvas.height;
     gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,coverageWidth,coverageHeight,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
    }
    gl.copyTexSubImage2D(gl.TEXTURE_2D,0,0,0,0,0,coverageWidth,coverageHeight);
    gl.uniform1i(coverageEnabled,1);
   }
   if(viewLining){
    const yawDegrees=((yaw*180/Math.PI)%360+360)%360;
    const opacity=viewVisibility(viewLining.visibility,yawDegrees);
    if(opacity>=0.5/255){
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,indexBuffer);
     gl.uniform1i(liningUniform,1);gl.uniform1f(locations.inferredCoverageWeight,opacity);
     gl.drawElements(gl.TRIANGLES,(liningRange[1]-viewLining.firstFace)*3,gl.UNSIGNED_INT,viewLining.firstFace*12);
     gl.uniform1i(liningUniform,0);gl.uniform1f(locations.inferredCoverageWeight,1);
     gl.activeTexture(gl.TEXTURE0+coverageTextureUnit);gl.bindTexture(gl.TEXTURE_2D,coverageTexture);
     gl.copyTexSubImage2D(gl.TEXTURE_2D,0,0,0,0,0,coverageWidth,coverageHeight);
    }
   }
   if(drewCoverage||backingOwners.length)gl.clear(gl.DEPTH_BUFFER_BIT);
   const baseBuffer=(frontView&&actionIndexBuffers.get(packet.actionId))||indexBuffer;
   if(actionIndexBuffers.size||backingOwners.length)gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,baseBuffer);
   const groupedBase=frontView&&occlusionBuffers.get(packet.actionId);
   if(frontView&&handFaces){
    const drawRange=([a,b])=>gl.drawElements(gl.TRIANGLES,(b-a)*3,gl.UNSIGNED_INT,a*12);
    const hands=['Left','Right'];
    const behind=upperArms&&hands.filter(side=>packet.expression?.['upperArmBehind'+side+'Face']>.5);
    const foregroundUpperArms=upperArms&&hands.filter(side=>packet.expression?.['foreground'+side+'UpperArm']>.5);
    const depthLayer=contactDepthBuffers.get(packet.actionId)??contactDepthBuffers.get(null);
    const stampContact=depthLayer?.count&&hands.some(side=>['Hand','Sleeve','UpperArm'].some(
     part=>packet.expression?.['foreground'+side+part]>.5));
    if(stampContact){
     gl.stencilMask(4);gl.clearStencil(0);gl.clear(gl.STENCIL_BUFFER_BIT);gl.stencilMask(0);
    }
    const advancedSurfaces=[];
    // Bit four follows the actual depth winner, including its alpha discard.
    // Ordinary surfaces that subsequently cover a forced limb clear its mark.
    const drawContactRange=(range,forced=false,protectFace=false,palmPaint=null)=>{
     if(stampContact){
      if(forced)advancedSurfaces.push({range,protectFace,palmPaint});
      gl.enable(gl.STENCIL_TEST);gl.stencilMask(4);
      gl.stencilFunc(protectFace?gl.EQUAL:gl.ALWAYS,forced?4:0,protectFace?1:0);
      gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);
     }else if(protectFace)gl.enable(gl.STENCIL_TEST);
     drawRange(range);
     if(stampContact){
      gl.stencilMask(0);gl.stencilOp(gl.KEEP,gl.KEEP,gl.KEEP);gl.stencilFunc(gl.EQUAL,0,1);
     }
     if(stampContact||protectFace)gl.disable(gl.STENCIL_TEST);
    };
    if(behind?.length||foregroundUpperArms?.length){
     if(behind.length){
      // Mark only the visible paint of the registered face. Upper arms and
      // opted-in replacement sleeves can then pass in front of the torso.
      gl.enable(gl.STENCIL_TEST);gl.stencilMask(1);gl.clearStencil(0);gl.clear(gl.STENCIL_BUFFER_BIT);
      gl.stencilFunc(gl.ALWAYS,1,1);gl.stencilOp(gl.KEEP,gl.KEEP,gl.REPLACE);
      gl.disable(gl.DEPTH_TEST);gl.depthMask(false);gl.colorMask(false,false,false,false);
      gl.uniform1f(locations.faceMaskOwner,upperArms.faceOwner);
      drawRange(handFaces.base);
      gl.uniform1f(locations.faceMaskOwner,0);
      gl.colorMask(true,true,true,true);gl.depthMask(true);gl.enable(gl.DEPTH_TEST);gl.disable(gl.STENCIL_TEST);
      gl.stencilMask(0);gl.stencilFunc(gl.EQUAL,0,1);gl.stencilOp(gl.KEEP,gl.KEEP,gl.KEEP);
     }
     if(groupedBase)drawOccludedBase(groupedBase,baseBuffer,true);
     else drawRange([handFaces.base[0],upperArms.left[0]]);
     for(const side of hands){
      const protectFace=behind.includes(side), advance=foregroundUpperArms.includes(side);
      if(advance)gl.depthFunc(gl.ALWAYS);
      const sideKey=side.toLowerCase();
      drawContactRange(upperArms[sideKey],advance,protectFace);
      if(advance){
       const completion=scene.frontContactArmCompletions?.[sideKey];
       if(completion)drawContactRange(completion,true,protectFace);
       gl.depthFunc(gl.LEQUAL);
      }
     }
    }else if(groupedBase)drawOccludedBase(groupedBase,baseBuffer,false);
    else drawRange(handFaces.base);
    const active=hands.filter(side=>packet.expression?.['use'+side+'Hand']>.5||
     packet.expression?.['useFront'+side+'Hand']>.5);
    for(const side of hands){
     if(!active.includes(side))drawContactRange(handFaces['original'+side]);
    }
    drawContactRange(rearFill?[handFaces.underlay[0],rearFill.faces[0]]:handFaces.underlay);
    if(scene.frontContactArmCompletionActions?.includes(packet.actionId)){
     for(const side of hands){
      if(foregroundUpperArms.includes(side))continue;
      const protectFace=behind.includes(side);
      drawContactRange(scene.frontContactArmCompletions[side.toLowerCase()],false,protectFace);
     }
    }
    // Finish ordinary depth-tested surfaces first, then composite the two
    // foreground sleeves before either palm. Crossed wrists retain both hands.
    for(const foreground of [false,true]){
     gl.depthFunc(foreground?gl.ALWAYS:gl.LEQUAL);
     for(const part of ['Sleeve','Hand']){
      for(const side of active){
       const handWeight=packet.expression?.['foreground'+side+'Hand']??0;
       const weight=part==='Hand'?handWeight:(packet.expression?.['foreground'+side+'Sleeve']??0);
       if((weight>.5)!==foreground)continue;
       const [first,last]=handFaces['replacement'+side];
       const palm=scene.frontContactPalmFrom?.[side.toLowerCase()]??first;
       if(part==='Hand'){
        const material=palmMaterials?.[side.toLowerCase()];
        const weight=material?.actions.includes(packet.actionId)?packet.expression?.[material.weight]??0:0;
        const paint=weight>0?[...material.texelOffset,Math.min(weight,1)]:null;
        if(paint)gl.uniform3f(locations.palmMaterial,...paint);
        drawContactRange([palm,last],foreground,false,paint);
        if(weight>0)gl.uniform3f(locations.palmMaterial,0,0,0);
       }
       else if(first<palm){
        const protectFace=behind?.includes(side)&&foregroundUpperArms.includes(side);
        drawContactRange([first,palm],foreground,protectFace);
       }
      }
     }
    }
    gl.depthFunc(gl.LEQUAL);
    if(stampContact){
     // ALWAYS composites authored limb paint in layer order. Its final
     // triangle need not be the nearest surface of that very same sleeve.
     // Recover the physical front of the active limbs before comparing hair.
     gl.enable(gl.STENCIL_TEST);gl.colorMask(false,false,false,false);
     // A covered sample at the limb edge can sit in front of the strand even
     // when the pixel center alone is behind it. Check its four corners too.
     const halfPixelX=(viewBox[2]-viewBox[0])/(2*canvas.width);
     const halfPixelY=(viewBox[3]-viewBox[1])/(2*canvas.height);
     for(const [ox,oy] of [[0,0],[-halfPixelX,-halfPixelY],[halfPixelX,-halfPixelY],
                          [-halfPixelX,halfPixelY],[halfPixelX,halfPixelY]]){
      gl.uniform4f(locations.viewBox,viewBox[0]+ox,viewBox[1]+oy,viewBox[2]+ox,viewBox[3]+oy);
      for(const {range,protectFace,palmPaint} of advancedSurfaces){
       gl.stencilFunc(gl.EQUAL,4,protectFace?5:4);
       if(palmPaint)gl.uniform3f(locations.palmMaterial,...palmPaint);
       drawRange(range);
       if(palmPaint)gl.uniform3f(locations.palmMaterial,0,0,0);
      }
     }
     gl.uniform4fv(locations.viewBox,viewBox);
     gl.colorMask(true,true,true,true);gl.stencilFunc(gl.EQUAL,4,4);
     gl.enable(gl.CULL_FACE);gl.cullFace(gl.BACK);gl.depthFunc(gl.LESS);
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,depthLayer.elementBuffer);
     gl.drawElements(gl.TRIANGLES,depthLayer.count,gl.UNSIGNED_INT,0);
     gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,baseBuffer);
     gl.disable(gl.CULL_FACE);gl.depthFunc(gl.LEQUAL);
     gl.disable(gl.STENCIL_TEST);gl.stencilFunc(gl.EQUAL,0,1);
    }
    if(rearFill?.actionId===packet.actionId){
     // Far depth fills holes without replacing already drawn character paint.
     gl.depthRange(1,1);
     drawRange(rearFill.faces);
     gl.depthRange(0,1);
    }
   }else if(contact){
    // Use the authored upper arm, sleeve and palm volumes under real depth
    // testing. The whole-body directional atlas is only for the base mesh.
    const drawRange=([first,last])=>gl.drawElements(gl.TRIANGLES,(last-first)*3,gl.UNSIGNED_INT,first*12);
    const sides=['Left','Right'];
    const active=sides.filter(side=>packet.expression?.['use'+side+'Hand']>.5);
    drawRange(handFaces.base);
    for(const side of sides)if(!active.includes(side))drawRange(handFaces['original'+side]);
    gl.uniform1i(locations.obliqueContactPaint,1);
    for(const side of active){
     if(scene.frontContactArmCompletions)drawRange(scene.frontContactArmCompletions[side.toLowerCase()]);
     drawRange(handFaces['replacement'+side]);
    }
   }else if(groupedBase)drawOccludedBase(groupedBase,baseBuffer,false);
   else{
    const faceIndexCount=frontView?standardFaceCount*3:allAngleIndices;
    gl.drawElements(gl.TRIANGLES,faceIndexCount,gl.UNSIGNED_INT,0);
    if(safeRepair){
     // Keep the original RGBA and only re-rasterize zero-alpha matte
     // rejects when the resolved image confirms a same-owner opaque ring.
     const {width,height,colors}=matteTarget;
     gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);
     gl.blitFramebuffer(0,0,width,height,0,0,width,height,gl.COLOR_BUFFER_BIT,gl.NEAREST);
     gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);
     gl.clear(gl.DEPTH_BUFFER_BIT);
     gl.activeTexture(gl.TEXTURE0+repairUnit);
     gl.bindTexture(gl.TEXTURE_2D,colors[1]);
     gl.uniform1i(mattePass,1);
     gl.drawElements(gl.TRIANGLES,faceIndexCount,gl.UNSIGNED_INT,0);
    }
   }
   frames++;return true;
  }
  function readPixels(){
   if(!ready||disposed)throw Error('No readable context');
   const row=canvas.width*4;
   const raw=new Uint8Array(row*canvas.height),top=new Uint8Array(raw.length);
   gl.readPixels(0,0,canvas.width,canvas.height,gl.RGBA,gl.UNSIGNED_BYTE,raw);
   // Sub-byte coverage can write an ID while its RGBA8 alpha rounds to zero.
   if(faceIds)for(let i=0;i<raw.length;i+=4)if(raw[i+3]===0)raw.fill(0,i,i+3);
   for(let y=0;y<canvas.height;y++)top.set(raw.subarray(y*row,(y+1)*row),(canvas.height-y-1)*row);
   return top;
  }
  return {draw,setJointMatrices,initialization,contextLost(){ready=false;},contextRestored(){buildSync();rebuilds++;},readPixels,status(){
   const expressionStatus=expressions?.status()??{channels:[],unboundExpressions:[]};
   if(underpaintNames){
    expressionStatus.externalChannels=[...new Set([...(expressionStatus.externalChannels??[]),...underpaintNames])];
    expressionStatus.unboundExpressions=expressionStatus.unboundExpressions.filter(name=>!underpaintNames.has(name));
   }
   return {ready,disposed,frames,rebuilds,parallelShaderCompile,preparationSliceMaxMs:Math.max(0,...slices),internalAnimationLoop:false,vertices:count,gpuVertices:gpuVertexCount,indexedDrawing:true,triangles:triangles.length/3,joints:jointCount,expressions:expressionStatus};
  },dispose:disposeResources};
 }
 return {create,decodeSceneJSON,transparentCoverageEncoding:'rgb24-face-plus-one-alpha-reject-v1',faceIdEncoding:'rgb24-le-plus-one',materialIdEncoding:'rgb20-face-plus-one-bit20-side-bit21-state'};
});






