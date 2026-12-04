/* One local actor/RAF inside an already selected Codex host. No pet registration. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.PetNativePlayer=api;
})(globalThis,function(){
  'use strict';
  function measureActorBounds(scene,packet,actorId){
    const actor=scene.actors.find(actor=>actor.actor===actorId),deltas=new Map();
    const morphs=scene.expressionMorphs,weights={};
    for(const [key,value]of Object.entries(packet.expression||{})){
      const channel=morphs?.aliases?.[key]??key;
      if(morphs?.channels[channel])weights[channel]=Math.max(weights[channel]??0,value*(morphs.aliasScales?.[key]??1));
    }
    for(const [name,weight]of Object.entries(weights))if(weight!==0){
      const row=morphs.channels[name];
      row.indices.forEach((vertex,index)=>{
        if(vertex<actor.vertexOffset||vertex>=actor.vertexOffset+actor.vertices)return;
        const delta=deltas.get(vertex)||[0,0,0];row.deltas[index].forEach((value,axis)=>{delta[axis]+=value*weight;});deltas.set(vertex,delta);
      });
    }
    const minimum=[Infinity,Infinity,Infinity],maximum=[-Infinity,-Infinity,-Infinity];
    const root=packet.rootMatrix,yaw=packet.yaw??0,c=Math.cos(yaw),s=Math.sin(yaw),center=(scene.imageSize[0]-1)*.5;
    for(let vertex=actor.vertexOffset;vertex<actor.vertexOffset+actor.vertices;vertex++){
      const rest=scene.positions[vertex],delta=deltas.get(vertex),point=delta?rest.map((value,axis)=>value+delta[axis]):rest;
      let x=0,y=0,z=0;
      scene.skin_joints[vertex].forEach((joint,index)=>{
        const weight=scene.skin_weights[vertex][index];if(weight===0)return;
        const m=packet.jointMatrices[joint],r=scene.joint_rest[joint],a=point[0]-r[0],b=point[1]-r[1],d=point[2]-r[2];
        x+=weight*(m[0]*a+m[4]*b+m[8]*d+m[12]);y+=weight*(m[1]*a+m[5]*b+m[9]*d+m[13]);z+=weight*(m[2]*a+m[6]*b+m[10]*d+m[14]);
      });
      if(root){const a=x,b=y,d=z;x=root[0]*a+root[4]*b+root[8]*d+root[12];y=root[1]*a+root[5]*b+root[9]*d+root[13];z=root[2]*a+root[6]*b+root[10]*d+root[14];}
      const a=x-center,d=z;x=c*a+s*d+center;z=-s*a+c*d;
      [x,y,z].forEach((value,axis)=>{minimum[axis]=Math.min(minimum[axis],value);maximum[axis]=Math.max(maximum[axis],value);});
    }
    const bounds=[minimum[0],minimum[1],maximum[0],maximum[1]],view=scene.renderBounds||[0,0,...scene.imageSize];
    return {actor:actorId,vertices:actor.vertices,bounds,fullyOffstage:bounds[0]>=view[2]||bounds[2]<=view[0]||bounds[1]>=view[3]||bounds[3]<=view[1],renderBounds:[...view]};
  }
  async function loadPositionStream(entry,label,env=globalThis,options={},sourceResourceHashes={}){
      if(entry.positionFrames||entry.actionPositionClips)return;
      if(entry.scene.positionMode!=='world-stream'){
        if(entry.positionStreamURL||entry.positionStream)throw Error('Position stream requires world-stream scene: '+label);
        return;
      }
      if(entry.motions||entry.scene.motionTrack||options.samplePose||Object.keys(entry.performances||{}).length)
        throw Error('Actor-clock position stream cannot be combined with pose controllers: '+label);
      if(!entry.positionStreamURL||!/^[a-f0-9]{64}$/.test(entry.positionStreamSha256||''))
        throw Error('World-stream scene requires positionStreamURL and SHA256: '+label);
      const fetchResource=options.fetchResource??env.fetch.bind(env);
      const response=await fetchResource(entry.positionStreamURL);
      if(!response.ok)throw Error('Position stream HTTP failure: '+label);
      const bytes=await response.arrayBuffer();
      const hash=Array.from(new Uint8Array(await env.crypto.subtle.digest('SHA-256',bytes)),value=>value.toString(16).padStart(2,'0')).join('');
      if(hash!==entry.positionStreamSha256)throw Error('Position stream SHA256 mismatch: '+label);
      const stream=JSON.parse(new env.TextDecoder().decode(bytes));
      if(stream.schema==='pet-action-position-streams-v1'){
        if(!env.PetActionPositionRuntime)throw Error('action-position-runtime.js required');
        entry.actionPositionClips=env.PetActionPositionRuntime.prepare(entry.scene,stream,parsePositionStream);
        if(entry.actionPositionClips.expressionNames.length)entry.positionExpressionNames=entry.actionPositionClips.expressionNames;
      }else parsePositionStream(entry,stream,label);
      sourceResourceHashes[entry.positionStreamPath||entry.positionStreamURL]=hash;
    }
  function parsePositionStream(entry,stream,label){
      const length=entry.scene.positions.length*3;
      if(stream.schema!=='pet-position-stream-v1'||stream.clock!=='actor'||!['hold','linear'].includes(stream.sampleMode)||
        stream.vertexCount!==entry.scene.positions.length||!Array.isArray(stream.samples)||!stream.samples.length)
        throw Error('Invalid actor-clock position stream contract: '+label);
      if(stream.morphMode!==entry.scene.worldMorphMode||(stream.morphMode!==undefined&&stream.morphMode!=='skinned-rest-delta-v1'))
        throw Error('Position stream morph mode differs from scene: '+label);
      const worldMorph=stream.morphMode==='skinned-rest-delta-v1';
       const hasExpressions=stream.samples.some(sample=>Object.hasOwn(sample,'expression'));
      const frames=stream.samples.map((sample,index)=>{
        if(!Number.isFinite(sample.timeMs)||(index===0?sample.timeMs!==0:sample.timeMs<=stream.samples[index-1].timeMs)||
          !Array.isArray(sample.worldPositions)||sample.worldPositions.length!==length||
          sample.worldPositions.some(value=>typeof value!=='number'||!Number.isFinite(value)))
          throw Error('Invalid position stream sample '+index+': '+label);
        if(worldMorph&&(!Array.isArray(sample.jointMatrices)||sample.jointMatrices.length!==entry.scene.joint_rest.length||sample.jointMatrices.some(row=>!Array.isArray(row)||row.length!==16||row.some(value=>typeof value!=='number'||!Number.isFinite(value)))))
          throw Error('World morph sample requires same-clock jointMatrices '+index+': '+label);
         const expression=Object.hasOwn(sample,'expression')?sample.expression:{};
         if(Object.hasOwn(sample,'expression')&&(!expression||typeof expression!=='object'||Array.isArray(expression)||Object.entries(expression).some(([name,value])=>!name||typeof value!=='number'||!Number.isFinite(value)||value<(['eyeYaw','eyePitch'].includes(name.split('.').at(-1))?-1:0)||value>1)))
           throw Error('Position stream expression needs normalized named weights '+index+': '+label);
         return {timeMs:sample.timeMs,worldPositions:new Float64Array(sample.worldPositions),...(worldMorph?{jointMatrices:sample.jointMatrices}:{}),...(hasExpressions?{expression}:{})};
      });
      entry.positionFrames=frames;
      entry.positionSampleMode=stream.sampleMode;
       if(hasExpressions)entry.positionExpressionNames=[...new Set(frames.flatMap(frame=>Object.keys(frame.expression)))];
      if(stream.sampleMode==='linear'){
        entry.positionBuffer=new Float64Array(length);
        if(worldMorph)entry.positionMatrixBuffer=frames[0].jointMatrices.map(()=>Array(16).fill(0));
      }
  }

  function samplePositionPacket(entry,time){
    const frames=entry.positionFrames;let low=0,high=frames.length-1;
    while(low<high){const mid=Math.ceil((low+high)/2);if(frames[mid].timeMs<=time)low=mid;else high=mid-1;}
    const frame=frames[low],next=frames[low+1];
    if(entry.positionSampleMode!=='linear'||!next||time<=frame.timeMs)return {worldPositions:frame.worldPositions,...(frame.jointMatrices?{jointMatrices:frame.jointMatrices}:{}),...(frame.expression?{expression:frame.expression}:{})};
    const fraction=(time-frame.timeMs)/(next.timeMs-frame.timeMs),points=entry.positionBuffer;
    for(let i=0;i<points.length;i++)points[i]=frame.worldPositions[i]+fraction*(next.worldPositions[i]-frame.worldPositions[i]);
    const expression=entry.positionExpressionNames?{expression:Object.fromEntries(entry.positionExpressionNames.map(name=>[name,(frame.expression[name]??0)+fraction*((next.expression[name]??0)-(frame.expression[name]??0))]))}:{};
    if(frame.jointMatrices){
      const matrices=entry.positionMatrixBuffer;
      for(let joint=0;joint<matrices.length;joint++)for(let k=0;k<16;k++)matrices[joint][k]=frame.jointMatrices[joint][k]+fraction*(next.jointMatrices[joint][k]-frame.jointMatrices[joint][k]);
      return {worldPositions:points,jointMatrices:matrices,...expression};
    }
    return {worldPositions:points,...expression};
  }
  function samplePositionStream(entry,time){return samplePositionPacket(entry,time).worldPositions;}
  async function install(config,env=globalThis,options={}){
    options={...options,fetchResource:options.fetchResource??env.fetch.bind(env)};
    if(typeof options.fetchResource!=='function')throw Error('fetchResource must be a function');
    const runtimeProvenance=options.runtimeProvenance||{};
    if(options.samplePose!==undefined&&typeof options.samplePose!=='function')throw Error('samplePose must be a function');
    if(options.releasePreviousOwner!==undefined&&typeof options.releasePreviousOwner!=='function')
      throw Error('releasePreviousOwner must be a function');
    for(const name of ['onEntryComplete','onExitComplete'])if(options[name]!==undefined&&typeof options[name]!=='function')throw Error(name+' must be a function');
    const button=env.document.querySelector('[data-testid="avatar-mascot-button"]');
    const sprite=button?.querySelector('[data-codex-pet-state]');
    if(!env.electronBridge||sprite?.dataset.codexPetId!==config.binding.hostId)throw Error('Native host mismatch');
    let outfitId=config.defaultOutfit||'default';
    const outfitEntries=config.outfits||{[outfitId]:{scene:config.scene,motions:config.motions,motionSha256:config.motionSha256}};
    const sourceResourceHashes={};
    const initialResourceStart=env.performance.now();
    let active=await loadResources(outfitEntries[outfitId],'outfit '+outfitId);
    const initialResourceWallMs=env.performance.now()-initialResourceStart;
    let soloActive=active;
    if(active.actionPositionClips&&Object.keys(active.performances||{}).length)
      throw Error('Action position playback does not support performances');
    let motion=active.actionPositionClips?env.PetActionPositionRuntime.create(active.scene,active.actionPositionClips,samplePositionPacket):
      active.motions?env.PetTransitionRuntime.create(active.scene,active.motions):null;
    const taskStates=['running','waiting','failed','review'];
    const holdAction='interaction.drag.hold',releaseAction='interaction.drag.release';
    const clipsFor=entry=>entry.actionPositionClips?.clips??entry.motions?.actions??{};
    const onDemand=id=>id&&id!=='idle'&&!id.startsWith('interaction.drag.')&&Object.hasOwn(clipsFor(soloActive),id)&&
      (clipsFor(soloActive)[id].playback==='on-demand'||id.startsWith('dance.')||id.startsWith('motion.'));
    const automaticAction=id=>soloActionIds.includes(id)&&!onDemand(id);
    const hasDragPair=clips=>Object.hasOwn(clips,holdAction)&&Object.hasOwn(clips,releaseAction);
    let soloActionIds=motion?motion.actions():[],actionIds=[];
    function refreshActions(){
      const ids=hasDragPair(clipsFor(soloActive))?soloActionIds:soloActionIds.filter(id=>id!==holdAction&&id!==releaseAction);
      actionIds=[...new Set([...ids,...Object.keys(soloActive.performances||{})])];
    }
    refreshActions();
    if(motion&&!active.actionPositionClips&&!soloActionIds.includes('idle'))throw Error('Motion library must contain idle');
    let track=active.scene.motionTrack;
    if(track!==undefined&&(!Array.isArray(track.samples)||!track.samples.length||
      track.samples.some((sample,index)=>!Number.isFinite(sample.timeMs)||sample.timeMs<0||
        (index&&sample.timeMs<=track.samples[index-1].timeMs))))throw Error('Motion track needs increasing nonnegative sample times');
    let actionMenu=null,outfitMenu=null,actionPicker=null;
    function fitCanvas(target,scene){
      const bounds=sprite.getBoundingClientRect(),hostBounds=button.getBoundingClientRect(),dpr=env.devicePixelRatio||1;
      const fit=Math.min(bounds.width/scene.imageSize[0],bounds.height/scene.imageSize[1]);
      const view=scene.renderBounds||[0,0,...scene.imageSize];
      const width=(view[2]-view[0])*fit,height=(view[3]-view[1])*fit;
      const left=bounds.left-hostBounds.left-button.clientLeft+(bounds.width-scene.imageSize[0]*fit)/2+view[0]*fit;
      const top=bounds.top-hostBounds.top-button.clientTop+bounds.height-scene.imageSize[1]*fit+view[1]*fit;
      Object.assign(target.style,{width:width+'px',height:height+'px',left:left+'px',top:top+'px'});
      const pixelsX=Math.max(1,Math.round(width*dpr)),pixelsY=Math.max(1,Math.round(height*dpr));
      if(target.width!==pixelsX)target.width=pixelsX;if(target.height!==pixelsY)target.height=pixelsY;
      return {sourceScale:fit,renderBounds:[...view],cssLeft:left,cssTop:top,cssWidth:width,cssHeight:height,
        pixelWidth:pixelsX,pixelHeight:pixelsY,expanded:view[0]!==0||view[1]!==0||view[2]!==scene.imageSize[0]||view[3]!==scene.imageSize[1],
        nativeWindowBoundsAcknowledged:false};
    }
    function releaseFallback(image){URL.revokeObjectURL(image.src);image.remove();image.src='';}
    async function prepareDisplay(scene,current=null){
      const canvas=current?current.canvas:env.document.createElement('canvas'),fallback=env.document.createElement('img');
      canvas.dataset.petLocalCanvas='true';fallback.dataset.petLocalFallback='true';
      for(const element of current?[fallback]:[canvas,fallback])Object.assign(element.style,{position:'absolute',left:'0',top:'0',
        width:'100%',height:'100%',pointerEvents:'none',display:'none',zIndex:'20'});
      fallback.style.objectFit='contain';fallback.style.objectPosition='center bottom';fallback.alt='';
      const response=await options.fetchResource(new URL(scene.textureURL,options.baseURL||env.location.href));
      if(!response.ok)throw Error('Fallback image HTTP '+response.status);
      fallback.src=URL.createObjectURL(await response.blob());
      try{
        await fallback.decode();
        const renderer=current?current.renderer:await env.PetModelRenderer.create(canvas,scene,{baseURL:options.baseURL||env.location.href,fetchResource:options.fetchResource});
        if(current){
          if(typeof renderer.prepareScene!=='function')throw Error('Atomic scene replacement is unavailable');
          const prepared=await renderer.prepareScene(scene,{baseURL:options.baseURL||env.location.href,fetchResource:options.fetchResource});
          return {canvas,fallback,renderer,layout:null,prepared,shared:true};
        }
        const layout=fitCanvas(canvas,scene);return {canvas,fallback,renderer,layout,shared:false};
      }catch(error){releaseFallback(fallback);throw error;}
    }
    function releaseCandidate(display){
      if(display.shared)display.renderer.abortPrepared(display.prepared);
      else{display.renderer.dispose();display.canvas.remove();}
      releaseFallback(display.fallback);
    }
    let retainedSoloDisplay=null;
    function releaseRetainedSolo(){
      if(!retainedSoloDisplay)return;
      releaseCandidate(retainedSoloDisplay);
      retainedSoloDisplay=null;
    }
    let {canvas,fallback,renderer,layout}=await prepareDisplay(active.scene);
    // Decode first, then release the old owner and capture its restored host.
    let binding;
    try{
      env.__petNativePlayer?.stop('replaced');
      if(options.releasePreviousOwner)await options.releasePreviousOwner();
      if(button.querySelector('canvas'))throw Error('Existing host canvas owner must be explicitly released');
      binding=env.PetHostBinding.createHostBinding(config.binding,env);
    }catch(error){renderer.dispose();releaseFallback(fallback);throw error;}
    button.append(canvas,fallback);
    let stopped=false,actorMs=0,previous=env.performance.now(),heartbeat=previous,visible=true;
    let windowEnvelope=null;
    let requestId=null,timer=null,frames=0,usingFallback=false,lastError=null,actionUntil=0;
    let lastDisplayedPacket=null,reviewYaw=null,drawnReviewYaw=null,reviewPlayback=null;
    let manualAction=null,manualActionTask=null,manualActionOnce=false,lastMotionPacket=null,switching=false,controllerGeneration=0,disposedOutfitRenderers=0;
    function clearNamedAction(){
      if(!onDemand(manualAction))return;
      manualAction=null;manualActionTask=null;manualActionOnce=false;
      if(actionMenu)actionMenu.value='';
    }
    let performanceId=null,performanceStartMs=0,performanceSampler=null,pendingPerformance=null,displayRequest=0,performanceTask=null;
    let lastPerformancePacket=null;
    let displayPromise=null;
    let pendingOutfitId=null;
    let displayStartedAt=previous;
    let mainDisplayBridge=null,lastMainDisplayBridge=null;
    let performanceLifecycle=null,performanceMainOverride=false,exitOverridePending=false,queuedPerformance=null;
    let entryNotified=false,exitNotified=false,exitBlocked=false,partnerExitBounds=null,lastPerformanceEvent=null,performanceEventSerial=0;
    const participantClocks=new Map();let performanceClockBase=null,performanceClockKey=null;
    env.__petNativePlayerStopReason=null;
    env.__petNativePlayerLastOperation=null;
    const intentHistory=[];let lastRequested=null,motionSeed;
    function motionIntent(method,...args){
      const previousBridge=mainDisplayBridge,result=motion[method](...args);intentHistory.push({method,args});
      if(previousBridge&&(!performanceId||(performanceMainOverride&&!exitOverridePending))){
        const incomingMotion=motion;
        mainDisplayBridge=env.PetTransitionRuntime.createPoseBridge(soloActive.scene,{
          sourceAt:time=>previousBridge.sample(time),incomingAt:time=>incomingMotion.sampleAt(time),startClockMs:actorMs,bridgeMs:240});
        lastMainDisplayBridge=mainDisplayBridge.status();
      }
      return result;
    }
    const input={held:false,dragged:false,pointerId:null,x:null,y:null,downX:0,downY:0,action:'idle'};
    const gaze={yaw:0,pitch:0,nearby:false};
    function mainDescriptor(scene,isPerformance){
      const actor=scene.actors?.find(actor=>actor.actor==='main');
      return {offset:actor?.jointOffset??0,count:actor?.joints??scene.joint_parents.length,prefix:isPerformance?'main.':''};
    }
    function mainPacket(pose,descriptor){
      const expression={};
      for(const [key,value]of Object.entries(pose.expression||{})){
        if(descriptor.prefix){if(key.startsWith(descriptor.prefix))expression[key.slice(descriptor.prefix.length)]=value;}
        else expression[key]=value;
      }
      const start=descriptor.offset,end=start+descriptor.count;
      const deltas=pose.localPositionDeltas?.slice(start,end);
      const stretch=pose.skinStretch?.filter(([joint])=>joint>=start&&joint<end).map(([joint,row])=>[joint-start,row]);
      return {...pose,jointMatrices:pose.jointMatrices.slice(start,end),expression,
        ...(deltas?{localPositionDeltas:deltas}:{}),...(stretch?{skinStretch:stretch}:{})};
    }
    function replaceMain(pose,main,descriptor){
      const jointMatrices=pose.jointMatrices.slice(),expression=descriptor.prefix?
        Object.fromEntries(Object.entries(pose.expression||{}).filter(([key])=>!key.startsWith(descriptor.prefix))):{};
      main.jointMatrices.forEach((matrix,index)=>{jointMatrices[descriptor.offset+index]=matrix;});
      for(const [key,value]of Object.entries(main.expression||{}))expression[descriptor.prefix+key]=value;
      const start=descriptor.offset,end=start+descriptor.count;
      const deltas=pose.localPositionDeltas||main.localPositionDeltas?jointMatrices.map((_,joint)=>
        (joint>=start&&joint<end?main.localPositionDeltas?.[joint-start]:pose.localPositionDeltas?.[joint])??[0,0,0]):null;
      const stretch=pose.skinStretch||main.skinStretch?[
        ...(pose.skinStretch??[]).filter(([joint])=>joint<start||joint>=end),
        ...(main.skinStretch??[]).map(([joint,row])=>[start+joint,row])]:null;
      return {...pose,jointMatrices,expression,mainDisplayTransition:main.transition,
        ...(deltas?{localPositionDeltas:deltas}:{}),...(stretch?{skinStretch:stretch}:{})};
    }
    function displayedPacket(pose){
      if(!mainDisplayBridge)return pose;
      if(actorMs>=mainDisplayBridge.status().endClockMs){mainDisplayBridge=null;return pose;}
      return replaceMain(pose,mainDisplayBridge.sample(actorMs),mainDescriptor(active.scene,Boolean(performanceId)));
    }
    function applyView(entry,pose){
      if(entry.scene.gazeEyes?.length&&(!entry.positionExpressionNames||gaze.nearby)){
        const expression={...pose.expression};
        for(const prefix of new Set(entry.scene.gazeEyes.filter(eye=>!eye.actorPrefix||eye.actorPrefix==='main').map(eye=>eye.actorPrefix?eye.actorPrefix+'.':''))){
          expression[prefix+'eyeYaw']=gaze.yaw;expression[prefix+'eyePitch']=gaze.pitch;
        }
        pose={...pose,expression};
      }
      return reviewYaw===null?pose:{...pose,yaw:(reviewYaw%360)*Math.PI/180};
    }
    function notifyPerformance(type){
      lastPerformanceEvent={type,serial:++performanceEventSerial,actionId:performanceId,outfitId,actorMs,elapsedMs:actorMs-performanceStartMs,partnerBounds:partnerExitBounds};
      env.dispatchEvent(new env.CustomEvent('pet-performance-phase',{detail:lastPerformanceEvent}));
      const callback=type==='entry-complete'?options.onEntryComplete:options.onExitComplete;
      if(callback)callback(lastPerformanceEvent);
    }
    function lifecycleExit(){
      if(!performanceMainOverride)exitOverridePending=true;
      performanceMainOverride=true;queuedPerformance=null;performanceTask=sprite.dataset.codexPetState;
    }
    function saveParticipantClock(){
      if(performanceClockBase&&performanceClockKey){
        const elapsed=Math.max(0,actorMs-performanceStartMs);
        participantClocks.set(performanceClockKey,Object.fromEntries(Object.entries(performanceClockBase.partner).map(([key,value])=>[key,value+elapsed])));
      }
    }
    function centerGaze(){gaze.yaw=0;gaze.pitch=0;gaze.nearby=false;}
    function pointerGaze(x,y){
      const bounds=sprite.getBoundingClientRect(),draw=canvas.getBoundingClientRect(),margin=64;
      const left=Math.min(bounds.left,draw.left),right=Math.max(bounds.right,draw.right);
      const top=Math.min(bounds.top,draw.top),bottom=Math.max(bounds.bottom,draw.bottom);
      if(x<left-margin||x>right+margin||y<top-margin||y>bottom+margin){centerGaze();return;}
      gaze.yaw=Math.max(-1,Math.min(1,(x-(bounds.left+bounds.width/2))/(bounds.width/2)));
      gaze.pitch=Math.max(-1,Math.min(1,(y-(bounds.top+bounds.height/2))/(bounds.height/2)));
      gaze.nearby=true;
    }
    function packet(){
      if(active.positionFrames)return positionPacket(active,actorMs,{});
      if(options.samplePose)return displayedPacket(options.samplePose(active.scene,{actorMs,input:{...input},task:sprite.dataset.codexPetState}));
      if(motion){
        const task=sprite.dataset.codexPetState,taskAction='task.'+task;
        let desired=manualAction||(taskStates.includes(task)&&automaticAction(taskAction)?
          taskAction:(soloActive.actionPositionClips?.defaultAction??'idle'));
        if(input.action==='click'&&automaticAction('gesture.showcase'))desired='gesture.showcase';
        if(desired!==lastRequested){lastMotionPacket=motionIntent('sample',actorMs,desired,'scheduler');lastRequested=desired;}
        else lastMotionPacket=motion.sample(actorMs,desired,'scheduler');
        if(performanceSampler){
          const elapsed=Math.max(0,actorMs-performanceStartMs);
          lastPerformancePacket=performanceSampler.sample(performanceId,elapsed);
          lastPerformancePacket.sourceActorClocks=Object.fromEntries(Object.entries(active.motions.actorClockOffsets||{}).map(([actor,offset])=>
            [actor,Object.fromEntries(Object.entries(offset).map(([clock,value])=>[clock,value+elapsed]))]));
          lastPerformancePacket.actorClocks=performanceClockBase?{
            main:{actorClockMs:actorMs,secondaryClockMs:actorMs},
            partner:Object.fromEntries(Object.entries(performanceClockBase.partner).map(([key,value])=>[key,value+elapsed]))}:lastPerformancePacket.sourceActorClocks;
          if(performanceMainOverride){
            const descriptor=mainDescriptor(active.scene,true);
            if(exitOverridePending){
              const previousBridge=mainDisplayBridge,sampler=performanceSampler,start=performanceStartMs,id=performanceId,incomingMotion=motion;
              mainDisplayBridge=env.PetTransitionRuntime.createPoseBridge(soloActive.scene,{
                sourceAt:time=>previousBridge?previousBridge.sample(time):mainPacket(sampler.sample(id,Math.max(0,time-start)),descriptor),
                incomingAt:time=>incomingMotion.sampleAt(time),startClockMs:actorMs,bridgeMs:240});
              lastMainDisplayBridge=mainDisplayBridge.status();exitOverridePending=false;
            }
            return displayedPacket(replaceMain(lastPerformancePacket,lastMotionPacket,descriptor));
          }
          return displayedPacket(lastPerformancePacket);
        }
        return displayedPacket(lastMotionPacket);
      }
      if(!track)return {};
      const duration=track.durationMs??track.samples.at(-1).timeMs;
      const time=track.loop&&duration>0?actorMs%duration:actorMs;
      let sample=track.samples[0];
      for(const next of track.samples){if(next.timeMs>time)break;sample=next;}
      return sample; // Authored samples; no matrix interpolation that changes bone lengths.
    }
    let pressedAt=0;
    function beginDrag(){
      input.dragged=true;input.action='drag-hold';
      if(motion&&hasDragPair(clipsFor(soloActive)))
        lastMotionPacket=motionIntent('beginDrag',actorMs);
    }
    function release(cancelled=true){
      if(input.dragged&&motion?.status().actionId===holdAction)lastMotionPacket=motionIntent('endDrag',actorMs);
      const completed=input.held&&!cancelled;
      if(completed&&!input.dragged)clearNamedAction();
      input.action=completed?(input.dragged?'drag-release':'click'):'idle';
      const semantic=input.action==='drag-release'?'interaction.drag.release':'gesture.showcase';
      actionUntil=actorMs+(soloActive.motions?.actions[semantic]?.durationMs??240);
      input.held=false;input.dragged=false;input.pointerId=null;
    }
    const down=event=>{
      if(event.button!==0||input.held||!button.contains(event.target)||event.target.closest?.('[data-petgen-action-picker]'))return;
      failActionReview('Native action review was interrupted by pointer input');
      interruptPerformance('pointer input');
      input.held=true;input.pointerId=event.pointerId;input.downX=event.clientX;input.downY=event.clientY;
      input.x=event.clientX;input.y=event.clientY;input.action='pressed';pressedAt=actorMs;
      pointerGaze(input.x,input.y);
    };
    const move=event=>{
      if(input.held&&event.pointerId!==input.pointerId)return;
      input.x=event.clientX;input.y=event.clientY;
      pointerGaze(input.x,input.y);
      if(input.held&&!input.dragged&&Math.hypot(input.x-input.downX,input.y-input.downY)>4)beginDrag();
    };
    const up=event=>{if(input.pointerId===event.pointerId)release(false);};
    const cancel=event=>{
      if(event.pointerId!==undefined&&event.pointerId!==input.pointerId)return;
      release(true);centerGaze();
    };
    const outside=event=>{if(event.relatedTarget===null)centerGaze();};
    const hidden=()=>{if(env.document.visibilityState==='hidden'){release();centerGaze();}previous=env.performance.now();};
    const listeners=[['pointerdown',down],['pointermove',move],['pointerup',up],['pointercancel',cancel],
      ['lostpointercapture',cancel],['blur',cancel],['pointerout',outside]];
    listeners.forEach(([name,handler])=>env.addEventListener(name,handler,true));
    env.document.addEventListener('visibilitychange',hidden);
    function stop(reason='stopped'){
      if(stopped)return;stopped=true;lastError=reason;
      env.__petNativePlayerStopReason=reason;
      if(env.__petNativePlayerLastOperation&&switching){
        env.__petNativePlayerLastOperation.stopReason=reason;
        env.__petNativePlayerLastOperation.stopWallMs=env.performance.now();
        env.__petNativePlayerLastOperation.sinceHeartbeatMs=env.performance.now()-heartbeat;
        env.__petNativePlayerLastOperation.sinceDisplayStartMs=env.performance.now()-displayStartedAt;
      }
      env.cancelAnimationFrame(requestId);env.clearInterval(timer);
      listeners.forEach(([name,handler])=>env.removeEventListener(name,handler,true));
      env.document.removeEventListener('visibilitychange',hidden);
      try{releaseRetainedSolo();renderer.dispose();}finally{
        canvas.remove();releaseFallback(fallback);actionPicker?.destroy();actionMenu?.remove();outfitMenu?.remove();binding.restoreWindowEnvelope();binding.restoreHost();
        if(env.__petNativePlayer===player)delete env.__petNativePlayer;
      }
    }
    function hasVisibleBox(element){
      if(!element.checkVisibility({opacityProperty:true,visibilityProperty:true}))return false;
      const bounds=element.getBoundingClientRect();
      return bounds.width>0&&bounds.height>0;
    }
    function modelVisible(){
      return !stopped&&visible&&!env.document.hidden&&binding.matches()&&canvas.parentNode===button&&
        !usingFallback&&lastDisplayedPacket!==null&&hasVisibleBox(canvas);
    }
    function status(){const transition=motion?.status();return {...runtimeProvenance,hostId:binding.hostId,characterId:binding.characterId,packageVersion:binding.packageVersion,
      sourceResourceHashes:{...sourceResourceHashes},initialResourceWallMs,
      positionStream:active.positionFrames?{sha256:active.positionStreamSha256,clock:'actor',sampleMode:active.positionSampleMode,samples:active.positionFrames.length}:null,
      activeResourcePaths:[...new Set([soloActive.scenePath,soloActive.motionPath,active.scenePath,active.motionPath].filter(Boolean))],
      actorMs,input:{...input},frames,stopped,lastError,usingFallback,visible:visible&&env.document.visibilityState!=='hidden',modelVisible:modelVisible(),
      canvasCount:canvas.isConnected&&canvas.parentNode===button?1:0,
      ...(options.reviewCamera?{drawnReviewYaw,reviewPlayback:reviewPlayback?{...reviewPlayback}:null}:{}),
      outfitId,outfitIds:Object.keys(outfitEntries),switchingOutfit:switching,controllerGeneration,disposedOutfitRenderers,activeControllerCount:stopped?0:1,
      renderLayout:{...layout},
      windowEnvelope:windowEnvelope?{...windowEnvelope}:null,
      gaze:{...gaze,bound:Boolean(active.scene.gazeEyes?.length),eyeCount:active.scene.gazeEyes?.length??0,
        unboundExpressions:active.scene.gazeEyes?.length?[]:['eyeYaw','eyePitch'],visualPassed:false},
      performanceId,pendingPerformance,pendingOutfitId,performanceStartMs,performanceElapsedMs:performanceId?actorMs-performanceStartMs:null,
      performanceActorClocks:performanceId?lastPerformancePacket?.actorClocks??null:null,
      performanceSourceActorClocks:performanceId?lastPerformancePacket?.sourceActorClocks??null:null,
      lastPerformanceEvent,
      performanceLifecycle:performanceLifecycle?{...performanceLifecycle,phase:actorMs-performanceStartMs<performanceLifecycle.entryEndMs?'entry':actorMs-performanceStartMs<performanceLifecycle.exitStartMs?'interaction':'exit',mainOverride:performanceMainOverride,queuedPerformance,entryNotified,exitNotified,exitBlocked,partnerExitBounds,lastEvent:lastPerformanceEvent}:null,
      mainDisplayTransition:mainDisplayBridge?.status()??lastMainDisplayBridge,
      displayOperation:env.__petNativePlayerLastOperation?{...env.__petNativePlayerLastOperation}:null,
      poseMode:active.actionPositionClips?'action-world-position-stream':active.positionFrames?'world-position-stream':options.samplePose?'external-sampler':performanceSampler?'performance-timeline':motion?'so3-hermite-fk':track?'authored-samples':'bind-pose',
      motionReady:Boolean(active.positionFrames||options.samplePose||motion||track),actionId:performanceMainOverride?transition?.actionId??'idle':performanceId??transition?.actionId??'idle',
      actionStartMs:performanceId&&!performanceMainOverride?performanceStartMs:transition?.actionStartMs??0,manualAction,
      actionIds,motion:transition??null,c2TransitionPassed:false,
      actionElapsedMs:actorMs-(performanceId&&!performanceMainOverride?performanceStartMs:transition?.actionStartMs??0),motionSampleTimeMs:(performanceId&&!performanceMainOverride?lastPerformancePacket:lastMotionPacket)?.sampleTimeMs??null,
      motionSourceFrames:(performanceId&&!performanceMainOverride?lastPerformancePacket:lastMotionPacket)?.sourceFrames??null,
      motionClockMs:(performanceId&&!performanceMainOverride?lastPerformancePacket:lastMotionPacket)?.clockMs??null,soloMotionClockMs:lastMotionPacket?.clockMs??null,motionSha256:performanceMainOverride?soloActive.motionSha256:active.motionSha256??null,
      performanceMotionSha256:performanceId?active.motionSha256:null,
      renderer:renderer.status(),nativeVisualPassed:false};}
    function interruptPerformance(reason,clearManual=true){
      if(!performanceId&&!pendingPerformance)return;
      if(performanceId&&performanceLifecycle&&!exitNotified){
        if(clearManual)manualAction=null;lifecycleExit();return;
      }
      displayRequest++;pendingPerformance=null;pendingOutfitId=null;switching=false;if(clearManual)manualAction=null;
      if(performanceId)changeDisplay(outfitId,null).catch(error=>{lastError=reason+': '+error.message;});
    }
    async function loadResources(entry,label){
      if(entry.scene){await loadPositionStream(entry,label,env,options,sourceResourceHashes);return entry;}
      const [sceneResponse,motionResponse]=await Promise.all([options.fetchResource(entry.sceneURL),entry.positionStreamURL&&!entry.motionURL?null:options.fetchResource(entry.motionURL)]);
      if(!sceneResponse.ok||(motionResponse&&!motionResponse.ok))throw Error('Local model resource HTTP failure: '+label);
      const [sceneBytes,motionBytes]=await Promise.all([sceneResponse.arrayBuffer(),motionResponse?motionResponse.arrayBuffer():null]);
      const hashed=await Promise.all([sceneBytes,motionBytes].map(async bytes=>bytes===null?null:Array.from(new Uint8Array(await env.crypto.subtle.digest('SHA-256',bytes)),value=>value.toString(16).padStart(2,'0')).join('')));
      if(motionBytes!==null&&hashed[1]!==entry.motionSha256)throw Error('Local model motion SHA256 mismatch: '+label);
      if(entry.sceneSha256&&hashed[0]!==entry.sceneSha256)throw Error('Local model scene SHA256 mismatch: '+label);
      const decoder=new env.TextDecoder();
      entry.sceneDecodeTimings=[];
      const scene=await env.PetModelRenderer.decodeSceneJSON(decoder.decode(sceneBytes),{onPhase:record=>entry.sceneDecodeTimings.push(record)});
      const motions=motionBytes===null?null:JSON.parse(decoder.decode(motionBytes));
      scene.textureURL=entry.textureURL;
      if(entry.backTextureURL)scene.backTextureURL=entry.backTextureURL;
      if(entry.directionalPaintURL)scene.directionalPaint.textureURL=entry.directionalPaintURL;
      if(entry.directionalFlowURL)scene.directionalFlow.textureURL=entry.directionalFlowURL;
      if(entry.directionalCutoutURL)scene.directionalCutout.textureURL=entry.directionalCutoutURL;
      if(entry.frontUnderpaintURL)scene.frontUnderpaint.textureURL=entry.frontUnderpaintURL;
      if(entry.materialEvidenceFrontURL)scene.materialEvidence.front.textureURL=entry.materialEvidenceFrontURL;
      if(entry.materialEvidenceBackURL)scene.materialEvidence.back.textureURL=entry.materialEvidenceBackURL;
      const groups=[scene.expressionMaterials||{},...(scene.expressionMaterialGroups||[]).map(group=>group.materials)];
      for(const resource of entry.materialURLs||[])groups[resource.groupIndex][resource.material].textureURL=resource.url;
      if(entry.scenePath)sourceResourceHashes[entry.scenePath]=hashed[0];
      if(motionBytes!==null&&entry.motionPath)sourceResourceHashes[entry.motionPath]=hashed[1];
      entry.scene=scene;entry.motions=motions;entry.loadedFromResources=true;await loadPositionStream(entry,label,env,options,sourceResourceHashes);return entry;
    }
    function positionPacket(entry,time,pose){
      if(!entry.positionFrames)return pose;
      return {...pose,...samplePositionPacket(entry,time)};
    }
    async function loadPerformance(entry,actionId){
      await loadResources(entry,actionId);
      if(!Object.hasOwn(entry.motions.actions,actionId))throw Error('Performance timeline action is absent: '+actionId);
      return entry;
    }
    async function selectOutfit(nextId){
      if(nextId!==outfitId)failActionReview('Native action review was interrupted by an outfit change');
      return changeDisplay(nextId,switching?pendingPerformance:performanceId);
    }
    function changeDisplay(nextId,nextPerformance=null){
      if(switching&&nextId===pendingOutfitId&&nextPerformance===pendingPerformance)return displayPromise;
      if(switching){displayRequest++;pendingPerformance=null;pendingOutfitId=null;switching=false;}
      displayPromise=prepareDisplayChange(nextId,nextPerformance);return displayPromise;
    }
    async function prepareDisplayChange(nextId,nextPerformance){
      if(stopped)throw Error('Player stopped');
      if(switching)throw Error('Outfit switch already in progress');
      if(!Object.hasOwn(outfitEntries,nextId))throw Error('Unknown local outfit: '+nextId);
      if(nextId===outfitId&&nextPerformance===performanceId)return status();
      const nextSolo=outfitEntries[nextId];let entry=nextPerformance?nextSolo.performances?.[nextPerformance]:nextSolo;
      if(!entry)throw Error('Performance is unavailable for outfit: '+nextPerformance);
      switching=true;pendingPerformance=nextPerformance;pendingOutfitId=nextId;displayStartedAt=env.performance.now();const request=++displayRequest;
      const operation={request,outfitId:nextId,performanceId:nextPerformance,startWallMs:displayStartedAt,stage:'resources'};
      env.__petNativePlayerLastOperation=operation;
      let candidate=null,nextMotion=null,nextPacket=null,nextSampler=null,nextLifecycle=null,retainedScene=null;
      let nextMainBridge=null;
      let nextHistory=intentHistory,nextRequested=null,nextManualAction=null,nextSeed;
      const sourceMotion=motion,sourceSampler=performanceSampler,sourcePerformance=performanceId,sourceStart=performanceStartMs,sourceOverride=performanceMainOverride;
      const sourceDescriptor=mainDescriptor(active.scene,Boolean(sourcePerformance));
      const preservePerformance=performanceId===nextPerformance;
      let nextStart=preservePerformance?performanceStartMs:actorMs;
      const requestedTask=sprite.dataset.codexPetState;
      try{
        await loadResources(nextSolo,'outfit '+nextId);
        if(nextPerformance)entry=await loadPerformance(entry,nextPerformance);
        operation.sceneDecodeTimings=entry.sceneDecodeTimings??[];
        const lifecycle=entry.scene.performance;
        if(nextPerformance&&Number.isFinite(lifecycle?.entryEndMs)){
          const duration=entry.motions.actions[nextPerformance].durationMs;
          if(!(lifecycle.entryEndMs>=0&&lifecycle.exitStartMs>=lifecycle.entryEndMs&&lifecycle.exitStartMs<=duration)||lifecycle.phaseAwareAbortSupported!==false)
            throw Error('Unsupported authored partner lifecycle');
          nextLifecycle={entryEndMs:lifecycle.entryEndMs,exitStartMs:lifecycle.exitStartMs,durationMs:duration,offstageSide:'right',abortPolicy:'continue-partner-original-clock-through-exit'};
          if(preservePerformance&&performanceLifecycle&&!exitNotified){
            const previous=active.scene.actors.find(actor=>actor.actor==='partner'),incoming=entry.scene.actors.find(actor=>actor.actor==='partner');
            if((previous.characterId??previous.sourceSha256)!==(incoming.characterId??incoming.sourceSha256))
              throw Error('Appearance phase swap cannot replace a visible partner');
          }
        }
        operation.resourcesReadyMs=env.performance.now()-operation.startWallMs;operation.stage='renderer';
        if(Boolean(nextSolo.actionPositionClips)!==Boolean(soloActive.actionPositionClips))
          throw Error('Outfits must share the action position playback mode');
        if(Boolean(nextSolo.motions||nextSolo.actionPositionClips)!==Boolean(motion))throw Error('Outfits must share the motion capability');
        if(!nextPerformance&&retainedSoloDisplay?.entry===nextSolo){
          if(renderer.hasPreparedScene(retainedSoloDisplay.prepared)){
            candidate=retainedSoloDisplay;retainedSoloDisplay=null;
          }else releaseRetainedSolo();
        }
        candidate??=await prepareDisplay(entry.scene,{canvas,renderer});
        operation.rendererReadyMs=env.performance.now()-operation.startWallMs;operation.stage='controller';
        if(request===displayRequest&&nextPerformance&&!reviewing(nextPerformance)&&
            sprite.dataset.codexPetState!==requestedTask&&taskStates.includes(sprite.dataset.codexPetState)){
          displayRequest++;switching=false;pendingPerformance=null;pendingOutfitId=null;
        }
        if(request!==displayRequest){operation.stage='superseded';operation.durationMs=env.performance.now()-operation.startWallMs;releaseCandidate(candidate);return status();}
        if(stopped)throw Error('Player stopped while preparing outfit');
        binding.assertCurrent();
        if(motion){
          const createMotion=seed=>nextSolo.actionPositionClips?
            env.PetActionPositionRuntime.create(nextSolo.scene,nextSolo.actionPositionClips,samplePositionPacket):
            env.PetTransitionRuntime.create(nextSolo.scene,nextSolo.motions,seed);
          const currentClips=clipsFor(soloActive),nextClips=clipsFor(nextSolo);
          const compatible=id=>Object.hasOwn(currentClips,id)&&Object.hasOwn(nextClips,id)&&
            currentClips[id].durationMs===nextClips[id].durationMs&&currentClips[id].loop===nextClips[id].loop&&
            currentClips[id].playback===nextClips[id].playback;
          const nextDefault=nextSolo.actionPositionClips?.defaultAction??'idle';
          const before=motion.status();
          nextRequested=lastRequested;nextManualAction=manualAction;
          const preserve=compatible(before.actionId)&&(!before.resumeAction||compatible(before.resumeAction))&&
            (!lastRequested||compatible(lastRequested))&&(!manualAction||compatible(manualAction));
          if(preserve){
            nextSeed=motionSeed&&compatible(motionSeed.initialAction)?motionSeed:undefined;
            nextMotion=createMotion(nextSeed);
            // Replay compatible intent on the next outfit's own geometry and motion.
            nextHistory=intentHistory.filter(({method,args})=>method==='selectAction'?compatible(args[0]):
              method==='sample'?!args[1]||compatible(args[1]):hasDragPair(nextClips));
            for(const intent of nextHistory)nextMotion[intent.method](...intent.args);
            // Replay already includes the last scheduler request and any newer
            // input at this clock. Advance without reissuing the scheduler intent.
            nextPacket=nextMotion.sample(actorMs);
            const after=nextMotion.status();
            if(before.actionId!==after.actionId||Math.abs(before.actionStartMs-after.actionStartMs)>1e-7||before.resumeAction!==after.resumeAction){
              if(!nextSolo.actionPositionClips&&before.actionId!==holdAction&&before.actionId!==releaseAction){
                nextSeed={initialAction:before.actionId,initialClockMs:before.actionStartMs};
                nextHistory=[];
                nextMotion=createMotion(nextSeed);
                nextPacket=nextMotion.sample(actorMs);
              }else nextPacket=null;
            }
          }else nextPacket=null;
          if(!nextPacket){
            nextRequested=nextDefault;nextManualAction=null;
            nextSeed=nextSolo.actionPositionClips?undefined:{initialAction:nextDefault,initialClockMs:actorMs};
            nextHistory=[];
            nextMotion=createMotion(nextSeed);
            nextPacket=nextMotion.sample(actorMs,nextDefault,'scheduler');
          }
        }else nextPacket={};
        if(nextPerformance){
          if(!preservePerformance)nextStart=actorMs;
          nextSampler=env.PetMotionRuntime.create(entry.scene,entry.motions);
          nextPacket=nextSampler.sample(nextPerformance,Math.max(0,actorMs-nextStart));
          if(nextLifecycle&&!preservePerformance&&measureActorBounds(entry.scene,nextSampler.sample(nextPerformance,0),'partner').bounds[0]<entry.scene.renderBounds[2])
            throw Error('Partner entry does not start fully right of the fixed stage');
        }
        // The same canonical main rig can bridge across one- and two-actor
        // display topologies. Partner matrices remain on their authored track.
        if((sourcePerformance||nextPerformance)&&nextId===outfitId&&sourceMotion){
          const sourceBridge=mainDisplayBridge;
          const sourceAt=time=>sourceBridge?sourceBridge.sample(time):sourceOverride?sourceMotion.sampleAt(time):mainPacket(sourceSampler?
            sourceSampler.sample(sourcePerformance,Math.max(0,time-sourceStart)):sourceMotion.sampleAt(time),sourceDescriptor);
          const descriptor=mainDescriptor(entry.scene,Boolean(nextPerformance));
          const incomingAt=time=>mainPacket(nextSampler?nextSampler.sample(nextPerformance,Math.max(0,time-nextStart)):nextMotion.sampleAt(time),descriptor);
          nextMainBridge=env.PetTransitionRuntime.createPoseBridge(nextSolo.scene,{sourceAt,incomingAt,startClockMs:actorMs,bridgeMs:240});
          nextPacket=replaceMain(nextPacket,nextMainBridge.sample(actorMs),descriptor);
        }
        nextPacket=applyView(entry,positionPacket(entry,actorMs,nextPacket));
        operation.controllerReadyMs=env.performance.now()-operation.startWallMs;operation.stage='first-render';
        if(candidate.shared){
          candidate.layout=fitCanvas(canvas,entry.scene);
          const retainPrevious=!sourcePerformance&&Boolean(nextPerformance)&&nextId===outfitId&&
            !nextLifecycle&&(entry.scene.actors?.length??1)===1;
          try{retainedScene=candidate.renderer.commitScene(candidate.prepared,nextPacket,{retainPrevious}).retainedScene;}
          catch(error){fitCanvas(canvas,active.scene);renderer.render(lastDisplayedPacket||packet());throw error;}
        }else if(candidate.renderer.render(nextPacket)!==true)throw Error('Prepared outfit renderer is not ready');
      }catch(error){
        operation.stage='failed';operation.error=error.message;operation.durationMs=env.performance.now()-operation.startWallMs;
        if(candidate)releaseCandidate(candidate);
        if(request===displayRequest){switching=false;pendingPerformance=null;pendingOutfitId=null;heartbeat=env.performance.now();lastError=error.message;}throw error;
      }
      const previousDisplay={canvas,fallback,renderer},previousEntry=active,previousSolo=soloActive;
      const previousClockBase=performanceClockBase,previousClockKey=performanceClockKey;
      if(!preservePerformance)saveParticipantClock();
      ({canvas,fallback,renderer,layout}=candidate);active=entry;soloActive=nextSolo;outfitId=nextId;motion=nextMotion;
      if(nextHistory!==intentHistory){intentHistory.length=0;intentHistory.push(...nextHistory);}
      lastRequested=nextRequested;manualAction=nextManualAction;motionSeed=nextSeed;
      if(!onDemand(manualAction)){manualActionTask=null;manualActionOnce=false;}
      soloActionIds=motion?motion.actions():[];refreshActions();
      performanceId=nextPerformance;performanceStartMs=nextStart;performanceSampler=nextSampler;performanceTask=sprite.dataset.codexPetState;
      performanceLifecycle=nextLifecycle;
      if(nextLifecycle){
        const partner=entry.scene.actors.find(actor=>actor.actor==='partner');performanceClockKey=partner.characterId??partner.sourceSha256;
        performanceClockBase=preservePerformance&&previousClockKey===performanceClockKey?previousClockBase:{partner:participantClocks.get(performanceClockKey)||{actorClockMs:0,secondaryClockMs:0}};
      }else{performanceClockBase=null;performanceClockKey=null;}
      if(!preservePerformance){performanceMainOverride=false;exitOverridePending=false;queuedPerformance=null;entryNotified=false;exitNotified=false;exitBlocked=false;partnerExitBounds=null;}
      else if(queuedPerformance)queuedPerformance={...queuedPerformance,outfitId:nextId};
      mainDisplayBridge=nextMainBridge;lastMainDisplayBridge=nextMainBridge?.status()??null;
      lastPerformancePacket=nextPerformance?nextPacket:null;
      track=soloActive.scene.motionTrack;lastMotionPacket=nextPacket;usingFallback=false;
      if(outfitMenu)outfitMenu.value=outfitId;
      refreshActionMenu();
      if(!candidate.shared)button.append(canvas);button.append(fallback);
      if(!candidate.shared){previousDisplay.renderer.dispose();previousDisplay.canvas.remove();disposedOutfitRenderers++;}
      if(retainedSoloDisplay&&retainedSoloDisplay.entry!==nextSolo)releaseRetainedSolo();
      if(retainedScene){
        previousDisplay.fallback.remove();
        retainedSoloDisplay={...previousDisplay,prepared:retainedScene,shared:true,entry:previousSolo};
      }else releaseFallback(previousDisplay.fallback);
      for(const previous of new Set([previousEntry,previousSolo]))if(previous!==active&&previous!==soloActive&&previous.loadedFromResources){delete previous.scene;delete previous.motions;}
      controllerGeneration++;lastDisplayedPacket=nextPacket;drawnReviewYaw=reviewYaw;
      if(visible&&env.document.visibilityState!=='hidden'&&layout.sourceScale>0){
        if(layout.expanded)binding.allowCanvasOverflow();canvas.style.display='block';
        if(modelVisible())binding.hideHost();
      }
      switching=false;pendingPerformance=null;pendingOutfitId=null;heartbeat=env.performance.now();
      operation.stage='committed';operation.durationMs=env.performance.now()-operation.startWallMs;return status();
    }
    const reviewing=id=>reviewPlayback?.actionId===id&&['starting','playing'].includes(reviewPlayback?.state);
    function failActionReview(error){
      if(['starting','playing','returning'].includes(reviewPlayback?.state)){
        reviewPlayback.state='failed';reviewPlayback.error=error;
      }
    }
    function reviewPhase(pose){
      if(reviewPlayback?.state!=='playing'||reviewPlayback.actionId!==pose.actionId||pose.transitionApplied||switching)return null;
      if(performanceId===pose.actionId)return actorMs-performanceStartMs;
      const state=motion.status();
      return Math.max(0,actorMs-state.actionStartMs+state.actionPhaseOffsetMs);
    }
    function observeReviewPose(pose,phase){
      const review=reviewPlayback;
      if(phase!==null){
        if(review.firstDrawActorMs===null){
          review.firstDrawActorMs=actorMs;review.firstActionElapsedMs=phase;
          review.firstSourceClockMs=pose.sourceClockMs??null;review.firstSourceFrameId=pose.sourceFrameId??null;
          review.firstDrawYaw=drawnReviewYaw;
        }
        review.actionElapsedMs=phase;
        review.actionFrames++;
        if(phase<review.durationMs)return;
        review.terminalDrawActorMs=actorMs;
        review.terminalSampleTimeMs=pose.sampleTimeMs??null;
        review.terminalSourceClockMs=pose.sourceClockMs??null;
        review.terminalSourceFrameId=pose.sourceFrameId??null;
        review.terminalDrawYaw=drawnReviewYaw;
        review.completedTurnDegrees=review.turnOnce?360:0;
        review.state='returning';
        Promise.resolve().then(()=>selectAction(review.returnAction)).catch(error=>{
          review.state='failed';review.error=error.message;
        });
      }else if(review?.state==='returning'&&pose.actionId===review.returnAction&&!pose.transitionApplied&&
          !performanceId&&!switching&&!mainDisplayBridge){
        review.state='completed';review.returnedToIdle=true;review.returnDrawActorMs=actorMs;
      }else if(review?.state==='playing'&&review.firstDrawActorMs!==null&&pose.actionId!==review.actionId&&!switching){
        review.state='failed';review.error='The action was interrupted before its terminal pose was drawn';
      }
    }
    function tick(now){
      if(stopped)return;
      try{
        binding.assertCurrent();
        const elapsed=now-previous;previous=now;
        if(canvas.parentNode!==button||fallback.parentNode!==button){
          binding.restoreHost();
          if(canvas.parentNode!==button&&button.querySelector('canvas'))throw Error('Native host canvas owner changed');
          canvas.style.display='none';fallback.style.display='none';
          button.append(canvas,fallback);
        }
        const activeView=visible&&env.document.visibilityState!=='hidden';
        if(activeView)layout=fitCanvas(canvas,active.scene);
        if(activeView&&layout.sourceScale>0){
          if(elapsed>=0&&elapsed<=1000)actorMs+=elapsed;
          if(input.held&&!input.dragged&&actorMs-pressedAt>=180)beginDrag();
          if(performanceId&&!switching){
            const performance=active.motions.actions[performanceId];
            if(!reviewing(performanceId)&&sprite.dataset.codexPetState!==performanceTask&&taskStates.includes(sprite.dataset.codexPetState))
              interruptPerformance('native task changed');
            if(performanceLifecycle){
              const elapsed=actorMs-performanceStartMs;
              if(!entryNotified&&elapsed>=performanceLifecycle.entryEndMs){entryNotified=true;notifyPerformance('entry-complete');}
              if(!exitNotified&&!exitBlocked&&!reviewing(performanceId)&&elapsed>=performance.durationMs){
                partnerExitBounds=measureActorBounds(active.scene,performanceSampler.sample(performanceId,performance.durationMs),'partner');
                if(partnerExitBounds.bounds[0]>=active.scene.renderBounds[2]){
                  exitNotified=true;notifyPerformance('exit-complete');
                  const next=queuedPerformance||{outfitId,performanceId:null};
                  changeDisplay(next.outfitId,next.performanceId).catch(error=>{lastError=error.message;});
                }else{exitBlocked=true;lastError='Partner final mesh has not completed the authored right exit';}
              }
            }else if(!performance.loop&&!reviewing(performanceId)&&actorMs-performanceStartMs>=performance.durationMs)interruptPerformance('performance complete',false);
          }
          let completionClip=null;
          if(onDemand(manualAction)&&!reviewing(manualAction)){
            const clip=clipsFor(soloActive)[manualAction],task=sprite.dataset.codexPetState;
            if(task!==manualActionTask&&taskStates.includes(task))clearNamedAction();
            else if(manualActionOnce||!clip.loop)completionClip=clip;
          }
          if(!input.held&&actorMs>=actionUntil)input.action='idle';
          if(options.expandNativeWindow){
            windowEnvelope=binding.configureWindowEnvelope(layout,active.scene.imageSize);
            layout=fitCanvas(canvas,active.scene);
            const source=sprite.getBoundingClientRect(),host=button.getBoundingClientRect();
            Object.assign(fallback.style,{width:source.width+'px',height:source.height+'px',
              left:source.left-host.left-button.clientLeft+'px',top:source.top-host.top-button.clientTop+'px'});
          }
          if(layout.expanded)binding.allowCanvasOverflow();
          let pose,phase;
          try{
            pose=packet();
            phase=reviewPhase(pose);
            if(phase!==null&&reviewPlayback.turnOnce){
              reviewYaw=reviewPlayback.startYaw+360*Math.min(1,phase/reviewPlayback.durationMs);
            }
            pose=applyView(active,pose);
            usingFallback=renderer.render(pose)!==true;
            if(!usingFallback){lastDisplayedPacket=pose;drawnReviewYaw=reviewYaw;}
          }catch(error){lastError=error.message;usingFallback=true;}
          canvas.style.display=usingFallback?'none':'block';fallback.style.display=usingFallback?'block':'none';
          const display=usingFallback?fallback:canvas;
          if(hasVisibleBox(display)){
            binding.hideHost();
            if(!usingFallback){
              if(reviewPlayback)observeReviewPose(pose,phase);
              if(completionClip&&pose.actionId===manualAction&&!pose.transitionApplied){
                const state=motion.status();
                if(actorMs-state.actionStartMs+state.actionPhaseOffsetMs>=completionClip.durationMs)clearNamedAction();
              }
            }
          }else binding.restoreHost();
          frames++;
        }else{
          canvas.style.display='none';fallback.style.display='none';binding.restoreHost();
        }
      }catch(error){stop(error.message);return;}
      requestId=env.requestAnimationFrame(tick);
    }
    function selectAction(actionId=null,{restart=false,once=false}={}){
      if(actionId!==null&&!actionIds.includes(actionId))throw Error('Unknown local action: '+actionId);
      if(actionId!==null&&Object.hasOwn(soloActive.performances||{},actionId)){
        if(input.held)throw Error('Release drag before starting a performance');
        if(performanceId&&performanceLifecycle&&!exitNotified){
          if(actionId===performanceId){
            if(performanceMainOverride){
              const previous=mainDisplayBridge,incoming=performanceSampler,start=performanceStartMs,id=performanceId,descriptor=mainDescriptor(active.scene,true),sourceMotion=motion;
              mainDisplayBridge=env.PetTransitionRuntime.createPoseBridge(soloActive.scene,{
                sourceAt:time=>previous?previous.sample(time):sourceMotion.sampleAt(time),incomingAt:time=>mainPacket(incoming.sample(id,Math.max(0,time-start)),descriptor),startClockMs:actorMs,bridgeMs:240});
              lastMainDisplayBridge=mainDisplayBridge.status();performanceMainOverride=false;exitOverridePending=false;
            }
            queuedPerformance=null;return status();
          }
          queuedPerformance={outfitId,performanceId:actionId};return status();
        }
        return changeDisplay(outfitId,actionId);
      }
      if(pendingPerformance){displayRequest++;pendingPerformance=null;pendingOutfitId=null;switching=false;}
      if(performanceId&&performanceLifecycle&&!exitNotified)lifecycleExit();
      else if(performanceId)return changeDisplay(outfitId,null).then(()=>selectAction(actionId,{restart,once}));
      if(onDemand(actionId)&&input.held)throw Error('Release drag before starting an authored action');
      if(actionId==='interaction.drag.hold'){
        input.held=true;beginDrag();
      }else if(actionId==='interaction.drag.release'){
        lastMotionPacket=motionIntent('endDrag',actorMs);input.held=false;input.dragged=false;input.action='drag-release';
        actionUntil=actorMs+(soloActive.actionPositionClips?.clips[actionId]??soloActive.motions.actions[actionId]).durationMs;
      }else{
        manualAction=actionId;manualActionTask=onDemand(actionId)?sprite.dataset.codexPetState:null;
        manualActionOnce=once&&onDemand(actionId);
        if(motion&&actionId!==null){
          lastMotionPacket=motionIntent('selectAction',actionId,actorMs,{restart});
          if(onDemand(actionId))lastRequested=actionId;
        }
        if(actionMenu)actionMenu.value=manualAction??'';
      }
      return status();
    }
    const player={stop,status,snapshot:status,selectOutfit,actions(){return [...actionIds];},playAction(actionId){
      if(!onDemand(actionId)||!soloActionIds.includes(actionId))throw Error('Action is unavailable for the current outfit: '+actionId);
      return player.selectAction(actionId,{restart:true,once:true});
    },selectAction(actionId,options){
      failActionReview('Native action review was interrupted by an action change');
      return selectAction(actionId,options);
    },pulse(isVisible=true){
      heartbeat=env.performance.now();
      if(visible!==isVisible){visible=isVisible;previous=heartbeat;if(!visible){release();centerGaze();}}
      return status();
    }};
    if(options.reviewCamera){
      player.startReviewAction=async(actionId,{yaw=null,turnOnce=false}={})=>{
        if(['starting','playing','returning'].includes(reviewPlayback?.state))throw Error('An action review is already running');
        if((yaw!==null&&!Number.isFinite(yaw))||typeof turnOnce!=='boolean')throw Error('Invalid action review camera');
        if(input.held||actionId?.startsWith('interaction.drag.')||!actionIds.includes(actionId))throw Error('Action is unavailable for complete native review: '+actionId);
        const stage=Object.hasOwn(soloActive.performances||{},actionId);
        const review={actionId,state:'starting',turnOnce,startYaw:yaw??0,
          returnAction:soloActive.actionPositionClips?.defaultAction??'idle',returnedToIdle:false,
          firstDrawActorMs:null,actionFrames:0};
        reviewPlayback=review;
        try{
          await selectAction(actionId,{restart:true});
          if(review.state==='failed')throw Error(review.error);
          const clip=stage?active.motions?.actions[actionId]:clipsFor(soloActive)[actionId];
          if(!clip)throw Error('The selected action has no executable review clip: '+actionId);
          reviewYaw=review.startYaw;
          Object.assign(review,{state:'playing',durationMs:clip.durationMs,loop:clip.loop});
        }catch(error){
          failActionReview(error.message);
          throw error;
        }
        return status();
      };
      player.selectReviewYaw=degrees=>{
        if(!Number.isFinite(degrees))throw Error('Review yaw must be finite');
        reviewYaw=degrees;
      };
      player.captureReviewView=()=>{
        if(!modelVisible()||reviewYaw===null||drawnReviewYaw!==reviewYaw)
          throw Error('Requested native review direction is not visible');
        return canvas.toDataURL('image/png');
      };
    }
    env.__petNativePlayer=player;
    function pickerActions(){
      const clips=clipsFor(soloActive);
      return soloActionIds.filter(onDemand).map(id=>({id,label:clips[id].label||id.slice(id.indexOf('.')+1).replaceAll('-',' ')}));
    }
    function refreshActionMenu(){
      if(env.PetgenActionPicker&&pickerActions().length){
        if(actionPicker)actionPicker.refresh();
        else actionPicker=env.PetgenActionPicker.mount({anchor:button,scope:button,position:'overlay',
          actions:pickerActions,play:id=>player.playAction(id)});
      }else{actionPicker?.destroy();actionPicker=null;}
      if(actionPicker&&!options.showActionMenu){actionMenu?.remove();actionMenu=null;return;}
      if(!motion||(!options.showActionMenu&&!soloActionIds.some(onDemand))){
        actionMenu?.remove();actionMenu=null;return;
      }
      if(!actionMenu){
        actionMenu=env.document.createElement('select');actionMenu.dataset.petLocalActions='true';
        actionMenu.setAttribute('aria-label','Action');
        Object.assign(actionMenu.style,{position:'fixed',left:'0',bottom:'0',zIndex:'1000',maxWidth:'100%'});
        actionMenu.addEventListener('change',async event=>{
          const menu=event.currentTarget;
          try{await (soloActionIds.includes(menu.value)&&onDemand(menu.value)?player.playAction(menu.value):player.selectAction(menu.value||null));}
          catch(error){lastError=error.message;menu.value=performanceId??manualAction??'';}
        });
        env.document.body.append(actionMenu);
      }
      const clips=clipsFor(soloActive),ids=options.showActionMenu?actionIds:soloActionIds.filter(onDemand);
      actionMenu.replaceChildren();
      for(const [value,label] of [['','Native task / input'],...ids.map(id=>[id,
        onDemand(id)?clips[id].label||id.slice(id.indexOf('.')+1):id])]){
        const option=env.document.createElement('option');option.value=value;option.textContent=label;actionMenu.append(option);
      }
      actionMenu.value=performanceId??manualAction??'';
    }
    refreshActionMenu();
    if(options.showOutfitMenu!==false&&Object.keys(outfitEntries).length>1){
      outfitMenu=env.document.createElement('select');outfitMenu.dataset.petLocalOutfits='true';
      outfitMenu.setAttribute('aria-label','Outfit');outfitMenu.title='Outfit';
      Object.assign(outfitMenu.style,{position:'fixed',right:'0',bottom:'0',zIndex:'1000',maxWidth:'45%'});
      for(const id of Object.keys(outfitEntries)){
        const option=env.document.createElement('option');option.value=id;option.textContent=outfitEntries[id].displayName||id;outfitMenu.append(option);
      }
      outfitMenu.value=outfitId;
      outfitMenu.addEventListener('change',()=>selectOutfit(outfitMenu.value).catch(error=>{
        lastError=error.message;outfitMenu.value=outfitId;
      }));
      env.document.body.append(outfitMenu);
    }
    timer=env.setInterval(()=>{
      const now=env.performance.now();
      // The helper's select-action/outfit request already has a 15s timeout.
      // Its one CDP socket cannot send pulses while that request awaits assets.
      if(now-heartbeat>5000&&(!switching||now-displayStartedAt>15000))stop('helper heartbeat lost');
    },250);
    requestId=env.requestAnimationFrame(tick);
    return status();
  }
  return {install,measureActorBounds,loadPositionStream,parsePositionStream,samplePositionStream,samplePositionPacket};
});
