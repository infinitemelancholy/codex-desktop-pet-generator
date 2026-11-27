/* Action-keyed world geometry. Caller owns fetch, actor clock and display lifecycle. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;else root.PetActionPositionRuntime=api;
})(globalThis,function(){
  'use strict';
  const schema='pet-action-position-streams-v1';
  function prepare(scene,stream,parsePositionStream){
    if(stream.schema!==schema||stream.clock!=='actor'||stream.vertexCount!==scene.positions.length||
       !/^[a-f0-9]{64}$/.test(stream.frozenModelSha256||'')||stream.frozenModelSha256!==scene.frozenModelSha256||
       !stream.actions||typeof stream.actions!=='object'||Array.isArray(stream.actions)||
       typeof stream.defaultAction!=='string'||!Object.hasOwn(stream.actions,stream.defaultAction)||
       stream.defaultAction.startsWith('interaction.drag.')||!Number.isFinite(stream.transitionMs)||stream.transitionMs<=0)
      throw Error('Invalid action-position stream contract');
    if(stream.morphMode!==scene.worldMorphMode)throw Error('Action stream morph mode differs from scene');
    if(Object.hasOwn(stream.actions,'interaction.drag.hold')!==Object.hasOwn(stream.actions,'interaction.drag.release'))
      throw Error('Drag hold and release clips must be authored together');
    const clips={};
    for(const [id,clip]of Object.entries(stream.actions)){
      if(!/^[a-z][a-z0-9.-]*$/.test(id)||!clip||!Number.isFinite(clip.durationMs)||clip.durationMs<=0||
         typeof clip.loop!=='boolean'||!Array.isArray(clip.samples)||clip.samples.at(-1)?.timeMs!==clip.durationMs)
        throw Error('Invalid action-position clip '+id);
      if(stream.morphMode===undefined&&clip.samples.some(sample=>Object.hasOwn(sample,'jointMatrices')))
        throw Error('Same-clock matrices require skinned-rest-delta-v1: '+id);
      const entry={scene};
      parsePositionStream(entry,{schema:'pet-position-stream-v1',clock:'actor',vertexCount:stream.vertexCount,
        sampleMode:clip.sampleMode,samples:clip.samples,...(stream.morphMode?{morphMode:stream.morphMode}:{})},id);
      if(clip.loop){
        const first=entry.positionFrames[0],last=entry.positionFrames.at(-1);
        const same=(a,b)=>a.length===b.length&&a.every((value,index)=>value===b[index]);
        const names=new Set([...Object.keys(first.expression||{}),...Object.keys(last.expression||{})]);
        if(!same(first.worldPositions,last.worldPositions)||
           (first.jointMatrices&&!same(first.jointMatrices.flat(),last.jointMatrices.flat()))||
           [...names].some(name=>(first.expression?.[name]??0)!==(last.expression?.[name]??0)))
          throw Error('Loop requires exact C0 packet closure: '+id);
      }
      clips[id]={...clip,entry};
    }
    return {clips,defaultAction:stream.defaultAction,transitionMs:stream.transitionMs,
      expressionNames:[...new Set(Object.values(clips).flatMap(clip=>clip.entry.positionExpressionNames||[]))]};
  }
  function create(scene,prepared,samplePositionPacket){
    const {clips,transitionMs}=prepared,ids=Object.keys(clips);
    let clockMs=0,actionId=prepared.defaultAction,actionStartMs=0,actionPhaseOffsetMs=0,bridge=null,resume=null,transitionCount=0;
    const hold='interaction.drag.hold',release='interaction.drag.release';
    const method='moving-world-trajectories-quintic-partition';
    function trajectory(id,start,offsetMs=0){
      const clip=clips[id];
      return time=>{
        const elapsed=Math.max(0,time-start+offsetMs),phase=clip.loop?elapsed%clip.durationMs:Math.min(elapsed,clip.durationMs);
        return {jointMatrices:scene.jointMatrices,expression:{},...samplePositionPacket(clip.entry,phase)};
      };
    }
    let currentAt=trajectory(actionId,actionStartMs);
    function sampleAt(time){
      const elapsed=Math.max(0,time-actionStartMs),packet=currentAt(time);
      const blending=bridge&&time>=bridge.startClockMs&&time<bridge.endClockMs;
      return {...packet,actionId,actionElapsedMs:elapsed,clockMs:time,secondaryClockMs:time,
        transitionApplied:Boolean(blending),transition:blending?{...bridge,method,sourceContinues:true,weightEndpointDerivativeOrder:2}:null,
        c2TransitionPassed:false,supportPassed:false,collisionPassed:false,fullActionPassed:false};
    }
    function request(next,trigger,resumeOffsetMs=0,restart=false){
      if(!Object.hasOwn(clips,next))throw Error('Unknown action '+next);
      if(next===actionId&&!restart)return;
      if((actionId===hold||actionId===release)&&['scheduler','input'].includes(trigger)&&next!==hold&&next!==release){
        if(resume?.id!==next)resume={id:next,offsetMs:0};
        return;
      }
      if(next===release&&!(actionId===hold&&trigger==='drag-end'))throw Error('Drag release requires held state and drag-end');
      if(actionId===hold&&next!==release)throw Error('Held state only releases through drag-end');
      if(next===hold&&trigger!=='drag-start')throw Error('Drag hold requires drag-start');
      if(actionId===release&&next!==hold&&trigger!=='release-complete')throw Error('Release must complete before task resume');
      const sourceAt=bridge&&clockMs<bridge.endClockMs?currentAt:trajectory(actionId,actionStartMs,actionPhaseOffsetMs);
      const offset=restart?-transitionMs:resumeOffsetMs;
      const incomingAt=trajectory(next,clockMs,offset),start=clockMs,end=clockMs+transitionMs;
      const positions=new Float64Array(scene.positions.length*3);
      const matrices=scene.jointMatrices.map(row=>new Array(row.length));
      currentAt=time=>{
        if(time<=start)return sourceAt(time);
        if(time>=end)return incomingAt(time);
        const source=sourceAt(time),expression={...source.expression};
        // Clip samplers reuse buffers, including when an interrupted route revisits a clip.
        positions.set(source.worldPositions);
        for(let joint=0;joint<matrices.length;joint++)for(let k=0;k<matrices[joint].length;k++)matrices[joint][k]=source.jointMatrices[joint][k];
        const target=incomingAt(time),u=(time-start)/transitionMs,w=u*u*u*(10+u*(-15+6*u));
        for(let i=0;i<positions.length;i++)positions[i]+=w*(target.worldPositions[i]-positions[i]);
        for(let joint=0;joint<matrices.length;joint++)for(let k=0;k<matrices[joint].length;k++)matrices[joint][k]+=w*(target.jointMatrices[joint][k]-matrices[joint][k]);
        for(const name of new Set([...Object.keys(expression),...Object.keys(target.expression)]))
          expression[name]=(expression[name]??0)+w*((target.expression[name]??0)-(expression[name]??0));
        return {worldPositions:positions,jointMatrices:matrices,expression};
      };
      bridge={startClockMs:start,endClockMs:end};
      actionId=next;actionStartMs=clockMs;actionPhaseOffsetMs=offset;transitionCount++;
    }
    function advance(time){
      if(!Number.isFinite(time)||time<clockMs)throw Error('Action position clock must be finite and monotonic');
      if(actionId===release&&time>=actionStartMs+clips[release].durationMs){
        clockMs=actionStartMs+clips[release].durationMs;
        request(resume?.id??prepared.defaultAction,'release-complete',resume?.offsetMs??0);
        resume=null;
      }
      clockMs=time;
    }
    return {sampleAt,
      sample(time,requested,trigger='scheduler'){advance(time);if(requested)request(requested,trigger);return sampleAt(clockMs);},
      selectAction(next,time=clockMs,{restart=false}={}){advance(time);request(next,'input',0,restart);return sampleAt(clockMs);},
      beginDrag(time=clockMs){
        advance(time);
        if(actionId!==hold){
          if(actionId!==release){
            const clip=clips[actionId],elapsed=clockMs-actionStartMs+actionPhaseOffsetMs;
            resume={id:actionId,offsetMs:clip.loop?elapsed:Math.min(clip.durationMs,elapsed)};
          }
          request(hold,'drag-start');
        }
        return sampleAt(clockMs);
      },
      endDrag(time=clockMs){advance(time);request(release,'drag-end');return sampleAt(clockMs);},
      actions(){return ids.slice();},
      status(){return {clockMs,actionId,actionStartMs,actionPhaseOffsetMs,resumeAction:resume?.id??null,transitionCount,activeTransition:Boolean(bridge&&clockMs<bridge.endClockMs),
        method,sourceContinues:true,weightEndpointDerivativeOrder:2,internalRAF:false,c2TransitionPassed:false,supportPassed:false,collisionPassed:false,fullActionPassed:false};}
    };
  }
  return {schema,prepare,create};
});
