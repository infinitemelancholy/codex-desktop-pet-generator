/* Local rotation sampling and hierarchical FK. No RAF, scheduler, or host state. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.PetMotionRuntime=api;
})(globalThis,function(){
  'use strict';
  const caches=new WeakMap();
  const interpolation='local-normalized-quaternion-quintic-pva-hierarchical-fk';
  const sourceContinuous='source-continuous';
  function quintic(p,q,v,w,a,b,u,d){
    const c1=v*d,c2=a*d*d/2,dp=q-p-c1-c2,dv=w*d-c1-2*c2,da=b*d*d-2*c2;
    return p+u*(c1+u*(c2+u*((10*dp-4*dv+da/2)+u*((-15*dp+7*dv-da)+u*(6*dp-3*dv+da/2)))));
  }
  function finiteRow(value,count,label){
    if(!Array.isArray(value)||value.length!==count||value.some(x=>typeof x!=='number'||!Number.isFinite(x)))
      throw Error(label+' needs '+count+' finite numbers');
  }
  function rotationQuaternion(rows,label){
    if(!Array.isArray(rows)||rows.length!==3)throw Error(label+' needs a 3x3 local rotation');
    rows.forEach(row=>finiteRow(row,3,label));
    const m=rows.flat();
    for(let a=0;a<3;a++)for(let b=0;b<3;b++){
      let dot=0;for(let k=0;k<3;k++)dot+=m[3*a+k]*m[3*b+k];
      if(Math.abs(dot-(a===b?1:0))>1e-6)throw Error(label+' must be orthonormal');
    }
    const determinant=m[0]*(m[4]*m[8]-m[5]*m[7])-m[1]*(m[3]*m[8]-m[5]*m[6])+m[2]*(m[3]*m[7]-m[4]*m[6]);
    if(Math.abs(determinant-1)>1e-6)throw Error(label+' must be a proper rotation');
    return matrixQuaternion(m);
  }
  function matrixQuaternion(m){
    let x,y,z,w,s;
    const trace=m[0]+m[4]+m[8];
    if(trace>0){s=Math.sqrt(trace+1)*2;w=s/4;x=(m[7]-m[5])/s;y=(m[2]-m[6])/s;z=(m[3]-m[1])/s;}
    else if(m[0]>m[4]&&m[0]>m[8]){s=Math.sqrt(1+m[0]-m[4]-m[8])*2;w=(m[7]-m[5])/s;x=s/4;y=(m[1]+m[3])/s;z=(m[2]+m[6])/s;}
    else if(m[4]>m[8]){s=Math.sqrt(1+m[4]-m[0]-m[8])*2;w=(m[2]-m[6])/s;x=(m[1]+m[3])/s;y=s/4;z=(m[5]+m[7])/s;}
    else{s=Math.sqrt(1+m[8]-m[0]-m[4])*2;w=(m[3]-m[1])/s;x=(m[2]+m[6])/s;y=(m[5]+m[7])/s;z=s/4;}
    const norm=Math.hypot(x,y,z,w);return [x/norm,y/norm,z/norm,w/norm];
  }
  function quaternionMatrix(q){
    const [x,y,z,w]=q;
    return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
      2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
      2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
  }
  function multiply(a,b){
    const output=new Array(9);
    for(let row=0;row<3;row++)for(let column=0;column<3;column++){
      output[row*3+column]=a[row*3]*b[column]+a[row*3+1]*b[3+column]+a[row*3+2]*b[6+column];
    }
    return output;
  }
  const subtract=(a,b)=>a.map((x,i)=>x-b[i]);
  const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0);
  const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const unit=a=>{const length=Math.hypot(...a);return a.map(x=>x/length);};
  function slerp(a,b,fraction){
    const cosine=Math.min(1,dot(a,b)); // Adjacent keys were brought into the same hemisphere.
    if(cosine>0.9995)return unit(a.map((value,k)=>value+(b[k]-value)*fraction));
    const angle=Math.acos(cosine),denominator=Math.sin(angle);
    const left=Math.sin((1-fraction)*angle)/denominator,right=Math.sin(fraction*angle)/denominator;
    return a.map((value,k)=>left*value+right*b[k]);
  }
  const transform=(r,v)=>[0,1,2].map(i=>r[3*i]*v[0]+r[3*i+1]*v[1]+r[3*i+2]*v[2]);
  const transpose=r=>[r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]];
  function alignRotation(from,to){
    const a=unit(from),b=unit(to),cosine=Math.max(-1,Math.min(1,dot(a,b))),v=cross(a,b),sine=Math.hypot(...v);
    if(sine<1e-12){
      if(cosine>=0)return [1,0,0,0,1,0,0,0,1];
      const basis=[0,0,0];basis[a.findIndex(x=>Math.abs(x)===Math.min(...a.map(Math.abs)))]=1;
      const axis=unit(cross(a,basis));return axis.flatMap((x,i)=>axis.map((y,j)=>2*x*y-(i===j?1:0)));
    }
    const [x,y,z]=v.map(q=>q/sine),c=1-cosine;
    return [cosine+x*x*c,x*y*c-z*sine,x*z*c+y*sine,y*x*c+z*sine,cosine+y*y*c,y*z*c-x*sine,z*x*c-y*sine,z*y*c+x*sine,cosine+z*z*c];
  }
  function contactWeight(time,w){
    const smooth=(a,b)=>{const u=Math.max(0,Math.min(1,(time-a)/(b-a)));return u*u*u*(10+u*(-15+6*u));};
    return smooth(w.approachStartMs,w.establishMs)*(1-smooth(w.releaseMs,w.releasedMs));
  }
  function prepareSurfaceTrajectory(authored,windows,label){
    if(authored===undefined)return null;
    if(authored.space!=='target-facet-tbn'||!Array.isArray(authored.frames)||authored.frames.length<2)throw Error(label+' needs target-facet-tbn frames');
    const hasElbow=authored.frames[0].elbowOffset!==undefined;let previous=-Infinity;
    const frames=authored.frames.map(frame=>{
      if(!Number.isFinite(frame.timeMs)||frame.timeMs<=previous)throw Error(label+' trajectory times must increase');
      previous=frame.timeMs;finiteRow(frame.offset,3,label+' offset');finiteRow(frame.relativeRotation,4,label+' relativeRotation.xyzw');
      if(Math.abs(Math.hypot(...frame.relativeRotation)-1)>1e-6)throw Error(label+' trajectory quaternion must be unit');
      if(hasElbow)finiteRow(frame.elbowOffset,3,label+' elbowOffset');
      else if(frame.elbowOffset!==undefined)throw Error(label+' trajectory elbowOffset must be consistent');
      return {timeMs:frame.timeMs,pose:[...frame.offset,...frame.relativeRotation,...(hasElbow?frame.elbowOffset:[])],velocity:Array(hasElbow?10:7).fill(0),acceleration:Array(hasElbow?10:7).fill(0)};
    });
    for(const key of ['approachStartMs','establishMs','releaseMs','releasedMs'])if(!frames.some(f=>f.timeMs===windows[key]))throw Error(label+' trajectory needs every contact boundary');
    for(let i=1;i<frames.length;i++)if(dot(frames[i-1].pose.slice(3,7),frames[i].pose.slice(3,7))<0)for(let k=3;k<7;k++)frames[i].pose[k]*=-1;
    for(let i=1;i<frames.length-1;i++){
      const before=frames[i-1],f=frames[i],after=frames[i+1],left=f.timeMs-before.timeMs,right=after.timeMs-f.timeMs;
      f.pose.forEach((p,k)=>{const v=(p-before.pose[k])/left,w=(after.pose[k]-p)/right;f.velocity[k]=(right*v+left*w)/(left+right);f.acceleration[k]=2*(w-v)/(left+right);});
    }
    for(const f of frames)if(f.timeMs>=windows.establishMs&&f.timeMs<=windows.releaseMs){
      if(Math.max(...f.pose.slice(0,3).map(Math.abs),Math.abs(f.pose[5]),Math.abs(f.pose[6]))>1e-12)throw Error(label+' full hold must have exact zero offset and reverse normal');
      if(f.timeMs===windows.establishMs||f.timeMs===windows.releaseMs)for(const k of [0,1,2,5,6]){f.velocity[k]=0;f.acceleration[k]=0;}
    }
    return {frames,hasElbow};
  }
  function sampleSurfaceTrajectory(trajectory,time){
    const frames=trajectory.frames;let low=0,high=frames.length-1;
    while(low<high){const m=Math.ceil((low+high)/2);if(frames[m].timeMs<=time)low=m;else high=m-1;}
    const a=frames[low],b=frames[Math.min(low+1,frames.length-1)],duration=b.timeMs-a.timeMs,u=duration===0?0:(time-a.timeMs)/duration;
    const pose=a.pose.map((p,k)=>duration===0?p:quintic(p,b.pose[k],a.velocity[k],b.velocity[k],a.acceleration[k],b.acceleration[k],u,duration)),q=pose.slice(3,7),norm=Math.hypot(...q);
    return {offset:pose.slice(0,3),rotation:quaternionMatrix(q.map(x=>x/norm)),elbowOffset:trajectory.hasElbow?pose.slice(7,10):null};
  }
  function prepareSurfaceContacts(scene,library,parents,rest){
    const definitions=scene.surfaceContacts??[];
    if(!Array.isArray(definitions))throw Error('surfaceContacts must be an authored array');
    return definitions.map((c,index)=>{
      const label='surfaceContacts/'+index,actionId=c.actionId??scene.performanceId;
      if(!library.actions[actionId])throw Error(label+' needs an existing actionId');
      if(!Array.isArray(c.arm)||c.arm.length!==3||c.arm.some(j=>!Number.isInteger(j)||j<0||j>=parents.length)||parents[c.arm[1]]!==c.arm[0]||parents[c.arm[2]]!==c.arm[1])throw Error(label+' needs a shoulder-elbow-wrist chain');
      const w=c.windows,times=['approachStartMs','establishMs','releaseMs','releasedMs'].map(key=>w?.[key]);
      if(times.some(t=>!Number.isFinite(t))||!(0<=times[0]&&times[0]<times[1]&&times[1]<=times[2]&&times[2]<times[3]&&times[3]<=library.actions[actionId].durationMs))throw Error(label+' needs ordered contact windows');
      if(c.pole?.kind!=='rest-elbow-plus-root-translation')throw Error(label+' needs an explicit rest-elbow pole');
      finiteRow(c.pole.offset,3,label+' pole');
      if(!Number.isFinite(c.clearance)||c.clearance<0||!Number.isInteger(c.maxIterations)||c.maxIterations<1)throw Error(label+' needs clearance and iteration count');
      const wrist=c.arm[2],channels=scene.expressionMorphs?.channels??{},aliases=scene.expressionMorphs?.aliases??{},scales=scene.expressionMorphs?.aliasScales??{};
      function facet(f,hand){
        if(!Array.isArray(f?.vertexIds)||f.vertexIds.length!==3||f.vertexIds.some(v=>!Number.isInteger(v)||v<0||v>=scene.positions.length))throw Error(label+' needs actual facet vertex IDs');
        finiteRow(f.barycentric,3,label+' barycentric');
        if(f.barycentric.some(x=>x<0)||Math.abs(f.barycentric.reduce((a,b)=>a+b,0)-1)>1e-9)throw Error(label+' needs normalized barycentric weights');
        return {barycentric:f.barycentric.slice(),points:f.vertexIds.map(v=>{
          const point=scene.positions[v],ids=scene.skin_joints[v],weights=scene.skin_weights[v],morphs=[];
          if(hand)ids.forEach((j,k)=>{if(weights[k]===0)return;let ancestor=j;while(ancestor>=0&&ancestor!==wrist)ancestor=parents[ancestor];if(ancestor!==wrist)throw Error(label+' hand facet must be skinned under its wrist');});
          for(const [name,morph]of Object.entries(channels)){const i=morph.indices.indexOf(v);if(i>=0)morphs.push({name,delta:morph.deltas[i].slice()});}
          return {position:point.slice(),ids:ids.slice(),weights:weights.slice(),morphs};
        })};
      }
      const signals=(c.jointSignals??[]).map(signal=>{
        if(!Number.isInteger(signal.joint)||signal.joint<0||signal.joint>=parents.length)throw Error(label+' signal needs a rig joint');
        let ancestor=parents[signal.joint];while(ancestor>=0&&ancestor!==wrist)ancestor=parents[ancestor];
        if(ancestor!==wrist)throw Error(label+' signal must be a wrist descendant');
        finiteRow(signal.axis,3,label+' signal axis');
        if(Math.hypot(...signal.axis)===0||!Number.isFinite(signal.amplitude))throw Error(label+' signal needs finite amplitude and nonzero axis');
        rotationQuaternion(signal.baseLocalRotation,label+' signal baseLocalRotation');
        const sw=signal.windows,st=['approachStartMs','establishMs','releaseMs','releasedMs'].map(key=>sw?.[key]);
        if(st.some(t=>!Number.isFinite(t))||!(times[1]<=st[0]&&st[0]<st[1]&&st[1]<=st[2]&&st[2]<st[3]&&st[3]<=times[2]))throw Error(label+' signal window must be inside full contact hold');
        return {joint:signal.joint,axis:unit(signal.axis),amplitude:signal.amplitude,base:signal.baseLocalRotation.flat(),windows:{...sw}};
      });
      let root=c.arm[0];while(parents[root]>=0)root=parents[root];
      return {...c,actionId,arm:c.arm.slice(),windows:{...w},pole:{kind:c.pole.kind,offset:c.pole.offset.slice()},root,signals,trajectory:prepareSurfaceTrajectory(c.surfaceTrajectory,w,label),restRoot:rest[root].slice(),restElbow:rest[c.arm[1]].slice(),hand:facet(c.handFacet,true),target:facet(c.targetFacet,false),aliases:{...aliases},scales:{...scales}};
    });
  }
  function projectSurfaceContact(c,data,time,locals,positions,rotations,expression,offsets){
    const weight=contactWeight(time,c.windows);
    if(weight===0)return {actor:c.actor,weight,applied:false};
    const roots=positions.map((p,j)=>data.parents[j]<0?p.slice():null),base=c.arm.map(j=>locals[j].slice()),morphWeights={};
    for(const [key,value]of Object.entries(expression)){const name=c.aliases[key]??key;morphWeights[name]=Math.max(morphWeights[name]??0,value*(c.scales[key]??1));}
    function fk(){
      for(let j=0;j<data.jointCount;j++){
        const parent=data.parents[j];
        if(parent<0){rotations[j]=locals[j];positions[j]=roots[j].slice();}
        else{rotations[j]=multiply(rotations[parent],locals[j]);const offset=transform(rotations[parent],offsets[j]);positions[j]=positions[parent].map((x,k)=>x+offset[k]);}
      }
    }
    function skin(f){return f.points.map(p=>{
      const vertex=p.position.slice();for(const morph of p.morphs){const value=morphWeights[morph.name]??0;for(let k=0;k<3;k++)vertex[k]+=morph.delta[k]*value;}
      const world=[0,0,0];p.ids.forEach((j,i)=>{const rotated=transform(rotations[j],subtract(vertex,data.rest[j]));for(let k=0;k<3;k++)world[k]+=(rotated[k]+positions[j][k])*p.weights[i];});return world;
    });}
    const point=(f,tri)=>[0,1,2].map(k=>tri.reduce((sum,p,i)=>sum+p[k]*f.barycentric[i],0));
    const normal=tri=>unit(cross(subtract(tri[1],tri[0]),subtract(tri[2],tri[0])));
    const jointSignals=c.signals.map(signal=>{
      const angle=signal.amplitude*contactWeight(time,signal.windows),sine=Math.sin(angle/2);
      locals[signal.joint]=multiply(signal.base,quaternionMatrix([...signal.axis.map(x=>x*sine),Math.cos(angle/2)]));return {joint:signal.joint,angle};
    });
    if(jointSignals.length)fk();
    const facetFrame=tri=>{
      const t=unit(subtract(tri[1],tri[0])),n=normal(tri),b=cross(n,t);return [t[0],b[0],n[0],t[1],b[1],n[1],t[2],b[2],n[2]];
    };
    const targetTriangle=skin(c.target),targetNormal=normal(targetTriangle),targetOrigin=point(c.target,targetTriangle),targetFrame=facetFrame(targetTriangle),trajectory=c.trajectory?sampleSurfaceTrajectory(c.trajectory,time):null;
    const relativeOffset=trajectory?transform(targetFrame,trajectory.offset):[0,0,0],targetPoint=targetOrigin.map((x,k)=>x+relativeOffset[k]+targetNormal[k]*c.clearance),desiredHandFrame=trajectory?multiply(targetFrame,trajectory.rotation):null;
    const [shoulder,elbow,wrist]=c.arm,pole=trajectory?.elbowOffset?targetOrigin.map((x,k)=>x+transform(targetFrame,trajectory.elbowOffset)[k]):c.restElbow.map((x,k)=>x+positions[c.root][k]-c.restRoot[k]+c.pole.offset[k]),upper=Math.hypot(...offsets[elbow]),lower=Math.hypot(...offsets[wrist]);
    let reachable=true;
    for(let iteration=0;iteration<c.maxIterations;iteration++){
      const hand=skin(c.hand),correction=desiredHandFrame?multiply(desiredHandFrame,transpose(facetFrame(hand))):alignRotation(normal(hand),targetNormal.map(x=>-x)),desiredWrist=multiply(correction,rotations[wrist]);
      locals[wrist]=multiply(transpose(rotations[data.parents[wrist]]),desiredWrist);fk();
      const oriented=point(c.hand,skin(c.hand)),wanted=positions[wrist].map((x,k)=>x+targetPoint[k]-oriented[k]),toward=subtract(wanted,positions[shoulder]),distance=Math.hypot(...toward),direction=unit(toward),length=Math.min(upper+lower,Math.max(Math.abs(upper-lower),distance));
      reachable=distance<=upper+lower&&distance>=Math.abs(upper-lower);
      const along=(upper*upper-lower*lower+length*length)/(2*length),height=Math.sqrt(Math.max(0,upper*upper-along*along)),poleDirection=subtract(pole,positions[shoulder]),bend=unit(poleDirection.map((x,k)=>x-direction[k]*dot(poleDirection,direction))),wantedElbow=positions[shoulder].map((x,k)=>x+direction[k]*along+bend[k]*height),wantedWrist=positions[shoulder].map((x,k)=>x+direction[k]*length);
      for(const [joint,child,target]of [[shoulder,elbow,wantedElbow],[elbow,wrist,wantedWrist]]){
        const desired=multiply(alignRotation(subtract(positions[child],positions[joint]),subtract(target,positions[joint])),rotations[joint]);locals[joint]=multiply(transpose(rotations[data.parents[joint]]),desired);fk();
      }
      locals[wrist]=multiply(transpose(rotations[data.parents[wrist]]),desiredWrist);fk();
    }
    if(weight<1){
      c.arm.forEach((joint,i)=>{const a=matrixQuaternion(base[i]),b=matrixQuaternion(locals[joint]),sign=dot(a,b)<0?-1:1,q=a.map((x,k)=>x*(1-weight)+b[k]*sign*weight),norm=Math.hypot(...q);locals[joint]=quaternionMatrix(q.map(x=>x/norm));});fk();
    }
    const actual=skin(c.hand),handPoint=point(c.hand,actual);
    return {actor:c.actor,weight,applied:true,jointSignals,surfaceTrajectory:trajectory?{offset:trajectory.offset,elbowOffset:trajectory.elbowOffset}:null,surfaceResidual:Math.hypot(...subtract(handPoint,targetPoint)),normalDot:dot(normal(actual),targetNormal),wristTargetReachable:reachable,iterations:c.maxIterations,targetPoint,handPoint,collisionPassed:false};
  }
  function prepare(scene,library){
    if(!scene||!library||!library.actions||typeof library.actions!=='object'||Array.isArray(library.actions))
      throw Error('Motion sampler needs scene and actions map');
    const parents=scene.joint_parents,offsets=scene.joint_offsets,rest=scene.joint_rest;
    if(!Array.isArray(parents)||!parents.length||!Array.isArray(offsets)||offsets.length!==parents.length||
       !Array.isArray(rest)||rest.length!==parents.length)throw Error('Scene needs matching joint_parents, joint_offsets, joint_rest');
    parents.forEach((parent,index)=>{
      if(!Number.isInteger(parent)||parent< -1||parent>=index)throw Error('Joint parents must be parent-first indices');
      finiteRow(offsets[index],3,'joint_offsets');finiteRow(rest[index],3,'joint_rest');
      if(parent>=0&&Math.hypot(...offsets[index])<=0)throw Error('Child rest bone length must be positive');
    });
    const contacts=prepareSurfaceContacts(scene,library,parents,rest);
    const clips={};
    for(const [action,clip] of Object.entries(library.actions)){
      if(!Number.isFinite(clip.durationMs)||clip.durationMs<=0||typeof clip.loop!=='boolean'||
         !Array.isArray(clip.frames)||!clip.frames.length)throw Error('Invalid motion clip '+action);
      const hold=clip.sampleMode==='hold';
      const continuous=clip.sampleMode===sourceContinuous;
      if(continuous&&!Number.isFinite(clip.sourceStartPtsMs))throw Error('Source-continuous clip needs its starting PTS: '+action);
      let previous=-1;
      const frames=clip.frames.map((frame,index)=>{
        if(!Number.isFinite(frame.timeMs)||frame.timeMs<0||frame.timeMs<=previous||frame.timeMs>clip.durationMs)
          throw Error('Motion sample times must increase inside '+action);
        if(!Array.isArray(frame.localRotations)||frame.localRotations.length!==parents.length||
           !Array.isArray(frame.jointMatrices)||frame.jointMatrices.length!==parents.length)
          throw Error('Motion frame needs per-joint localRotations and jointMatrices: '+action);
        if(continuous&&(typeof frame.sourceFrameId!=='string'||!frame.sourceFrameId||!Number.isFinite(frame.sourcePtsMs)||
           frame.interpolationBreakBefore!==undefined&&typeof frame.interpolationBreakBefore!=='boolean'))
          throw Error('Source-continuous keys need a source frame ID, PTS and optional boolean break: '+action);
        const quaternions=frame.localRotations.map((rotation,joint)=>rotationQuaternion(rotation,action+'/'+index+'/'+joint));
        frame.jointMatrices.forEach(matrix=>finiteRow(matrix,16,'column-major jointMatrices'));
        const deltas=frame.localPositionDeltas;
        if(deltas!==undefined){
          if(!Array.isArray(deltas)||deltas.length!==parents.length)
            throw Error('Motion localPositionDeltas must match the joint count: '+action);
          deltas.forEach((row,joint)=>{
            finiteRow(row,3,'localPositionDeltas');
            if(parents[joint]<0&&row.some(value=>value!==0))throw Error('Root motion must use world translation: '+action);
          });
        }
        previous=frame.timeMs;
        return {timeMs:frame.timeMs,quaternions,positions:frame.jointMatrices.map(matrix=>matrix.slice(12,15)),
          deltas,
          sourceFrameId:frame.sourceFrameId,sourcePtsMs:frame.sourcePtsMs,breakBefore:frame.interpolationBreakBefore===true,
          support:frame.support,bodySupportRequests:frame.bodySupportRequests,expression:frame.expression};
      });
      if(frames[0].timeMs!==0||frames.at(-1).timeMs!==clip.durationMs)
        throw Error('Motion clip must include exact zero and duration samples: '+action);
      // A shared quaternion sign and shared P/V/A at every authored key make
      // both adjacent segments agree after normalization and hierarchical FK.
      for(let i=1;i<frames.length;i++)for(let j=0;j<parents.length;j++){
        if(frames[i-1].quaternions[j].reduce((sum,x,k)=>sum+x*frames[i].quaternions[j][k],0)<0)
          frames[i].quaternions[j]=frames[i].quaternions[j].map(x=>-x);
      }
      const expressionKeys=[...new Set(frames.flatMap(f=>Object.keys(f.expression||{})))];
      const positionDeltas=frames.some(frame=>frame.deltas!==undefined),zeroDeltas=Array(parents.length*3).fill(0);
      let stretches;
      if(clip.skinStretchChildren!==undefined){
        if(!positionDeltas||!Array.isArray(clip.skinStretchChildren)||!clip.skinStretchChildren.length)
          throw Error('Skin stretch needs a child mapping and local position deltas: '+action);
        const used=new Set();
        stretches=clip.skinStretchChildren.map(pair=>{
          if(!Array.isArray(pair)||pair.length!==2)throw Error('Skin stretch needs a joint-child pair: '+action);
          const [joint,child]=pair;
          if(!Number.isInteger(joint)||joint<0||!Number.isInteger(child)||parents[child]!==joint||used.has(joint))
            throw Error('Skin stretch must name unique joints and their direct children: '+action);
          used.add(joint);
          const axis=offsets[child],lengthSquared=dot(axis,axis),[x,y,z]=unit(axis);
          return {joint,child,axis,lengthSquared,terms:[x*x,x*y,x*z,y*y,y*z,z*z]};
        });
      }
      frames.forEach(frame=>{
        frame.pose=[...frame.quaternions.flat(),...frame.positions.flat()];
        if(positionDeltas)frame.pose.push(...(frame.deltas?.flat()??zeroDeltas));
        frame.velocity=Array(frame.pose.length).fill(0);frame.acceleration=Array(frame.pose.length).fill(0);frame.expressionVelocity={};
      });
      for(let i=1;!hold&&!continuous&&i<frames.length-1;i++){
        const before=frames[i-1],frame=frames[i],after=frames[i+1],left=frame.timeMs-before.timeMs,right=after.timeMs-frame.timeMs;
        frame.pose.forEach((p,k)=>{const v=(p-before.pose[k])/left,w=(after.pose[k]-p)/right;frame.velocity[k]=(right*v+left*w)/(left+right);frame.acceleration[k]=2*(w-v)/(left+right);});
        for(const key of expressionKeys){const p=frame.expression?.[key]??0,v=(p-(before.expression?.[key]??0))/left,w=((after.expression?.[key]??0)-p)/right;frame.expressionVelocity[key]=v*w<=0?0:Math.sign(v)*Math.min(Math.abs(2*v*w/(v+w)),2.5*Math.abs(v),2.5*Math.abs(w));}
      }
      if(!hold&&!continuous&&clip.loop&&frames.length>2){
        const first=frames[0],last=frames.at(-1),before=frames.at(-2),after=frames[1];
        const signs=first.quaternions.map((q,j)=>q.reduce((sum,x,k)=>sum+x*last.quaternions[j][k],0)<0?-1:1);
        const sign=k=>k<parents.length*4?signs[Math.floor(k/4)]:1;
        // A closed source loop needs the same moving jet on both sides of
        // modulo. Zero endpoint jets would stop the actor every cycle.
        if(first.pose.every((p,k)=>Math.abs(p-last.pose[k]*sign(k))<1e-8)){
          const left=clip.durationMs-before.timeMs,right=after.timeMs;
          first.pose.forEach((p,k)=>{const v=(p-before.pose[k]*sign(k))/left,w=(after.pose[k]-p)/right;first.velocity[k]=(right*v+left*w)/(left+right);first.acceleration[k]=2*(w-v)/(left+right);last.velocity[k]=first.velocity[k]*sign(k);last.acceleration[k]=first.acceleration[k]*sign(k);});
          for(const key of expressionKeys){const p=first.expression?.[key]??0;if(Math.abs(p-(last.expression?.[key]??0))>1e-8)continue;const v=(p-(before.expression?.[key]??0))/left,w=((after.expression?.[key]??0)-p)/right;first.expressionVelocity[key]=last.expressionVelocity[key]=v*w<=0?0:Math.sign(v)*Math.min(Math.abs(2*v*w/(v+w)),2.5*Math.abs(v),2.5*Math.abs(w));}
        }
      }
      clips[action]={durationMs:clip.durationMs,loop:clip.loop,hold,continuous,frames,positionDeltas,stretches,sourceStartPtsMs:clip.sourceStartPtsMs};
    }
    if(!Object.keys(clips).length)throw Error('Motion library is empty');
    // Copy scene hierarchy at the responsibility boundary. Sampling reuses it.
    return {parents:parents.slice(),offsets:offsets.map(row=>row.slice()),rest:rest.map(row=>row.slice()),contacts,clips,jointCount:parents.length};
  }
  function prepared(scene,library){
    let byLibrary=caches.get(scene);if(!byLibrary){byLibrary=new WeakMap();caches.set(scene,byLibrary);}
    let value=byLibrary.get(library);if(!value){value=prepare(scene,library);byLibrary.set(library,value);}
    return value;
  }
  function sample(data,actionId,elapsedMs){
    if(!Number.isFinite(elapsedMs)||elapsedMs<0)throw Error('Motion elapsedMs must be finite and nonnegative');
    const clip=data.clips[actionId];if(!clip)throw Error('Unknown motion action '+actionId);
    const time=clip.loop?elapsedMs%clip.durationMs:Math.min(elapsedMs,clip.durationMs);
    const frames=clip.frames;let low=0,high=frames.length-1;
    while(low<high){const middle=Math.ceil((low+high)/2);if(frames[middle].timeMs<=time)low=middle;else high=middle-1;}
    const following=Math.min(low+1,frames.length-1);
    const hold=clip.hold||clip.continuous&&(frames[following].breakBefore||frames[following].sourceFrameId===frames[low].sourceFrameId);
    const next=hold?low:following;
    const first=frames[low],second=frames[next];
    const fraction=second.timeMs===first.timeMs?0:(time-first.timeMs)/(second.timeMs-first.timeMs);
    const duration=second.timeMs-first.timeMs;
    const coordinate=k=>duration===0?first.pose[k]:clip.continuous
      ?first.pose[k]+fraction*(second.pose[k]-first.pose[k])
      :quintic(first.pose[k],second.pose[k],first.velocity[k],second.velocity[k],first.acceleration[k],second.acceleration[k],fraction,duration);
    const localPositionDeltas=clip.positionDeltas?data.offsets.map((row,joint)=>
      row.map((_,axis)=>coordinate(data.jointCount*7+joint*3+axis))):null;
    const offsets=localPositionDeltas?data.offsets.map((row,joint)=>row.map((value,axis)=>value+localPositionDeltas[joint][axis])):data.offsets;
    // Store only the symmetric delta from identity. FK and transitions use
    // the rigid rotations, while skinning applies this after the joint move.
    const skinStretch=clip.stretches?.map(({joint,child,axis,lengthSquared,terms})=>{
      const extension=dot(axis,localPositionDeltas[child])/lengthSquared;
      return [joint,terms.map(value=>value*extension)];
    });
    const rotations=[],positions=[],matrices=[],locals=[];
    for(let joint=0;joint<data.jointCount;joint++){
      const q=clip.continuous&&duration>0&&fraction>0?slerp(first.quaternions[joint],second.quaternions[joint],fraction)
        :[0,1,2,3].map(k=>coordinate(joint*4+k));
      const norm=Math.hypot(...q);
      const local=quaternionMatrix(q.map(x=>x/norm));locals.push(local);
      const parent=data.parents[joint];let rotation,position;
      if(parent<0){rotation=local;position=[0,1,2].map(k=>coordinate(data.jointCount*4+joint*3+k));}
      else{
        rotation=multiply(rotations[parent],local);
        const r=rotations[parent],offset=offsets[joint],origin=positions[parent];
        position=[0,1,2].map(axis=>origin[axis]+r[axis*3]*offset[0]+r[axis*3+1]*offset[1]+r[axis*3+2]*offset[2]);
      }
      rotations.push(rotation);positions.push(position);
      matrices.push([rotation[0],rotation[3],rotation[6],0,rotation[1],rotation[4],rotation[7],0,
        rotation[2],rotation[5],rotation[8],0,position[0],position[1],position[2],1]);
    }
    const expression={};
    for(const key of new Set([...Object.keys(first.expression||{}),...Object.keys(second.expression||{})])){
      const a=first.expression?.[key]??0,b=second.expression?.[key]??0;
      const v=first.expressionVelocity[key]??0,w=second.expressionVelocity[key]??0;
      // Evaluate from the nearest key to avoid cancellation at a bounded
      // expression's endpoint. The reversed quintic is the same curve.
      expression[key]=duration===0?a:clip.continuous?a+fraction*(b-a):fraction<=.5
        ?quintic(a,b,v,w,0,0,fraction,duration)
        :quintic(b,a,-w,-v,0,0,1-fraction,duration);
    }
    const surfaceContacts=data.contacts.filter(c=>c.actionId===actionId).map(c=>projectSurfaceContact(c,data,time,locals,positions,rotations,expression,offsets));
    if(surfaceContacts.some(c=>c.applied))for(let j=0;j<data.jointCount;j++){
      const r=rotations[j],p=positions[j];matrices[j]=[r[0],r[3],r[6],0,r[1],r[4],r[7],0,r[2],r[5],r[8],0,p[0],p[1],p[2],1];
    }
    const source=clip.hold||clip.continuous?{sampleMode:clip.hold?'hold':sourceContinuous,sourceFrameId:first.sourceFrameId,
      sourcePtsMs:first.sourcePtsMs,sourceClockMs:clip.sourceStartPtsMs+time}:{};
    if(clip.continuous)Object.assign(source,{sourceSpanMode:hold?'hold':'interpolate',
      sourceSpanStartMs:first.timeMs,sourceSpanEndMs:frames[following].timeMs,
      sourceBreakBefore:first.breakBefore,sourceNextFrameId:frames[following].sourceFrameId,sourceNextPtsMs:frames[following].sourcePtsMs});
    return {jointMatrices:matrices,jointPositions:positions,clockMs:elapsedMs,secondaryClockMs:elapsedMs,surfaceContacts,
      ...(localPositionDeltas?{localPositionDeltas}:{}),
      ...(skinStretch?{skinStretch}:{}),
      actionId,actionElapsedMs:elapsedMs,sampleTimeMs:time,sourceFrames:[low,next],fraction,
      interpolation:hold?'source-frame-hold':clip.continuous?'source-timed-slerp-hierarchical-fk':interpolation,...source,
      expression,supportRequests:first.support??null,bodySupportRequests:first.bodySupportRequests??[],
      samplerOnly:true,c2TransitionPassed:false,
      supportPassed:false,collisionPassed:false};
  }
  function sampleMotion(scene,library,actionId,elapsedMs){return sample(prepared(scene,library),actionId,elapsedMs);}
  function create(scene,library){
    const data=prepared(scene,library);
    return {sample(actionId,elapsedMs){return sample(data,actionId,elapsedMs);},
      actions(){return Object.keys(data.clips);},
      status(){return {actions:Object.keys(data.clips),jointCount:data.jointCount,interpolation,
        samplerOnly:true,c2TransitionPassed:false,internalRAF:false,supportPassed:false,collisionPassed:false};}};
  }
  return {sampleMotion,create};
});
