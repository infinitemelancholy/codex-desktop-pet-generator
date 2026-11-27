/* Persistent actor clock, SO(3) moving-endpoint Hermite bridges, no internal RAF. */
(function(root,factory){
  const motion=typeof module==='object'&&module.exports?require('./motion-runtime.js'):root.PetMotionRuntime;
  const api=factory(motion);
  if(typeof module==='object'&&module.exports)module.exports=api;else root.PetTransitionRuntime=api;
})(globalThis,function(Motion){
  'use strict';
  const trackingMethod='so3-moving-trajectory-blend';
  const trackingBridges=new WeakMap();
  const hold='interaction.drag.hold',release='interaction.drag.release';
  function multiply(a,b){const result=[];for(let i=0;i<3;i++)for(let j=0;j<3;j++)result.push(a[i*3]*b[j]+a[i*3+1]*b[3+j]+a[i*3+2]*b[6+j]);return result;}
  function transpose(m){return [m[0],m[3],m[6],m[1],m[4],m[7],m[2],m[5],m[8]];}
  function quaternion(m){
    let x,y,z,w,s;const trace=m[0]+m[4]+m[8];
    if(trace>0){s=Math.sqrt(trace+1)*2;w=s/4;x=(m[7]-m[5])/s;y=(m[2]-m[6])/s;z=(m[3]-m[1])/s;}
    else if(m[0]>m[4]&&m[0]>m[8]){s=Math.sqrt(1+m[0]-m[4]-m[8])*2;w=(m[7]-m[5])/s;x=s/4;y=(m[1]+m[3])/s;z=(m[2]+m[6])/s;}
    else if(m[4]>m[8]){s=Math.sqrt(1+m[4]-m[0]-m[8])*2;w=(m[2]-m[6])/s;x=(m[1]+m[3])/s;y=s/4;z=(m[5]+m[7])/s;}
    else{s=Math.sqrt(1+m[8]-m[0]-m[4])*2;w=(m[3]-m[1])/s;x=(m[2]+m[6])/s;y=(m[5]+m[7])/s;z=s/4;}
    const norm=Math.hypot(x,y,z,w),sign=w<0?-1:1;return [x*sign/norm,y*sign/norm,z*sign/norm,w*sign/norm];
  }
  function logarithm(matrix,reference){
    const q=quaternion(matrix),sine=Math.hypot(q[0],q[1],q[2]);
    if(sine<1e-12)return [2*q[0],2*q[1],2*q[2]];
    const angle=2*Math.atan2(sine,q[3]),axis=q.slice(0,3).map(x=>x/sine);
    let result=axis.map(x=>x*angle);
    if(reference){
      let distance=result.reduce((sum,x,i)=>sum+(x-reference[i])**2,0);
      for(const turns of [-1,1]){const candidate=axis.map(x=>x*(angle+turns*2*Math.PI));const next=candidate.reduce((sum,x,i)=>sum+(x-reference[i])**2,0);if(next<distance){result=candidate;distance=next;}}
    }
    return result;
  }
  function exponential(vector){
    const angle=Math.hypot(...vector),scale=angle<1e-12?.5:Math.sin(angle/2)/angle;
    const [x,y,z]=vector.map(v=>v*scale),w=Math.cos(angle/2);
    return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];
  }
  function decode(packet,parents){
    const world=packet.jointMatrices.map(m=>[m[0],m[4],m[8],m[1],m[5],m[9],m[2],m[6],m[10]]);
    return {local:world.map((r,i)=>parents[i]<0?r:multiply(transpose(world[parents[i]]),r)),
      positions:packet.jointMatrices.map(m=>m.slice(12,15)),deltas:packet.localPositionDeltas,stretch:packet.skinStretch,
      expression:packet.expression||{},packet};
  }
  function hermite(before,after,duration){
    return before.map((row,i)=>{
      const [p,v,a]=row,[q,w,b]=after[i],c0=p,c1=v*duration,c2=a*duration*duration/2;
      const dp=q-c0-c1-c2,dv=w*duration-c1-2*c2,da=b*duration*duration-2*c2;
      return [c0,c1,c2,10*dp-4*dv+da/2,-15*dp+7*dv-da,6*dp-3*dv+da/2];
    });
  }
  function evaluate(coefficients,time,duration){
    const u=time/duration;return coefficients.map(row=>row.reduce((sum,c,i)=>sum+c*u**i,0));
  }
  function boundedBernstein(before,after,duration,label){
    const [p,v,a]=before,[q,w,b]=after;
    if(![p,q].every(value=>Number.isFinite(value)&&value>=0&&value<=1))
      throw Error('Bound expression endpoint outside [0,1]: '+label);
    const badStart=(p===0&&(v<0||(v===0&&a<0)))||(p===1&&(v>0||(v===0&&a>0)));
    const badEnd=(q===0&&(w>0||(w===0&&b<0)))||(q===1&&(w<0||(w===0&&b>0)));
    if(badStart||badEnd)throw Error('Bound expression endpoint PVA is infeasible: '+label);
    for(let degree=5;degree<=80;degree*=2){
      const points=new Array(degree+1);
      points[0]=p;points[1]=p+v*duration/degree;
      points[2]=a*duration*duration/(degree*(degree-1))+2*points[1]-p;
      points[degree]=q;points[degree-1]=q-w*duration/degree;
      points[degree-2]=b*duration*duration/(degree*(degree-1))+2*points[degree-1]-q;
      for(let i=3;i<=degree-3;i++)points[i]=points[2]+(points[degree-2]-points[2])*(i-2)/(degree-4);
      if(points.every(value=>Number.isFinite(value)&&value>=0&&value<=1))
        return {method:'bounded-bernstein-pva',degree,controlPoints:points,startPVA:before.slice(),endPVA:after.slice(),bounds:[0,1]};
    }
    // Close to a bound, matching the jet over the entire bridge can require
    // thousands of control points. Use short endpoint segments with zero PVA
    // derivatives at their interior joins, and connect them with a quintic.
    function endpoint([value,velocity,acceleration]){
      let span=duration/3;
      while(span>Number.EPSILON*duration){
        const first=value+velocity*span/5;
        const second=value+2*velocity*span/5+acceleration*span*span/20;
        if(first>=0&&first<=1&&second>=0&&second<=1)
          return {span,points:[value,first,second,second,second,second]};
        span/=2;
      }
      throw Error('Bound expression endpoint has no representable span: '+label);
    }
    const left=endpoint(before),right=endpoint([q,-w,b]);
    const low=left.points.at(-1),high=right.points.at(-1);
    return {method:'piecewise-bounded-bernstein-pva',bounds:[0,1],
      startPVA:before.slice(),endPVA:after.slice(),segments:[
        {startMs:0,endMs:left.span,controlPoints:left.points},
        {startMs:left.span,endMs:duration-right.span,controlPoints:[low,low,low,high,high,high]},
        {startMs:duration-right.span,endMs:duration,controlPoints:right.points.reverse()}]};
  }
  function bernstein(points,u){
    if(u<=0)return points[0];if(u>=1)return points.at(-1);
    const values=u>.5?points.slice().reverse():points;
    const t=u>.5?1-u:u,n=values.length-1;
    let basis=Math.pow(1-t,n),sum=values[0]*basis,weight=basis;
    for(let i=1;i<=n;i++){basis*=((n-i+1)/i)*(t/(1-t));sum+=values[i]*basis;weight+=basis;}
    return sum/weight;
  }
  function expressionSegment(curve,time,duration){
    const segment=curve.segments&&(curve.segments.find(row=>time<row.endMs)??curve.segments.at(-1));
    const span=segment?segment.endMs-segment.startMs:duration;
    return {points:segment?.controlPoints??curve.controlPoints,u:(time-(segment?.startMs??0))/span,span};
  }
  function expressionJet(curve,time,duration){
    const {points,u,span}=expressionSegment(curve,time,duration);
    const degree=points.length-1;
    const velocity=points.slice(1).map((value,i)=>(value-points[i])*degree/span);
    const acceleration=velocity.slice(1).map((value,i)=>(value-velocity[i])*(degree-1)/span);
    return [bernstein(points,u),bernstein(velocity,u),bernstein(acceleration,u)];
  }
  function jet(functionAt,time,side,h=.1){
    const values=[0,1,2,3,4].map(i=>functionAt(time+side*i*h));
    return values[0].map((value,j)=>{
      const [one,two,three,four]=values.slice(1).map(row=>row[j]-value);
      return [value,side*(48*one-36*two+16*three-3*four)/(12*h),
        (-104*one+114*two-56*three+11*four)/(12*h*h)];
    });
  }
  function clipJet(pose,reference,sampleChart,clock,side,step=.1){
    const packet=pose.packet;
    if(packet.sampleMode==='hold'||packet.sourceSpanMode==='hold')
      return reference.map(value=>[value,0,0]);
    if(packet.sourceSpanMode==='interpolate'){
      const left=packet.sampleTimeMs-packet.sourceSpanStartMs;
      const right=packet.sourceSpanEndMs-packet.sampleTimeMs;
      // Keep all four probes on one continuous source interval. At a cut,
      // probing the adjacent exposure would turn its pose jump into velocity.
      if((side<0?left:right)<4*step)side=left>right?-1:1;
      step=Math.min(step,(side<0?left:right)/5);
    }
    return jet(sampleChart,clock,side,step);
  }
  function buildPoseBridge(parents,offsets,boundedNames,source,incoming,start,bridgeMs,metadata={},previousBridge=null,rootCorrection=null,groundLift=null){
    const roots=parents.flatMap((parent,index)=>parent<0?[index]:[]);
    const end=start+bridgeMs,first=source(start),last=incoming(end);
      const bases=first.local.map(rotation=>rotation.slice());
      const expressionKeys=[...new Set([...Object.keys(first.expression),...Object.keys(last.expression)])].sort();
      const positionDeltas=Boolean(first.deltas||last.deltas);
      const zeroDeltas=positionDeltas?Array(parents.length*3).fill(0):null;
      const stretchJoints=[...new Set([...(first.stretch??[]),...(last.stretch??[])].map(([joint])=>joint))];
      const zeroStretch=[0,0,0,0,0,0];
      function chart(pose,reference){
        const values=roots.flatMap(index=>pose.positions[index]);
        bases.forEach((base,index)=>values.push(...logarithm(multiply(transpose(base),pose.local[index]),reference?.slice(roots.length*3+index*3,roots.length*3+index*3+3))));
        expressionKeys.forEach(key=>values.push(pose.expression[key]||0));
        if(positionDeltas)values.push(...(pose.deltas?.flat()??zeroDeltas));
        if(stretchJoints.length){
          const stretches=new Map(pose.stretch);
          stretchJoints.forEach(joint=>values.push(...(stretches.get(joint)??zeroStretch)));
        }
        return values;
      }
      const startReference=chart(first),endReference=chart(last);
      const sourceBridge=previousBridge??first.packet.transition;
      const activeSourceBridge=sourceBridge&&start>=sourceBridge.startClockMs&&start<sourceBridge.endClockMs;
      const nearStart=activeSourceBridge&&start-sourceBridge.startClockMs<.4;
      const nearEnd=sourceBridge&&start>=sourceBridge.endClockMs&&start-sourceBridge.endClockMs<.4;
      const sourceSide=start<.4||nearStart||nearEnd?1:-1;
      const available=activeSourceBridge?(sourceSide>0?sourceBridge.endClockMs-start:start-sourceBridge.startClockMs):Infinity;
      const sourceStep=activeSourceBridge&&sourceBridge.method===trackingMethod ? .02 : .1;
      // A held exposure has zero derivatives. A stencil that crosses its cut
      // measures the pose jump and can send the bridge far outside either pose.
      const sourceChart=time=>chart(source(time),startReference);
      const before=activeSourceBridge?jet(sourceChart,start,sourceSide,Math.min(sourceStep,available/5))
        :clipJet(first,startReference,sourceChart,start,sourceSide);
      const after=clipJet(last,endReference,time=>chart(incoming(time),endReference),end,1);
      const expressionStart=roots.length*3+parents.length*3;
      const boundedExpressions={};
      expressionKeys.forEach((key,index)=>{
        if(!boundedNames.has(key))return;
        const channel=expressionStart+index;
        if(activeSourceBridge){
          const curve=sourceBridge.boundedExpressions?.[key];
          if(curve)before[channel]=expressionJet(curve,start-sourceBridge.startClockMs,
            sourceBridge.endClockMs-sourceBridge.startClockMs);
        }
        boundedExpressions[key]=boundedBernstein(before[channel],after[channel],bridgeMs,key);
      });
      const coefficients=hermite(before,after,bridgeMs);
      function bridged(time){
        if(time<start)return source(time);if(time>=end)return incoming(time);
        const values=evaluate(coefficients,time-start,bridgeMs),local=[],positions=[];
        let cursor=roots.length*3;
        bases.forEach(base=>{local.push(multiply(base,exponential(values.slice(cursor,cursor+3))));cursor+=3;});
        const expression={};expressionKeys.forEach(key=>{
          const curve=boundedExpressions[key];
          if(curve){
            const {points,u}=expressionSegment(curve,time-start,bridgeMs);
            expression[key]=bernstein(points,u);
          }else expression[key]=values[cursor];
          cursor++;
        });
        const world=[];
        const displacement=rootDisplacement(rootCorrection,(time-start)/bridgeMs);
        const deltas=positionDeltas?offsets.map((_,joint)=>values.slice(cursor+3*joint,cursor+3*joint+3)):undefined;
        if(deltas)cursor+=parents.length*3;
        const stretch=stretchJoints.length?stretchJoints.map((joint,i)=>[joint,values.slice(cursor+6*i,cursor+6*i+6)]):undefined;
        for(let joint=0;joint<parents.length;joint++){
          const parent=parents[joint];
          if(parent<0){
            const index=roots.indexOf(joint)*3;
            positions[joint]=values.slice(index,index+3);
            if(displacement)positions[joint]=positions[joint].map((value,axis)=>value+displacement[axis]);
            world[joint]=local[joint];
          }
          else{
            world[joint]=multiply(world[parent],local[joint]);
            const r=world[parent],offset=offsets[joint],p=positions[parent];
            const o=deltas?offset.map((value,axis)=>value+deltas[joint][axis]):offset;
            positions[joint]=[0,1,2].map(axis=>p[axis]+r[axis*3]*o[0]+r[axis*3+1]*o[1]+r[axis*3+2]*o[2]);
          }
        }
        if(groundLift)groundLift(world,positions,(time-start)/bridgeMs);
        return {local,positions,deltas,stretch,expression,packet:incoming(time).packet};
      }
      const status={...metadata,startClockMs:start,endClockMs:end,method:'so3-log-quintic-hermite-world-fk',
        startPVA:before,endPVA:after,coefficients,boundedExpressions,
        coordinateLayout:{rootJoints:roots.slice(),rotationVectorJoints:parents.length,expressionKeys}};
    if(rootCorrection)status.rootCorrection=rootCorrection;
    return {poseAt:bridged,status};
  }
  function rootDisplacement(correction,phase){
    // This window vanishes through second order at both bridge endpoints.
    const bump=64*phase**3*(1-phase)**3,centered=2*phase-1;
    return correction?.map(([a,b,c])=>bump*(a+b*centered+c*centered**2));
  }
  function sampleTrackingSource(source,time){
    // A rapid series of retargets can overlap many tracked bridges. Evaluate
    // their outgoing poses iteratively so they do not consume the call stack.
    const pending=[];
    let bridge;
    while((bridge=trackingBridges.get(source))){
      if(time>=bridge.end){
        source=bridge.incoming;
        break;
      }
      if(time>=bridge.start)pending.push(bridge.blend);
      source=bridge.source;
    }
    let pose=source(time);
    for(let i=pending.length-1;i>=0;i--)pose=pending[i](time,pose);
    return pose;
  }
  function buildTrackingBridge(parents,offsets,source,incoming,start,bridgeMs,metadata,rootCorrection=null,groundLift=null){
    const end=start+bridgeMs;
    const first=sampleTrackingSource(source,start),arrival=incoming(start);
    const relative=(from,to)=>multiply(transpose(from),to);
    const references=first.local.map((r,joint)=>logarithm(relative(r,arrival.local[joint])));
    function blend(time,outgoing){
      const target=incoming(time);
      if(time===start)return {...outgoing,packet:target.packet};
      const phase=(time-start)/bridgeMs;
      const u=Math.min(phase,1-phase),ramp=u**3*(10+u*(-15+6*u));
      const weight=phase<=.5?ramp:1-ramp;
      const local=outgoing.local.map((r,joint)=>{
        const difference=logarithm(relative(r,target.local[joint]),references[joint]);
        return multiply(r,exponential(difference.map(axis=>axis*weight)));
      });
      const displacement=rootDisplacement(rootCorrection,phase);
      const world=[],positions=[];
      const deltas=outgoing.deltas||target.deltas?offsets.map((row,joint)=>row.map((_,axis)=>{
        const value=outgoing.deltas?.[joint][axis]??0;
        return value+((target.deltas?.[joint][axis]??0)-value)*weight;
      })):undefined;
      let stretch;
      if(outgoing.stretch||target.stretch){
        const previous=new Map(outgoing.stretch),next=new Map(target.stretch),zero=[0,0,0,0,0,0];
        stretch=[...new Set([...previous.keys(),...next.keys()])].map(joint=>{
          const a=previous.get(joint)??zero,b=next.get(joint)??zero;
          return [joint,a.map((value,i)=>value+(b[i]-value)*weight)];
        });
      }
      for(let joint=0;joint<parents.length;joint++){
        const parent=parents[joint];
        if(parent<0){
          world[joint]=local[joint];
          positions[joint]=outgoing.positions[joint].map((v,i)=>v+(target.positions[joint][i]-v)*weight+(displacement?.[i]??0));
        }else{
          const r=world[parent],offset=offsets[joint],p=positions[parent];
          const o=deltas?offset.map((value,axis)=>value+deltas[joint][axis]):offset;
          world[joint]=multiply(r,local[joint]);
          positions[joint]=[0,1,2].map(i=>p[i]+r[3*i]*o[0]+r[3*i+1]*o[1]+r[3*i+2]*o[2]);
        }
      }
      if(groundLift)groundLift(world,positions,phase);
      const expression={};
      for(const name of new Set([...Object.keys(outgoing.expression),...Object.keys(target.expression)])){
        expression[name]=(1-weight)*(outgoing.expression[name]??0)+weight*(target.expression[name]??0);
      }
      return {local,positions,deltas,stretch,expression,packet:target.packet};
    }
    function poseAt(time){
      if(time>=end)return incoming(time);
      const outgoing=sampleTrackingSource(source,time);
      return time<start?outgoing:blend(time,outgoing);
    }
    trackingBridges.set(poseAt,{start,end,source,incoming,blend});
    const status={...metadata,startClockMs:start,endClockMs:end,method:trackingMethod};
    if(rootCorrection)status.rootCorrection=rootCorrection;
    return {poseAt,status};
  }
  function poseMatrices(pose,parents){
    const world=[],matrices=[];
    for(let joint=0;joint<parents.length;joint++){
      world[joint]=parents[joint]<0?pose.local[joint]:multiply(world[parents[joint]],pose.local[joint]);
      const r=world[joint],p=pose.positions[joint];
      matrices.push([r[0],r[3],r[6],0,r[1],r[4],r[7],0,r[2],r[5],r[8],0,p[0],p[1],p[2],1]);
    }
    return matrices;
  }
  function poseFields(pose,parents){
    const {localPositionDeltas,skinStretch,...packet}=pose.packet;
    return {...packet,jointMatrices:poseMatrices(pose,parents),jointPositions:pose.positions,expression:pose.expression,
      ...(pose.deltas?{localPositionDeltas:pose.deltas}:{}),...(pose.stretch?{skinStretch:pose.stretch}:{})};
  }
  function createPoseBridge(scene,{sourceAt,incomingAt,startClockMs,bridgeMs=240}){
    if(typeof sourceAt!=='function'||typeof incomingAt!=='function'||!Number.isFinite(startClockMs)||startClockMs<0||!Number.isFinite(bridgeMs)||bridgeMs<=0)
      throw Error('Pose bridge requires callable trajectories, nonnegative actor clock and positive duration');
    const parents=scene.joint_parents.slice(),offsets=scene.joint_offsets.map(row=>row.slice());
    const channels=new Set(Object.keys(scene.expressionMorphs?.channels||{}));
    const boundedNames=new Set([...channels,...Object.entries(scene.expressionMorphs?.aliases||{}).filter(([,channel])=>channels.has(channel)).map(([alias])=>alias)]);
    const bridge=buildPoseBridge(parents,offsets,boundedNames,time=>decode(sourceAt(time),parents),time=>decode(incomingAt(time),parents),startClockMs,bridgeMs,{trigger:'display-topology-change'});
    return {sample(actorMs){const pose=bridge.poseAt(actorMs);return {...poseFields(pose,parents),
      clockMs:actorMs,secondaryClockMs:actorMs,transitionApplied:actorMs>=startClockMs&&actorMs<startClockMs+bridgeMs,transition:bridge.status};},
      status(){return {...bridge.status,internalRAF:false,c2TransitionPassed:false};}};
  }
  function prepareTracking(library,actions){
    const configuration=library.transitionTracking;
    if(configuration===undefined)return new Map();
    if(!configuration||typeof configuration!=='object'||Array.isArray(configuration))
      throw Error('Transition tracking requires a source-to-destinations map');
    const ordinary=id=>actions.includes(id)&&!id.startsWith('interaction.drag.')&&!library.actions[id].loop;
    const tracking=new Map();
    for(const [source,destinations] of Object.entries(configuration)){
      if(!ordinary(source)||!Array.isArray(destinations)||destinations.some(target=>target===source||!ordinary(target)))
        throw Error('Transition tracking requires distinct nonlooping ordinary actions for '+source);
      tracking.set(source,new Set(destinations));
    }
    return tracking;
  }
  function prepareRecovery(library){
    const configuration=library.transitionRecovery;
    if(configuration===undefined)return new Map();
    if(!configuration||typeof configuration!=='object'||Array.isArray(configuration))
      throw Error('Transition recovery requires a source-to-recovery map');
    const ordinary=id=>Object.hasOwn(library.actions,id)&&!id.startsWith('interaction.drag.');
    return new Map(Object.entries(configuration).map(([source,rule])=>{
      const {phaseMs,maxDurationMs,destinations,duringEntry=false}=rule??{};
      if(!ordinary(source)||library.actions[source].loop||!Array.isArray(phaseMs)||phaseMs.length!==2||
         !phaseMs.every(Number.isFinite)||phaseMs[0]<0||phaseMs[0]>=phaseMs[1]||phaseMs[1]>library.actions[source].durationMs||
         !Number.isFinite(maxDurationMs)||maxDurationMs<=0||typeof duringEntry!=='boolean'||
         !Array.isArray(destinations)||!destinations.length||
         destinations.some(target=>typeof target!=='string'||source===target||
           !(ordinary(target)||target===hold&&Object.hasOwn(library.actions,hold)&&Object.hasOwn(library.actions,release))))
        throw Error('Invalid transition recovery for '+source);
      return [source,{begin:phaseMs[0],end:phaseMs[1],maxDurationMs,duringEntry,destinations:new Set(destinations)}];
    }));
  }
  function recoverPose(source,start,elapsed,rule,entryRemainder){
    const span=rule.end-elapsed;
    // Leave an active entrance on its original clock. The rest of the recovery
    // advances along the authored path with unchanged speed at both ends.
    const lead=Math.min(entryRemainder,span);
    const remaining=span-lead;
    const duration=Math.min(remaining,rule.maxDurationMs);
    const endClockMs=start+lead+duration;
    const sourceTime=time=>{
      if(duration===remaining)return time;
      const phase=Math.max(0,Math.min(1,(time-start-lead)/duration));
      return time+(remaining-duration)*phase**3*(10+phase*(-15+6*phase));
    };
    return {endClockMs,phaseAt:time=>elapsed+sourceTime(time)-start,
      poseAt:time=>source(sourceTime(time))};
  }
  function prepareTransitionGround(scene,configuration,actions){
    if(configuration===undefined)return null;
    const {floorY,shoeOwners,groundedActions=[]}=configuration??{};
    if(!Number.isFinite(floorY)||!Array.isArray(shoeOwners)||!shoeOwners.length||
       shoeOwners.some(owner=>!Number.isInteger(owner)||!scene.vertex_owners?.includes(owner))||
       !Array.isArray(groundedActions)||groundedActions.some(action=>!actions.includes(action)))
      throw Error('Transition ground requires a finite floorY, registered shoe owners and valid grounded actions');
    const owners=new Set(shoeOwners),vertices=[],grounded=new Set(groundedActions);
    scene.positions.forEach((point,index)=>{
      if(!owners.has(scene.vertex_owners[index]))return;
      const weights=scene.skin_weights[index];
      vertices.push(scene.skin_joints[index].flatMap((joint,k)=>{
        const weight=weights[k],rest=scene.joint_rest[joint];
        return weight?[[joint,weight*(point[0]-rest[0]),weight*(point[1]-rest[1]),weight*(point[2]-rest[2]),weight]]:[];
      }));
    });
    function soleDepth(world,positions){
      let deepest=-Infinity;
      for(const vertex of vertices){
        let height=0;
        for(const [joint,x,y,z,weight] of vertex){
          const r=world[joint];
          height+=r[3]*x+r[4]*y+r[5]*z+positions[joint][1]*weight;
        }
        deepest=Math.max(deepest,height-floorY);
      }
      return deepest;
    }
    const parents=scene.joint_parents;
    function poseSoleDepth(pose){
      const world=[];
      parents.forEach((parent,joint)=>{world[joint]=parent<0?pose.local[joint]:multiply(world[parent],pose.local[joint]);});
      return soleDepth(world,pose.positions);
    }
    const states=requests=>Object.values(requests??{}).map(request=>request?.state??request);
    const hasBodySupport=(requests,bodyRequests)=>requests.includes('body-support-request')||bodyRequests?.length>0;
    const planted=state=>state==='planted'||state==='stance';
    const footSupport=state=>['planted','stance','toe','toe-anchor-request'].includes(state);
    const smooth=u=>u**3*(10+u*(-15+6*u));
    function bridge(first,last,clip,offset,bridgeMs,{groundedSource,groundedTarget}){
      const source=states(first.packet.supportRequests),target=states(last.packet.supportRequests),requests=[...source,...target];
      if(hasBodySupport(target,last.packet.bodySupportRequests)||!requests.some(footSupport))return null;
      const clipStart=clip.loop?offset%clip.durationMs:offset;
      const inBridge=frame=>{
        const fromStart=frame.timeMs-clipStart;
        const delta=clip.loop&&fromStart<0?fromStart+clip.durationMs:fromStart;
        return delta>=0&&delta<=bridgeMs;
      };
      const releasingBody=hasBodySupport(source,first.packet.bodySupportRequests);
      if(releasingBody){
        const body=first.packet.bodySupportRequests;
        if(!groundedTarget||!target.some(footSupport)||!body.length||!body.every(request=>request.state==='release'))return null;
        const initialFrame=clip.frames.findLast(frame=>frame.timeMs<=clipStart)??clip.frames[0];
        const bodySupported=frame=>hasBodySupport(states(frame.support),frame.bodySupportRequests);
        if(bodySupported(initialFrame)||clip.frames.some(frame=>inBridge(frame)&&bodySupported(frame)))return null;
      }
      const keepStance=!releasingBody&&(groundedSource||groundedTarget)&&source.length>0&&source.length===target.length&&requests.every(planted)&&!clip.frames.some(frame=>{
        if(!inBridge(frame))return false;
        const frameStates=states(frame.support);
        return frameStates.length!==target.length||!frameStates.every(planted);
      });
      const depthBefore=poseSoleDepth(first),depthAfter=poseSoleDepth(last);
      const before=keepStance?depthBefore:Math.max(0,depthBefore);
      const after=keepStance?depthAfter:Math.max(0,depthAfter);
      return (world,positions,phase)=>{
        // Keep endpoint clearance and pose derivatives. Lowering is permitted
        // only across a requested stance with no airborne destination phase.
        const allowance=before+(after-before)*smooth(phase);
        const excess=soleDepth(world,positions)-allowance;
        if(excess===0||excess<0&&!keepStance)return;
        const envelope=smooth(Math.min(1,Math.min(phase,1-phase)*6));
        const lift=envelope*excess*smooth(Math.min(1,Math.abs(excess)));
        positions.forEach(position=>{position[1]-=lift;});
      };
    }
    function constrainAuthoredPose(pose){
      // Grounded clips can contain airborne phases. Only subtract actual floor
      // penetration, with a smooth onset over the first source pixel.
      const depth=poseSoleDepth(pose);
      if(depth>0){
        const lift=depth*smooth(Math.min(1,depth));
        pose.positions.forEach(position=>{position[1]-=lift;});
      }
      return pose;
    }
    return {grounded,bridge,constrainAuthoredPose};
  }
  function prepareRootCorrections(library,actions,bridgeMs,trackingEdges){
    const corrections=new Map();
    for(const [source,windows] of Object.entries(library.transitionRootCorrections??{})){
      if(!actions.includes(source))throw Error('Unknown root correction source '+source);
      const rules=[];
      let previousEnd=-1;
      for(const {phaseMs:[first,last],durationMs,destinations,fadeMs=[0,0],tracking=false} of windows){
        if(![first,last,durationMs].every(Number.isFinite)||first<0||first<=previousEnd||first>last||
           last>library.actions[source].durationMs||durationMs<=0)
          throw Error('Invalid root correction window for '+source);
        if(typeof tracking!=='boolean'||!Array.isArray(fadeMs)||fadeMs.length!==2||
           !fadeMs.every(value=>Number.isFinite(value)&&value>=0)||fadeMs[0]+fadeMs[1]>last-first)
          throw Error('Invalid root correction fade for '+source);
        previousEnd=last;
        const entries=new Map();
        for(const [target,axes] of Object.entries(destinations)){
          if(!actions.includes(target)||source===target||axes.length!==3||
             !axes.every(axis=>Array.isArray(axis)&&axis.length===3&&axis.every(Number.isFinite)))
            throw Error('Invalid root correction for '+source+' -> '+target);
          if(tracking&&!trackingEdges.get(source)?.has(target))
            throw Error('Tracking root correction requires a tracked transition for '+source+' -> '+target);
          entries.set(target,axes.map(axis=>axis.slice()));
        }
        if(durationMs===bridgeMs)rules.push({first,last,entries,fadeIn:fadeMs[0],fadeOut:fadeMs[1],tracking});
      }
      corrections.set(source,rules);
    }
    return corrections;
  }
  function create(scene,library,{bridgeMs=240,initialAction='idle',initialClockMs=0}={}){
    if(!Number.isFinite(initialClockMs)||initialClockMs<0)throw Error('Initial actor clock must be finite and nonnegative');
    if(!Motion)throw Error('PetMotionRuntime must be loaded before transition-runtime');
    const sampler=Motion.create(scene,library),actions=sampler.actions(),parents=scene.joint_parents.slice(),offsets=scene.joint_offsets.map(row=>row.slice());
    if(!Number.isFinite(bridgeMs)||bridgeMs<=0||!actions.includes(initialAction)||initialAction.startsWith('interaction.drag.'))throw Error('Valid ordinary initial action and positive bridgeMs required');
    const morphs=scene.expressionMorphs,channels=new Set(Object.keys(morphs?.channels||{}));
    const boundedNames=new Set([...channels,...Object.entries(morphs?.aliases||{}).filter(([,channel])=>channels.has(channel)).map(([alias])=>alias)]);
    let clockMs=initialClockMs,actionId=initialAction,actionStartMs=initialClockMs,actionPhaseOffsetMs=0,resume=null,currentBridge=null,transitionCount=0;
    const trackingEdges=prepareTracking(library,actions);
    const recoveryRules=prepareRecovery(library);
    const transitionGround=prepareTransitionGround(scene,library.transitionGround,actions);
    const rootCorrections=prepareRootCorrections(library,actions,bridgeMs,trackingEdges);
    let trackingSource=null,recovery=null,dragRecovery=null;
    function ordinary(action,start,offset=0){
      const sample=time=>decode(sampler.sample(action,Math.max(0,time-start+offset)),parents);
      return transitionGround?.grounded.has(action)?time=>transitionGround.constrainAuthoredPose(sample(time)):sample;
    }
    let poseAt=ordinary(actionId,actionStartMs);
    function advance(time){
      if(!Number.isFinite(time)||time<clockMs)throw Error('Transition actorMs must be monotonic and finite');
      if(actionId===release){
        const end=actionStartMs+library.actions[release].durationMs;
        if(time>=end){
          clockMs=end;
          if(dragRecovery){
            actionId=dragRecovery.sourceAction;
            actionStartMs=end;
            actionPhaseOffsetMs=Math.min(dragRecovery.phaseAt(end),library.actions[actionId].durationMs);
            if(end<dragRecovery.endClockMs)recovery={...dragRecovery,target:null};
            dragRecovery=null;
            if(resume?.id!==actionId)request(resume?.id??'idle','release-complete',resume?.offsetMs??0);
          }else request(resume?.id??'idle','release-complete',resume?.offsetMs??0);
          resume=null;
        }
      }
      if(recovery&&time>=recovery.endClockMs){
        clockMs=recovery.endClockMs;
        if(recovery.target)request(recovery.target,recovery.trigger,recovery.offsetMs,true);
        else{
          actionStartMs=clockMs;
          actionPhaseOffsetMs=recovery.phaseAt(clockMs);
          recovery=null;
        }
      }
      clockMs=time;
    }
    function request(next,trigger,resumeOffsetMs=0,afterRecovery=false,restart=false){
      if(!actions.includes(next))throw Error('Unknown action '+next);
      const replay=restart&&next===actionId;
      if(next===actionId&&!replay){
        if(recovery)recovery.target=null;
        return;
      }
      if((actionId===hold||actionId===release)&&['scheduler','input'].includes(trigger)&&next!==hold&&next!==release){
        if(resume?.id!==next)resume={id:next,offsetMs:0};
        return;
      }
      if(next===release&&!(actionId===hold&&trigger==='drag-end'))throw Error('Drag release requires held state and drag-end');
      if(actionId===hold&&next!==release)throw Error('Held state only releases through drag-end');
      if(next===hold&&trigger!=='drag-start')throw Error('Drag hold requires drag-start');
      if(actionId===release&&next!==hold&&trigger!=='release-complete')throw Error('Release must complete before task resume');
      const requestedAt=clockMs;
      if(next===release&&dragRecovery&&requestedAt<dragRecovery.endClockMs){
        // The held animation never started. Preserve the visible source path
        // and complete the pointer release without inserting a drag pose.
        poseAt=dragRecovery.poseAt;
        actionId=release;
        actionStartMs=requestedAt;
        actionPhaseOffsetMs=0;
        currentBridge=null;
        transitionCount++;
        return;
      }
      const interruptedDrag=dragRecovery;
      dragRecovery=null;
      const elapsed=recovery?recovery.phaseAt(requestedAt):requestedAt-actionStartMs+actionPhaseOffsetMs;
      const recoveryRule=recoveryRules.get(actionId);
      const entryRemainder=Math.max(0,(currentBridge?.endClockMs??requestedAt)-requestedAt);
      let start=requestedAt;
      let bridgeElapsed=elapsed;
      if(next===hold&&interruptedDrag&&requestedAt<interruptedDrag.endClockMs){
        dragRecovery=interruptedDrag;
        start=dragRecovery.endClockMs;
      }else if(!replay&&!afterRecovery&&recoveryRule?.destinations.has(next)&&elapsed>=recoveryRule.begin&&elapsed<recoveryRule.end&&
         (!entryRemainder||recoveryRule.duringEntry)){
        recovery??=recoverPose(poseAt,requestedAt,elapsed,recoveryRule,entryRemainder);
        poseAt=recovery.poseAt;
        if(next!==hold){
          Object.assign(recovery,{target:next,trigger,offsetMs:resumeOffsetMs});
          return;
        }
        // Drag starts now, including cursor motion and a possible early release.
        // Only the pose follows the recovery before entering the drag clip.
        start=recovery.endClockMs;
        bridgeElapsed=recoveryRule.end;
        dragRecovery={...recovery,sourceAction:actionId};
        resume.offsetMs=bridgeElapsed;
      }
      recovery=null;
      const rule=rootCorrections.get(actionId)?.find(({first,last})=>bridgeElapsed>=first&&bridgeElapsed<=last);
      const metadata={fromAction:actionId,toAction:next,trigger};
      const tracking=!replay&&(trackingEdges.get(actionId)?.has(next)??false);
      let correction=rule?.tracking===tracking?rule.entries.get(next):null;
      if(correction&&(rule.fadeIn||rule.fadeOut)){
        const u=Math.min(1,rule.fadeIn?(bridgeElapsed-rule.first)/rule.fadeIn:1,
          rule.fadeOut?(rule.last-bridgeElapsed)/rule.fadeOut:1);
        const envelope=u**3*(10+u*(-15+6*u));
        correction=correction.map(axis=>axis.map(value=>value*envelope));
      }
      const sourceDuration=library.actions[actionId].durationMs;
      let offset=tracking&&bridgeElapsed<sourceDuration
        ?bridgeElapsed/sourceDuration*library.actions[next].durationMs
        :resumeOffsetMs;
      // Give a newly selected source performance its complete timeline after
      // the entrance. Otherwise the blend consumes the first source poses.
      if(!tracking&&offset===0&&(restart||library.actions[next].sampleMode==='source-continuous'))offset=-bridgeMs;
      const target=ordinary(next,start,offset);
      // Zero elapsed time makes the previous tracked blend's outgoing pose and jets
      // the same source. Coalesce synchronous retargets instead of nesting them.
      const source=tracking&&currentBridge?.startClockMs===start&&trackingSource ? trackingSource : poseAt;
      const groundLift=transitionGround&&!correction
        ? transitionGround.bridge(tracking?sampleTrackingSource(source,start):source(start),target(start+bridgeMs),library.actions[next],offset,bridgeMs,
          {groundedSource:transitionGround.grounded.has(actionId),groundedTarget:transitionGround.grounded.has(next)})
        : null;
      if(groundLift)metadata.groundConstraint='registered-shoe-floor';
      const bridge=tracking
        ? buildTrackingBridge(parents,offsets,source,target,start,bridgeMs,metadata,correction,groundLift)
        : buildPoseBridge(parents,offsets,boundedNames,source,target,start,bridgeMs,metadata,currentBridge,correction,groundLift);
      trackingSource=tracking?source:null;
      currentBridge=bridge.status;
      poseAt=bridge.poseAt;actionId=next;actionStartMs=requestedAt;actionPhaseOffsetMs=offset-(start-requestedAt);transitionCount++;
    }
    function packetAt(time){
      const pose=poseAt(time);
      const active=currentBridge&&time>=currentBridge.startClockMs&&time<currentBridge.endClockMs;
      return {...poseFields(pose,parents),
        clockMs:time,secondaryClockMs:time,actionId,actionElapsedMs:actionPhaseOffsetMs<0?
          Math.max(0,time-actionStartMs+actionPhaseOffsetMs):time-actionStartMs,
        transitionApplied:Boolean(active),transition:active?currentBridge:null,samplerOnly:false,
        c2TransitionPassed:false,supportPassed:false,collisionPassed:false};
    }
    return {
      sampleAt(actorMs){return packetAt(actorMs);},
      sample(actorMs,requestedAction,trigger='scheduler'){advance(actorMs);if(requestedAction)request(requestedAction,trigger);return packetAt(clockMs);},
      selectAction(next,actorMs=clockMs,{restart=false}={}){advance(actorMs);request(next,'input',0,false,restart);return packetAt(clockMs);},
      beginDrag(actorMs=clockMs){
        advance(actorMs);
        if(actionId!==hold){
          if(actionId!==release){
            const clip=library.actions[actionId],elapsed=recovery?recovery.phaseAt(clockMs):clockMs-actionStartMs+actionPhaseOffsetMs;
            resume={id:actionId,offsetMs:Math.max(0,clip.loop?elapsed:Math.min(clip.durationMs,elapsed))};
          }
          request(hold,'drag-start');
        }
        return packetAt(clockMs);
      },
      endDrag(actorMs=clockMs){advance(actorMs);request(release,'drag-end');return packetAt(clockMs);},
      actions(){return actions.slice();},
      status(){return {clockMs,actionId,actionStartMs,actionPhaseOffsetMs,resumeAction:resume?.id??null,transitionCount,
        ...(recovery?{recovery:{target:recovery.target,endClockMs:recovery.endClockMs}}:{}),
        activeTransition:Boolean(currentBridge&&clockMs>=currentBridge.startClockMs&&clockMs<currentBridge.endClockMs),lastBridge:currentBridge,
        method:'so3-log-quintic-hermite-world-fk',internalRAF:false,c2TransitionPassed:false,supportPassed:false,collisionPassed:false};}
    };
  }
  return {create,createPoseBridge};
});
