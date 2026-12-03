(async () => {
  const {route, action, yaws, motionPath, resourceBase} = STREAM_OPTIONS;
  const post = async (name, payload) => {
    for (let retry = 0; ; retry++) {
      let response;
      try {
        response = await fetch(route + '/' + name, {method:'POST', body:payload});
      } catch (error) {
        if (retry === 2) throw error;
        continue;
      }
      if (!response.ok) throw Error('Audit response ' + response.status + ' for ' + name);
      return;
    }
  };
  const postJSON = (name, value) => post(name, JSON.stringify(value));
  const captureCanvas = (width, height) => Object.assign(document.createElement('canvas'), {width,height});
  try {
    await previewReady;
    const scene = window.modelScene;
    if (!scene || scene.positionMode === 'world-stream')
      throw Error('The frozen preview has no supported joint-motion scene for exposure audit');
    const baseURL = new URL(resourceBase ?? location.href, location.href);
    const motionURL = motionPath ? new URL(motionPath, location.href) : new URL(scene.motionURL, baseURL);
    const response = await fetch(motionURL);
    if (!response.ok) throw Error('Frozen motion HTTP ' + response.status);
    const motions = await response.json();
    const clip = motions.actions?.[action];
    if (!clip?.frames?.length) throw Error('Unknown joint-motion action ' + action);
    const local = clip.frames.every(frame => Array.isArray(frame.localRotations));
    const timeline = local ? PetMotionRuntime.create(scene, motions) : null;
    const plan = clip.frames.filter(frame => !clip.loop || frame.timeMs < clip.durationMs)
      .map(frame => ({timeMs:frame.timeMs, sourceFrameId:frame.sourceFrameId??null, sourcePtsMs:frame.sourcePtsMs??null}));
    if (!clip.loop && plan.at(-1).timeMs < clip.durationMs) plan.push({...plan.at(-1), timeMs:clip.durationMs});
    const clocked = timeline && Number.isFinite(clip.sourceStartPtsMs) && plan.every(row =>
      typeof row.sourceFrameId === 'string' && Number.isFinite(row.sourcePtsMs));
    const bounds = scene.renderBounds ?? [0,0,...scene.imageSize];
    const span = [bounds[2]-bounds[0], bounds[3]-bounds[1]];
    const scale = 228/Math.max(...span);
    const [width,height] = span.map(value => Math.max(1, Math.round(scale*value)));
    const owners = scene.face_owners ?? [];
    const hasFaceIds = owners.length > 0 && PetModelRenderer.faceIdEncoding === 'rgb24-le-plus-one';
    const hasMaterialIds = hasFaceIds && owners.length <= 0xfffff &&
      PetModelRenderer.materialIdEncoding === 'rgb20-face-plus-one-bit20-side-bit21-state';
    const hasTransparentCoverage=hasFaceIds&&!scene.frontContactFaces&&
     PetModelRenderer.transparentCoverageEncoding==='rgb24-face-plus-one-alpha-reject-v1';
    const protectedRanges = Object.entries(scene.frontContactPalmFrom ?? {}).flatMap(([side,start]) => {
      const span = scene.frontContactFaces?.['replacement'+side[0].toUpperCase()+side.slice(1)];
      return span ? [[start,span[1]]] : [];
    });
    await postJSON('plan', {width,height,plan,durationMs:clip.durationMs,loop:clip.loop,clocked:Boolean(clocked),
      hasFaceIds,hasMaterialIds,hasTransparentCoverage,owners:hasFaceIds?Array.from(owners):[],protectedRanges,
      materialEvidence:hasMaterialIds?scene.materialEvidence??{}:{},detachedOwners:scene.appearanceAuditDetachedOwners??[]});
    const color = await PetModelRenderer.create(captureCanvas(width,height),scene,{baseURL:baseURL.href});
    try {
      const labels = hasFaceIds ? await PetModelRenderer.create(captureCanvas(width,height),scene,
        {baseURL:baseURL.href,faceIds:true,materialIds:hasMaterialIds}) : null;
      let coverage;
      try {
        if(hasTransparentCoverage)coverage=await PetModelRenderer.create(captureCanvas(width,height),scene,
          {baseURL:baseURL.href,coverageWitness:1});
        for (const [angle,yaw] of yaws.entries()) {
          const started = performance.now();
          let batch = [], batchIndex = 0, holdIntervals = 0;
          const flush = async () => {
            await post('batch/'+angle+'/'+batchIndex++, new Blob(batch));
            batch = [];
          };
          for (const [index,row] of plan.entries()) {
            const frame = clip.frames[Math.min(index,clip.frames.length-1)];
            const packet = timeline?.sample(action,row.timeMs) ?? {...frame,clockMs:row.timeMs,actionId:action};
            if (timeline && Math.abs(packet.sampleTimeMs-row.timeMs)>1e-6 ||
                clocked && (packet.sourceFrameId!==row.sourceFrameId || !Number.isFinite(packet.sourcePtsMs) ||
                Math.abs(packet.sourcePtsMs-row.sourcePtsMs)>1e-6 || !Number.isFinite(packet.sourceClockMs) ||
                Math.abs(packet.sourceClockMs-(clip.sourceStartPtsMs+row.timeMs))>1e-6))
              throw Error('Frozen source clock mismatch at key ' + index);
            if (index+1<plan.length && packet.sourceSpanMode==='hold') holdIntervals++;
            const pose = {...packet, actionId:action, yaw:yaw*Math.PI/180};
            if (!color.render(pose) || (labels && !labels.render(pose))) throw Error('WebGL failed to draw key ' + index);
            batch.push(color.readPixels());
            if (labels) batch.push(labels.readPixels());
            if (coverage){
              if(!coverage.render(pose))throw Error('WebGL failed to draw transparent coverage at key '+index);
              batch.push(coverage.readPixels());
            }
            if ((index+1)%8===0) await flush();
          }
          if (batch.length) await flush();
          await postJSON('angle/'+angle,{elapsedMs:Math.round(performance.now()-started),holdIntervals});
        }
      } finally {
        coverage?.dispose();
        labels?.dispose();
      }
    } finally {
      color.dispose();
    }
    await post('done','');
  } catch (error) {
    await post('error', String(error.stack??error));
  }
})();
