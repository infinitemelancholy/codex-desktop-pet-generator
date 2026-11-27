/* Sparse rest-mesh expression channels. No texture substitution or clock. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.PetExpressionRuntime=api;})(globalThis,()=>{
 'use strict';
 function create(scene){
  const morphs=scene.expressionMorphs;
  if(!morphs||morphs.vertexCount!==scene.positions.length||!morphs.channels||typeof morphs.channels!=='object')throw Error('Expression morph vertex contract mismatch');
  const names=Object.keys(morphs.channels),aliases=morphs.aliases??{},aliasScales=morphs.aliasScales??{};
  const key=(prefix,name)=>prefix?prefix+'.'+name:name,external=new Set();
  for(const eye of scene.gazeEyes??[])for(const name of ['eyeYaw','eyePitch'])external.add(key(eye.actorPrefix??'',name));
  if(scene.frontContactFaces){
   for(const side of ['Left','Right'])for(const name of ['use'+side+'Hand','foreground'+side+'Hand','foreground'+side+'Sleeve'])external.add(name);
  }
  if(scene.frontContactUpperArmFaces)for(const side of ['Left','Right']){
   external.add('upperArmBehind'+side+'Face');
   external.add('foreground'+side+'UpperArm');
  }
  const materialGroups=scene.expressionMaterialGroups??[{actorPrefix:'',materials:scene.expressionMaterials??{}}];
  for(const group of materialGroups)for(const name of Object.keys(group.materials))if(name!=='eyelidClose')external.add(key(group.actorPrefix,name));
  if(names.length>16)throw Error('Expression runtime supports at most sixteen explicit morph channels');
  for(const name of names){const row=morphs.channels[name];
   if(!Array.isArray(row.indices)||!Array.isArray(row.deltas)||row.indices.length!==row.deltas.length||new Set(row.indices).size!==row.indices.length||row.indices.some(x=>!Number.isInteger(x)||x<0||x>=morphs.vertexCount)||row.deltas.some(d=>!Array.isArray(d)||d.length!==3||d.some(x=>typeof x!=='number'||!Number.isFinite(x))))throw Error('Invalid sparse expression channel '+name);
  }
  if(Object.values(aliases).some(name=>!names.includes(name)))throw Error('Expression alias references unknown channel');
  if(Object.entries(aliasScales).some(([name,value])=>!(name in aliases)||!Number.isFinite(value)||value<0||value>1))throw Error('Invalid expression alias intensity');
  const buffer=new Float32Array(Math.max(1,names.length));let unbound=[];
  return {names,weights(expression={}){
   buffer.fill(0);unbound=[];
   for(const[name,value]of Object.entries(expression)){
    if(typeof value!=='number'||!Number.isFinite(value))throw Error('Expression weight must be finite: '+name);
    const channel=aliases[name]??name,index=names.indexOf(channel);
    if(index<0){if(value!==0&&!external.has(name))unbound.push(name);if(external.has(name)&&!name.endsWith('eyeYaw')&&!name.endsWith('eyePitch')&&(value<0||value>1))throw Error('Material expression weight must be in [0,1]: '+name);}else{if(value<0||value>1)throw Error('Bound expression weight must be in [0,1]: '+name);buffer[index]=Math.max(buffer[index],value*(aliasScales[name]??1));}
   }
   return buffer;
  },status(){return {channels:names,externalChannels:[...external],unboundExpressions:[...new Set([...(morphs.unboundExpressions??[]),...unbound])].filter(name=>!external.has(name)),mouthInterior:morphs.mouthInterior,materialChannels:materialGroups.flatMap(group=>Object.keys(group.materials).map(name=>key(group.actorPrefix,name))),textureSubstitution:materialGroups.flatMap(group=>Object.keys(group.materials).map(name=>key(group.actorPrefix,name))).length>0,internalRAF:false};}};
 }
 return {create};
});

