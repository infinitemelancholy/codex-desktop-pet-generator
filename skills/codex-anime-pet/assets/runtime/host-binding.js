/* Local character identity is independent of the selected Codex host identity. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object' && module.exports)module.exports=api;
  else root.PetHostBinding=api;
})(typeof globalThis==='object'?globalThis:this,function(){
  'use strict';
  function createHostBinding(config,env=globalThis){
    const {hostId,characterId,packageVersion,nativeFallbackPolicy='restore-host'}=config;
    if([hostId,characterId,packageVersion].some(value=>typeof value!=='string'||!value.trim()) ||
       nativeFallbackPolicy!=='restore-host')throw Error('Invalid local character host binding');
    const button=env.document.querySelector('[data-testid="avatar-mascot-button"]');
    const sprite=button?.querySelector('[data-codex-pet-state]');
    if(!env.electronBridge||!sprite||sprite.dataset.codexPetId!==hostId)
      throw Error('Selected native host does not match binding');
    const saved=['visibility','background-image'].map(key=>({key,
      value:sprite.style.getPropertyValue(key),priority:sprite.style.getPropertyPriority(key)}));
    const buttonOverflow={value:button.style.getPropertyValue('overflow'),priority:button.style.getPropertyPriority('overflow')};
    let ownsOverflow=false;
    let ownsHidden=false;
    let envelope=null,layoutRevision=null,reportedMascot=null;
    const onLayout=event=>{
      const message=event.data;
      if(message?.type==='avatar-overlay-layout-changed'){
        layoutRevision=message.layoutRevision;reportedMascot=message.layout?.mascot??null;
      }
    };
    function matches(){return button.isConnected && button.contains(sprite) && sprite.dataset.codexPetId===hostId;}
    function restoreHost(){
      // A user-selected different host owns its new sprite styles.
      const sameHost=matches();
      for(const {key,value,priority} of saved){
        if(!sameHost && !(key==='visibility'&&ownsHidden&&sprite.style.getPropertyValue(key)==='hidden'))continue;
        if(value)sprite.style.setProperty(key,value,priority);
        else sprite.style.removeProperty(key);
      }
      if(ownsOverflow&&button.style.getPropertyValue('overflow')==='visible'){
        if(buttonOverflow.value)button.style.setProperty('overflow',buttonOverflow.value,buttonOverflow.priority);
        else button.style.removeProperty('overflow');
      }
      ownsOverflow=false;ownsHidden=false;return sameHost;
    }
    return Object.freeze({hostId,characterId,packageVersion,nativeFallbackPolicy,
      button,sprite,matches,restoreHost,
      hideHost(){if(!matches())throw Error('Native host selection changed');sprite.style.setProperty('visibility','hidden');ownsHidden=true;},
      allowCanvasOverflow(){
        if(!matches())throw Error('Native host selection changed');
        button.style.setProperty('overflow','visible');ownsOverflow=true;
      },
      configureWindowEnvelope(layout,imageSize){
        if(!envelope){
          const measure=env.document.querySelector('[data-avatar-overlay-size="mascot"]');
          if(!measure||typeof env.electronBridge.sendMessageFromView!=='function')
            throw Error('Native mascot measurement contract is unavailable');
          const rect=sprite.getBoundingClientRect();
          const elements=[[sprite,['position','left','top','width','height']],
            [button,['width','height']],[measure,['width','height']]];
          envelope={measure,width:rect.width,height:rect.height,saved:elements.flatMap(([element,keys])=>
            keys.map(key=>({element,key,value:element.style.getPropertyValue(key),priority:element.style.getPropertyPriority(key)})))};
          env.addEventListener('message',onLayout);
        }
        const {sourceScale:scale,renderBounds:view,cssWidth:width,cssHeight:height}=layout;
        const left=-((envelope.width-imageSize[0]*scale)/2+view[0]*scale);
        const top=-(envelope.height-imageSize[1]*scale+view[1]*scale);
        for(const [key,value]of Object.entries({position:'absolute',left:left+'px',top:top+'px',width:envelope.width+'px',height:envelope.height+'px'}))
          if(sprite.style.getPropertyValue(key)!==value)sprite.style.setProperty(key,value,'important');
        for(const element of [button,envelope.measure]){
          if(element.style.getPropertyValue('width')!==width+'px')element.style.setProperty('width',width+'px','important');
          if(element.style.getPropertyValue('height')!==height+'px')element.style.setProperty('height',height+'px','important');
        }
        // The installed page's ResizeObserver sends the complete existing
        // element-size message, preserving tray, controls and presentation.
        // A renderer layout notification is separate from OS window readback.
        return {requestedMascot:{width,height},layoutRevision,reportedMascot,
          layoutAcknowledged:reportedMascot!==null&&Math.abs(reportedMascot.width-width)<1&&Math.abs(reportedMascot.height-height)<1,
          nativeWindowBoundsAcknowledged:false};
      },
      restoreWindowEnvelope(){
        if(!envelope)return;
        for(const {element,key,value,priority}of envelope.saved){
          if(value)element.style.setProperty(key,value,priority);else element.style.removeProperty(key);
        }
        env.removeEventListener('message',onLayout);envelope=null;
      },
      assertCurrent(){if(!matches())throw Error('Native host selection changed');},
      snapshot(){return {hostId,characterId,packageVersion,nativeFallbackPolicy,hostMatches:matches()};}});
  }

  class CharacterLifecycle{
    constructor(binding,{prepare,checkpoint}){
      this.binding=binding;this.prepare=prepare;this.checkpoint=checkpoint;
      this.current=null;this.busy=false;
    }
    async switchCharacter(selection){
      if(this.busy)throw Error('Character switch already in progress');
      this.binding.assertCurrent();this.busy=true;
      let candidate=null,oldReleased=false;
      try{
        // prepare decodes only; activate is the first display mutation.
        candidate=await this.prepare(selection);
        if(!candidate||['activate','render','renderFallback','snapshot','dispose'].some(
          name=>typeof candidate[name]!=='function'))throw Error('Incomplete character lifecycle');
        this.binding.assertCurrent();
        if(this.current){
          await this.checkpoint(this.current.selection,this.current.runtime.snapshot());
          const previous=this.current;this.current=null;oldReleased=true;
          await previous.runtime.dispose();
        }
        this.binding.restoreHost();
        await candidate.activate();
        this.binding.assertCurrent();
        this.current={selection,runtime:candidate};candidate=null;
      }catch(error){
        if(candidate){
          try{await candidate.dispose();}catch(disposeError){
            throw new AggregateError([error,disposeError],'Character switch and candidate cleanup failed');
          }finally{if(oldReleased||!this.current)this.binding.restoreHost();}
        }else if(oldReleased||!this.current)this.binding.restoreHost();
        throw error;
      }finally{this.busy=false;}
    }
    render(frame){
      this.binding.assertCurrent();
      if(!this.current)return {handled:false};
      let result;
      try{result=this.current.runtime.render(frame);}catch(error){
        return this.current.runtime.renderFallback(frame,{reason:'primary-render-error',error});
      }
      return result?.handled?result:this.current.runtime.renderFallback(frame,{reason:'unhandled'});
    }
    async stop(){
      if(this.busy)throw Error('Cannot stop during a character switch');
      this.busy=true;
      const previous=this.current;this.current=null;
      try{
        if(previous){
          try{await this.checkpoint(previous.selection,previous.runtime.snapshot());}
          finally{await previous.runtime.dispose();}
        }
      }finally{this.binding.restoreHost();this.busy=false;}
    }
    snapshot(){return {binding:this.binding.snapshot(),switching:this.busy,
      selection:this.current?.selection??null,runtime:this.current?.runtime.snapshot()??null};}
  }
  return {createHostBinding,CharacterLifecycle};
});
