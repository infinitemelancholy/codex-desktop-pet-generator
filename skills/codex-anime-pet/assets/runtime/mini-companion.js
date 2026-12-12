/* Keep the existing quick-chat form, voice control and a local VRM in one overlay. */
(function (root) {
  'use strict';
  const barSelector = '[data-avatar-overlay-hit-region="notification-composer"][data-avatar-overlay-material-variant="quick-chat"]';
  function mount(config, size) {
    const bar = document.querySelector(barSelector);
    const group = bar?.closest('[data-quick-chat-presentation]') || bar?.closest('form');
    if (!group || document.querySelector('[data-testid="avatar-mascot-button"],[data-petgen-companion]'))
      throw Error('The mini bar must be visible without another mascot');
    const measure = document.querySelector('[data-avatar-overlay-size="mascot"]');
    const [baseWidth, baseHeight] = size || [192,208];
    let width, height;
    const button = document.createElement('div');
    button.dataset.petgenCompanion = '';
    button.dataset.avatarOverlayHitRegion = 'petgen-companion';
    button.style.cssText = 'position:fixed;pointer-events:auto;touch-action:none;user-select:none;cursor:grab;z-index:10000';
    button.setAttribute('aria-label','拖动桌宠和迷你栏');
    document.body.append(button);
    const saved = [group.style.getPropertyValue('translate'),group.style.getPropertyPriority('translate')];
    const abort = new AbortController();
    let offsetX=0, offsetY=0, gesture=null, changed=false;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const matches = () => button.isConnected && bar.isConnected && group.contains(bar) &&
      !document.querySelector('[data-testid="avatar-mascot-button"]');
    function align() {
      if (!matches()) return;
      const nextWidth = parseFloat(measure?.style.getPropertyValue('--codex-pet-width')) || baseWidth;
      if (width !== nextWidth) {
        width=nextWidth;
        height=Math.round(width*baseHeight/baseWidth);
        button.style.width=width+'px';
        button.style.height=height+'px';
      }
      const rect = bar.getBoundingClientRect();
      const anchorX = rect.left + rect.width/2 - offsetX;
      const anchorY = rect.top - offsetY;
      const left = Math.max(0, screen.availLeft - window.screenX);
      const top = Math.max(0, screen.availTop - window.screenY);
      const right = Math.min(innerWidth, screen.availLeft + screen.availWidth - window.screenX);
      const bottom = Math.min(innerHeight, screen.availTop + screen.availHeight - window.screenY);
      const half = Math.max(width/2, rect.width/2);
      const x = clamp(anchorX + offsetX, left+half+3, right-half-3);
      const y = clamp(anchorY + offsetY, top+height+2, bottom-rect.height-4);
      offsetX=x-anchorX;
      offsetY=y-anchorY;
      const move=offsetX+'px '+offsetY+'px';
      if (group.style.translate!==move) group.style.setProperty('translate',move,'important');
      const bx=x-width/2+'px', by=y-height+'px';
      if (button.style.left!==bx || button.style.top!==by) {
        button.style.left=bx;
        button.style.top=by;
        changed=true;
      }
    }
    align();
    if (config.placement) {
      const rect=bar.getBoundingClientRect();
      offsetX+=config.placement.x-(rect.left+rect.width/2);
      offsetY+=config.placement.y-rect.top;
      align();
    }
    const on=(el,type,fn)=>el.addEventListener(type,fn,{signal:abort.signal});
    on(button,'pointerdown',e=>{
      if (e.button!==0 || !e.isPrimary) return;
      e.preventDefault();
      button.setPointerCapture(e.pointerId);
      gesture={id:e.pointerId,x:e.clientX,y:e.clientY,dx:offsetX,dy:offsetY};
      button.style.cursor='grabbing';
    });
    on(button,'pointermove',e=>{
      if (gesture?.id!==e.pointerId) return;
      offsetX=gesture.dx+e.clientX-gesture.x;
      offsetY=gesture.dy+e.clientY-gesture.y;
      group.style.setProperty('translate',offsetX+'px '+offsetY+'px','important');
      align();
      button.dispatchEvent(new Event('petgenmove'));
    });
    on(button,'lostpointercapture',()=>{gesture=null;button.style.cursor='grab';});
    on(window,'resize',align);
    const resize=new ResizeObserver(align);
    resize.observe(bar);
    if (measure) resize.observe(measure);
    return {
      button, matches,
      assertCurrent(){if(!matches()) throw Error('The mini bar changed while loading the model');},
      placement(refresh) {
        align();
        if(changed){refresh();changed=false;}
        return {x:parseFloat(button.style.left)+width/2,y:parseFloat(button.style.top)+height};
      },
      restoreHost(){
        abort.abort();
        resize.disconnect();
        button.remove();
        if(saved[0])group.style.setProperty('translate',...saved);
        else group.style.removeProperty('translate');
      }
    };
  }
  root.PetMiniCompanion={mount};
})(globalThis);
