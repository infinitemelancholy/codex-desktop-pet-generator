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
    let position=config.placement;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const matches = () => button.isConnected && bar.isConnected && group.contains(bar) &&
      !document.querySelector('[data-testid="avatar-mascot-button"]');
    // The command/status tray is a sibling of quick chat. Keep its native
    // controls and placement transforms intact as rows come and go.
    let tray, prior, tx=0, ty=0;
    function restoreTray() {
      if (!tray) return;
      if (prior[0]) tray.style.setProperty('translate',...prior);
      else tray.style.removeProperty('translate');
      tray=null;
    }
    function followTray(x, y, barHeight, left, top, right, bottom) {
      const node=document.querySelector('[data-avatar-overlay-size="notification-tray"]');
      if (node!==tray) {
        restoreTray();
        if (!node) return;
        tray=node;
        prior=[tray.style.getPropertyValue('translate'),tray.style.getPropertyPriority('translate')];
        tx=ty=0;
      }
      if (!tray) return;
      const r=tray.getBoundingClientRect();
      if (!r.height) return;
      const below=y+barHeight+9, above=y-height-r.height-9;
      let dx=x-r.width/2, dy=below;
      if (below+r.height>bottom-5) {
        if (above>=top+5) dy=above;
        else {
          dx=x<(left+right)/2 ? x+width/2+9 : x-width/2-r.width-9;
          dy=y-r.height;
        }
      }
      const nextX=tx+clamp(dx,left+5,right-r.width-5)-r.left;
      const nextY=ty+clamp(dy,top+5,bottom-r.height-5)-r.top;
      if (Math.abs(nextX-tx)<.05 && Math.abs(nextY-ty)<.05) return;
      tx=nextX;
      ty=nextY;
      tray.style.setProperty('translate',tx+'px '+ty+'px','important');
    }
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
      const x = clamp(position?.x ?? anchorX, left+half+3, right-half-3);
      const y = clamp(position?.y ?? anchorY, top+height+2, bottom-rect.height-4);
      position={x,y};
      offsetX=x-anchorX;
      offsetY=y-anchorY;
      const move=offsetX+'px '+offsetY+'px';
      if (group.style.translate!==move) group.style.setProperty('translate',move,'important');
      followTray(x,y,rect.height,left,top,right,bottom);
      const bx=x-width/2+'px', by=y-height+'px';
      if (button.style.left!==bx || button.style.top!==by) {
        button.style.left=bx;
        button.style.top=by;
        changed=true;
      }
    }
    align();
    const on=(el,type,fn)=>el.addEventListener(type,fn,{signal:abort.signal});
    on(button,'pointerdown',e=>{
      if (e.button!==0 || !e.isPrimary) return;
      e.preventDefault();
      button.setPointerCapture(e.pointerId);
      gesture={id:e.pointerId,x:e.clientX,y:e.clientY,start:position};
      button.style.cursor='grabbing';
    });
    on(button,'pointermove',e=>{
      if (gesture?.id!==e.pointerId) return;
      position={x:gesture.start.x+e.clientX-gesture.x,y:gesture.start.y+e.clientY-gesture.y};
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
        restoreTray();
        button.remove();
        if(saved[0])group.style.setProperty('translate',...saved);
        else group.style.removeProperty('translate');
      }
    };
  }
  root.PetMiniCompanion={mount};
})(globalThis);
