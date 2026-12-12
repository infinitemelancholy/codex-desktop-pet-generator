/* On-demand playback within the companion's music picker. */
(function (root) {
  'use strict';
  const quickChat = '[data-avatar-overlay-hit-region="notification-composer"][data-avatar-overlay-material-variant="quick-chat"]';
  const normalize = text => text.trim().replace(/\s+/g, ' ').toLowerCase();
  function mount({anchor, scope, position='inline', actions, play}) {
    const doc = anchor.ownerDocument;
    const win = doc.defaultView;
    const overlay = position === 'overlay';
    const abort = new win.AbortController();
    const listen = (node, name, fn, capture=false) => node.addEventListener(name, fn, {capture, signal:abort.signal});
    const host = doc.createElement('div');
    host.dataset.petgenActionPicker = '';
    host.style.cssText = overlay ? 'position:fixed;z-index:2147483000;pointer-events:auto' : 'position:relative;display:inline-flex';
    (overlay ? doc.body : anchor).append(host);
    const box = host.attachShadow({mode:'open'});
    box.innerHTML = `<style>
      :host{font:13px/1.4 system-ui,sans-serif;color:#151515}
      *{box-sizing:border-box}button,input{font:inherit}button{border:0;cursor:pointer;color:inherit}
      #open{display:grid;place-items:center;border-radius:20px;background:#fff;border:1px solid #00000012;
        color:#101010;width:36px;height:36px;box-shadow:0 3px 13px #0002;line-height:1;font-size:19px}
      #open:hover,#open[aria-expanded=true]{background:#ededed}button:focus-visible,input:focus-visible{outline:2px solid #9ec8ff;outline-offset:1px}
      #panel{position:fixed;width:min(208px,calc(100vw - 8px));z-index:2147483001;border:1px solid #0002;
        border-radius:13px;background:#fff;padding:9px;box-shadow:0 6px 22px #0002;color:#141414}
      input{width:100%;border:1px solid #ddd;color:inherit;background:#f7f7f7;border-radius:7px;padding:6px 8px}
      #items{max-height:min(194px,var(--item-space,194px));overflow:auto;margin-top:4px}#items button{display:flex;gap:8px;align-items:center;width:100%;
        text-align:left;background:transparent;padding:6px 7px;border-radius:6px}#items button:hover{background:#f0f0f0}
      small{margin-left:auto;color:#575757}#feedback{font-size:11px;color:#555;margin:3px 5px 0}
      [hidden]{display:none!important}
    </style><button id="open" type="button" aria-label="动作点播" title="动作点播" aria-expanded="false" aria-controls="panel">♫</button>
    <section id="panel" role="region" aria-label="动作点播" hidden><input id="query" type="text" autocomplete="off"
      aria-label="动作或舞蹈名称" placeholder="输入动作或舞蹈名称"><div id="items"></div><div id="feedback" role="status"></div></section>`;
    const trigger=box.querySelector('#open'), panel=box.querySelector('#panel'), input=box.querySelector('#query');
    const list=box.querySelector('#items'), status=box.querySelector('#feedback');
    const popup=doc.createElement('div');
    popup.dataset.petgenActionPopup='';
    popup.style.cssText='position:fixed;z-index:2147483001;pointer-events:auto';
    popup.hidden=true;
    const popupBox=popup.attachShadow({mode:'open'});
    popupBox.append(box.querySelector('style').cloneNode(true),panel);
    panel.style.position='static';
    (overlay ? doc.body : anchor).append(popup);
    if(overlay){
      host.dataset.avatarOverlayHitRegion='petgen-action-picker';
      popup.dataset.avatarOverlayHitRegion='petgen-action-list';
    }
    let lastId=null, serial=0, composing=false, layoutFrame=0, keyboardOwned=false;
    function keyboard(interactive, restoreFocus) {
      if(!overlay || !win.electronBridge?.sendMessageFromView || keyboardOwned===interactive)return;
      keyboardOwned=interactive;
      win.electronBridge.sendMessageFromView({type:'avatar-overlay-keyboard-interaction-changed',
        isInteractive:interactive,restorePreviousFocus:restoreFocus});
    }
    function align() {
      const bound = (overlay && doc.querySelector(quickChat) || anchor).getBoundingClientRect();
      const clamp = (x,size,max) => Math.max(4,Math.min(x,max-size-4));
      if (overlay) {
        const left = bound.right+44<=win.innerWidth ? bound.right+5 : bound.left-41;
        host.style.left = clamp(left,36,win.innerWidth)+'px';
        host.style.top = clamp(bound.top+(bound.height-36)/2,36,win.innerHeight)+'px';
      }
      if (!panel.hidden) {
        const point=trigger.getBoundingClientRect(), width=panel.offsetWidth;
        let height=Math.ceil(panel.getBoundingClientRect().height);
        let x=clamp(point.right-width,width,win.innerWidth);
        let y;
        if (overlay) {
          const tray=doc.querySelector('[data-avatar-overlay-size="notification-tray"]');
          const avoid=[anchor.getBoundingClientRect(),bound,point];
          if (tray?.offsetHeight) avoid.push(tray.getBoundingClientRect());
          const leftEdge=Math.min(...avoid.map(r=>r.left)), rightEdge=Math.max(...avoid.map(r=>r.right));
          const topEdge=Math.min(...avoid.map(r=>r.top)), bottomEdge=Math.max(...avoid.map(r=>r.bottom));
          // In a narrow window keep search and feedback visible and scroll the actions.
          const narrow=Math.max(leftEdge,win.innerWidth-rightEdge)<width+10;
          const room=Math.max(topEdge,win.innerHeight-bottomEdge)-10;
          const fixed=height-list.getBoundingClientRect().height;
          const limit=narrow && room>=fixed+24 ? Math.floor(room-fixed)+'px' : '';
          if (list.style.getPropertyValue('--item-space')!==limit) {
            list.style.setProperty('--item-space',limit);
            height=Math.ceil(panel.getBoundingClientRect().height);
          }
          // Prefer a free side, then minimize overlap with the pet and native controls.
          const options=[
            [rightEdge+6,point.bottom-height], [leftEdge-width-6,point.bottom-height],
            [x,bottomEdge+6], [x,topEdge-height-6],
          ];
          let best=Infinity;
          for (const [left,top] of options) {
            const a=clamp(left,width,win.innerWidth), b=clamp(top,height,win.innerHeight);
            const overlap=avoid.reduce((sum,r)=>sum+
              Math.max(0,Math.min(a+width,r.right)-Math.max(a,r.left))*
              Math.max(0,Math.min(b+height,r.bottom)-Math.max(b,r.top)),0);
            if (overlap<best) { x=a; y=b; best=overlap; }
            if (!best) break;
          }
        } else {
          const below=point.bottom+4;
          y=clamp(below+height<=win.innerHeight ? below : point.top-height-4,height,win.innerHeight);
        }
        popup.style.left=x+'px';
        popup.style.top=y+'px';
      }
    }
    function scheduleAlign() {
      if (!layoutFrame) layoutFrame=win.requestAnimationFrame(()=>{layoutFrame=0;align();});
    }
    function choices() {return actions().filter(item=>item.id!=='idle');}
    function draw() {
      list.replaceChildren();
      const q=normalize(input.value);
      for (const item of choices().filter(item=>normalize(item.label).includes(q))) {
        const button=doc.createElement('button');
        button.type='button';
        button.textContent=item.label;
        if(item.preview){const tag=doc.createElement('small');tag.textContent='预览';button.append(tag);}
        button.onclick=()=>{select(item);input.focus();};
        list.append(button);
      }
      status.textContent=list.childElementCount ? 'Enter 切换下一项' : (q?'未找到这个动作':'当前服装还没有点播动作');
      align();
    }
    function open() {
      input.value='';popup.hidden=panel.hidden=false;trigger.setAttribute('aria-expanded','true');draw();
      keyboard(true,false);input.focus();
    }
    function close(restoreFocus=true) {
      if(popupBox.contains(popupBox.activeElement))popupBox.activeElement?.blur();
      popup.hidden=panel.hidden=true;trigger.setAttribute('aria-expanded','false');
      keyboard(false,restoreFocus);
    }
    function select(item) {
      const ticket=++serial;
      lastId=item.id;
      input.value='';
      if(!panel.hidden)draw();
      status.textContent=item.label;
      Promise.resolve().then(()=>play(item.id)).catch(error=>{
        if(ticket!==serial||abort.signal.aborted)return;
        popup.hidden=panel.hidden=false;trigger.setAttribute('aria-expanded','true');draw();
        status.textContent='播放失败 · '+(error?.message||item.label);align();
      });
    }
    function match(query) {
      const catalog=choices();
      if(!catalog.length)return null;
      const q=normalize(query);
      if(!q)return catalog[(catalog.findIndex(item=>item.id===lastId)+1)%catalog.length];
      return catalog.find(item=>normalize(item.label)===q || normalize(item.id)===q);
    }
    listen(trigger,'click',()=>panel.hidden?open():close());
    listen(input,'input',draw);
    listen(win,'compositionstart',()=>{composing=true;},true);
    listen(win,'compositionend',()=>{composing=false;},true);
    listen(win,'blur',()=>{composing=false;});
    listen(win,'keydown',event=>{
      if(event.isComposing||composing||event.keyCode===229||event.altKey||event.ctrlKey||event.metaKey||event.shiftKey)return;
      const node=event.composedPath()[0];
      if(event.key==='Escape' && !panel.hidden && (popupBox.contains(node)||box.contains(node))){
        event.preventDefault();event.stopImmediatePropagation();close();trigger.focus();return;
      }
      if(event.key!=='Enter')return;
      if (node.closest?.(quickChat)) return;
      const fromScope=scope && (node===scope || (scope.contains(node) && !node.closest?.('input,textarea,button,[contenteditable="true"]')));
      if(node!==input&&!fromScope)return;
      const item=match(node===input?input.value:'');
      if(!item) {
        if(node===input){event.preventDefault();status.textContent='未找到这个动作';}
        return;
      }
      event.preventDefault();event.stopImmediatePropagation();
      if(event.repeat)return;
      select(item);
    },true);
    listen(win,'pointerdown',event=>{
      const path=event.composedPath();
      if(!panel.hidden && !path.includes(host) && !path.includes(popup))
        close(!path.some(el=>el.closest?.(quickChat)));
    },true);
    listen(anchor,'petgenmove',align);
    listen(win,'resize',scheduleAlign);
    listen(win,'scroll',scheduleAlign,true);
    listen(win,'message',event=>{
      if(event.data?.type==='avatar-overlay-layout-changed')scheduleAlign();
      if(event.data?.type==='avatar-overlay-keyboard-interaction-ready'&&keyboardOwned&&!panel.hidden)input.focus();
    });
    const resize=new win.ResizeObserver(scheduleAlign);
    resize.observe(anchor);
    align();
    return {open,align,refresh(){if(!panel.hidden)draw();else align();},destroy(){
      ++serial;close();abort.abort();resize.disconnect();win.cancelAnimationFrame(layoutFrame);host.remove();popup.remove();
    }};
  }
  root.PetgenActionPicker={mount};
})(globalThis);
