/* Attach the shared player and menu to the user's selected native pet button. */
async function mountVrmPet(bindingConfig, options, size) {
  const binding = bindingConfig.miniBar ? PetMiniCompanion.mount(bindingConfig, size) :
    PetHostBinding.createHostBinding(bindingConfig);
  const stage = document.createElement('div');
  stage.dataset.petVrmStage = '';
  stage.style.cssText = 'position:absolute;inset:0;z-index:20;pointer-events:none;overflow:hidden';
  if (size && !bindingConfig.miniBar) {
    const [width, height] = size;
    binding.configureWindowEnvelope({
      sourceScale: 1, renderBounds: [0, 0, width, height], cssWidth: width, cssHeight: height
    }, size);
  }
  binding.button.append(stage);
  let player, picker, watchdog;
  let heartbeat = performance.now();
  const choices = [
    ...Object.entries(options.manifest.actions).map(([id, action]) => ({id:'action/'+id, label:action.label})),
    ...Object.entries(options.manifest.outfits).map(([id, outfit]) => ({id:'outfit/'+id, label:'换装 · '+(bindingConfig.labels?.[id] || outfit.label || id)})),
    {id:'stop',label:'停止动作'}
  ];
  function greet(event) {
    if (event.isPrimary && event.button === 0) player.react?.();
  }
  function dispose() {
    binding.button.removeEventListener('pointerdown', greet);
    clearInterval(watchdog);
    picker?.destroy();
    player?.dispose();
    stage.remove();
    binding.restoreWindowEnvelope?.();
    binding.restoreHost();
  }
  try {
    player = await PetVrmPlayer.mount(stage, options);
    binding.assertCurrent();
    binding.hideHost?.();
    binding.button.addEventListener('pointerdown', greet);
    picker = PetgenActionPicker.mount({
      anchor:binding.button, scope:binding.button, position:'overlay', actions:()=>choices,
      play: item => item==='stop' ? player.stop() : item.startsWith('outfit/') ? player.setOutfit(item.slice(7)) : player.play(item.slice(7))
    });
    const session = {
      dispose, player,
      pulse() {
        heartbeat = performance.now();
        const placement = binding.placement?.(picker.align);
        return {matches:binding.matches(),placement,...player.snapshot()};
      }
    };
    watchdog = setInterval(() => {
      if (performance.now() - heartbeat > 15000 || !binding.matches()) {
        dispose();
        if (window.__petVrmSession === session) delete window.__petVrmSession;
      }
    }, 1000);
    return session;
  } catch (error) {
    dispose();
    throw error;
  }
}
