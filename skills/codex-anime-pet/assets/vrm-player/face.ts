import { Mesh, ShaderMaterial, SRGBColorSpace, Texture, Vector2, Vector3, Vector4 } from 'three'
import type { VRM } from '@pixiv/three-vrm'

// Draw in the skinned front material's coordinates. The original face, hair,
// hands and lighting still go through the same depth and shading passes.
const faceShader = /* glsl */ `
uniform vec4 petEyes;
uniform vec2 petMouth;
uniform vec3 petRadii;
uniform vec4 petMood; // smile, joy, surprise, eyelid
uniform vec2 petGaze;
uniform bool petCompact;

float softEdge(float distanceToEdge, float aa) {
  return 1.0-smoothstep(-aa, aa, distanceToEdge);
}

vec3 petExpression(vec3 base, vec2 tex) {
  vec2 size = vec2(textureSize(map, 0));
  vec2 pos = tex*size;
  vec2 horizontal = normalize(petEyes.zw-petEyes.xy);
  mat2 axis = mat2(horizontal.x, -horizontal.y, horizontal.y, horizontal.x);
  vec2 eye = distance(pos, petEyes.xy) < distance(pos, petEyes.zw) ? petEyes.xy : petEyes.zw;
  vec2 p = (axis*(pos-eye))/petRadii.xy;
  vec2 m = axis*(pos-petMouth)/petRadii.x;
  float aa = clamp(0.60*fwidth(p.y), 0.018, 0.16);
  float smile = petMood.x, joy = petMood.y, surprise = petMood.z, shut = petMood.w;
  vec3 ink = vec3(.053,.016,.024);
  vec3 skin = texture2D(map,(petMouth+vec2(0.,-.48*petRadii.y))/size).rgb;
  if (petCompact) {
    float outward = sign(eye.x-petMouth.x);
    float inner = eye.x-outward*1.27*petRadii.x;
    skin = texture2D(map,vec2(inner,pos.y)/size).rgb*(.954-.05*outward*p.x);
  }
  float flush = (smile*.29+joy*.20+surprise*.14)*(petCompact?.40:1.);
  float blush = length((p-vec2(sign(eye.x-petMouth.x)*.15,1.22))*vec2(.94,1.75));
  base = mix(base, vec3(1.,.25,.26), flush*(1.-smoothstep(.0,1.05,blush)));
  if (length(p)<1.55) {
    // Small saccades stay within the iris. Keep the existing catchlights.
    float iris = 1.-smoothstep(.28,.76,length(p));
    vec2 local = (pos-eye)*(1.-surprise*.115*iris)-petGaze*iris*petRadii.xy;
    base = mix(base, texture2D(map, (eye+local)/size).rgb, iris);
    float arc = mix(.22-.29*p.x*p.x, -.21+.64*p.x*p.x, joy);
    float lid = mix(-1.22,arc,shut);
    float lower = mix(1.18,arc,shut);
    float mask = 1.-smoothstep(.96,1.29,length(p*vec2(.94,1.)));
    float covered = max(softEdge(p.y-lid,aa),softEdge(lower-p.y,aa));
    vec3 shade = skin*(1.-.046*smoothstep(-1.,.0,p.y));
    base = mix(base, shade, mask*covered*smoothstep(.0,.26,shut));
    float width = max(.023,.108-.096*p.x*p.x);
    float lash = softEdge(abs(p.y-lid)-width,aa)*softEdge(abs(p.x)-.88,aa);
    if (!petCompact) {
      float outer = sign(eye.x-petMouth.x)*p.x;
      float wing = softEdge(abs(p.y-lid+.075)-.043,aa)*softEdge(abs(outer-.76)-.087,aa);
      lash = max(lash,wing);
      float brow = softEdge(abs(p.y+.86+.14*surprise-.32*p.x*p.x)-.042,aa)*
                   softEdge(abs(p.x)-.47,aa);
      base = mix(base,ink,.39*brow*shut);
    }
    base = mix(base,ink,lash*smoothstep(.15,.50,shut));
    float gleam = softEdge(length(p-vec2(-.14,-.16))-.125,aa);
    base = mix(base,vec3(1.),gleam*(1.-shut)*max(.58*smile,surprise));
  }

  float mood = max(smile,surprise);
  if (mood>.001 && length(m)<max(1.65,petRadii.z/petRadii.x+.36)) {
    float rest = petRadii.z/petRadii.x;
    float halfWidth = mix(rest,max(.58,rest*.83),smile);
    halfWidth = mix(halfWidth, max(.20,rest*.28), surprise);
    float x = m.x / halfWidth;
    float curve = max(0.,1.-x*x);
    float gap = (.06*smile+.52*joy+.46*surprise)*mix(1.,.74,smoothstep(.85,1.4,rest));
    float lip = mix((curve-.73)*.19*smile, .05, surprise);
    float mid = lip+gap*.35*curve*(1.-surprise);
    float thickness = .041+gap*.57*mix(pow(curve,.79),sqrt(curve),surprise);
    float edge = max(abs(m.y-mid)-thickness,abs(m.x)-halfWidth);
    vec3 mouthSkin = texture2D(map,(petMouth+vec2(0.,.33*petRadii.y))/size).rgb;
    float sourceLip = -.13*min(1.,pow(abs(m.x)/rest,2.));
    float clean = softEdge(abs(m.x)-max(.42,rest+.04),aa*1.8)*
                  softEdge(abs(m.y-sourceLip)-.15,aa*2.);
    if (petCompact) {
      clean = softEdge(abs(m.x)-rest,aa*3.)*softEdge(abs(m.y-sourceLip)-.22,aa*3.);
      mouthSkin = mix(texture2D(map,vec2(pos.x,petMouth.y-.47*petRadii.y)/size).rgb,
                      texture2D(map,vec2(pos.x,petMouth.y+.39*petRadii.y)/size).rgb,
                      smoothstep(-.26,.2,m.y));
    } else if (rest>1.) {
      clean *= smoothstep(.2,.85,joy+surprise);
      clean *= softEdge(abs(m.x)-rest*.91,.13);
    }
    vec3 colour = mix(base,mouthSkin,clean);
    vec3 interior = mix(vec3(.22,.026,.043),vec3(.98,.26,.27),
                       softEdge(length((m-vec2(.0,mid+gap*.65))*vec2(.69,1.))-gap*.44,aa));
    vec3 lips = mix(ink,interior,softEdge(edge+.075,aa)*smoothstep(.09,.36,gap));
    colour = mix(colour,lips,softEdge(edge,aa*.76));
    base = mix(base,colour,smoothstep(.0,.53,mood));
  }
  return base;
}
`

// A 3 x 2 sheet is registered against the original open eyes and mouth.
// The base map keeps its iris detail, hairline, silhouette and lighting.
const portraitShader = /* glsl */ `
uniform sampler2D petPaint;
uniform vec4 petMood;
uniform vec2 petTile;
uniform vec4 petEyes;
uniform vec2 petMouth;
uniform vec3 petRadii;
uniform vec2 petGaze;

vec3 facePaint(vec2 at) {
  return texture2D(petPaint,(petTile+clamp(at,.002,.998))/vec2(3.,2.)).rgb;
}

vec3 petExpression(vec3 base, vec2 uv) {
  vec2 size = vec2(textureSize(map,0));
  vec2 pos = uv * size;
  vec2 center = (petEyes.xy+petEyes.zw)*.5;
  vec2 h = normalize(petEyes.zw-petEyes.xy);
  mat2 axis = mat2(h.x,-h.y,h.y,h.x);
  vec2 eye = dot(pos-center,h)<0. ? petEyes.xy : petEyes.zw;
  vec2 local = (axis*(pos-eye))/petRadii.xy;
  float iris = 1.-smoothstep(.23,.70,length(local));
  base = mix(base,texture2D(map,uv-petGaze*iris*petRadii.xy/size).rgb,iris);
  float shut = petMood.w;
  if (shut>.001 && length(local)<1.68) {
    // Slide the painted lashes over a stationary iris. The upper lid
    // travels farther, while the lower lid rises with the cheek.
    float happy = smoothstep(.38,.92,petMood.y);
    float x = local.x;
    float x2 = min(1.,x*x);
    float openTop = -.81+.54*x2;
    float meeting = mix(.27-.19*x2,-.09+.34*x2,happy);
    float top = mix(openTop,meeting,shut);
    float bottom = mix(1.07-.39*x2,meeting,shut);
    float cover = max(smoothstep(-.16,.03,top-local.y),
                      smoothstep(-.06,.12,local.y-bottom));
    float mask = 1.-smoothstep(1.02,1.32,length(local*vec2(.90,1.)));
    float dx = dot(eye-center,h)<0. ? -1. : 1.;
    float tileX = .52+dx*.221+x*.133;
    float travel = local.y-top;
    vec2 at = vec2(tileX,.648-.011*dx+(travel+meeting)*.112);
    // Sample only skin and the lash line. Bangs and the jaw stay on the base mesh.
    at.y = clamp(at.y,.562,.735);
    vec3 relaxed = texture2D(petPaint,(vec2(0.,1.)+at)/vec2(3.,2.)).rgb;
    vec3 smiling = texture2D(petPaint,(vec2(1.,1.)+at)/vec2(3.,2.)).rgb;
    vec3 lid = mix(relaxed,smiling,happy);
    float opacity = max(cover,smoothstep(.84,.99,shut));
    base = mix(base,lid,mask*opacity*smoothstep(.0,.18,shut));
  }
  float blush = 1.-smoothstep(.05,1.,length((local-vec2(.0,1.22))*vec2(.96,1.83)));
  base = mix(base,vec3(1.,.39,.39),blush*(.085*petMood.x+.10*petMood.y));
  vec2 m = axis*(pos-petMouth)/petRadii.x;
  vec2 at = vec2(.52,.802)+m*vec2(.12,.105);
  float region = 1.-smoothstep(.55,.95,length(m*vec2(1.,1.57)));
  if (region>0.) {
    vec3 lip = facePaint(at);
    // Retain thin rose lip lines after the desktop compositor downsamples.
    float red = max(0.,lip.r-lip.g-.17);
    lip *= 1.-min(.45,red*1.8);
    base = mix(base,lip,region);
  }
  return base;
}
`

function pulse(time: number, start: number, end: number, fade: number): number {
  const t = Math.min(1, Math.max(0, Math.min(time - start, end - time) / fade))
  return t * t * (3 - 2 * t)
}

export function blinkAt(time: number): number {
  const t = time % 19.4
  return Math.max(pulse(t, 1.77, 2.02, .099), pulse(t, 5.93, 6.18, .108),
    pulse(t, 6.26, 6.47, .095), pulse(t, 10.05, 10.36, .13),
    pulse(t, 13.29, 13.5, .094), pulse(t, 17.68, 17.99, .13))
}

export async function bindFace(vrm: VRM, points: number[], paint?: ArrayBuffer) {
  const tile = new Vector2()
  const portrait = paint && new Texture(await createImageBitmap(new Blob([paint], { type: 'image/png' })))
  if (portrait) {
    portrait.colorSpace = SRGBColorSpace
    portrait.flipY = false
    portrait.needsUpdate = true
  }
  const mood = new Vector4(0, 0, 0, 0)
  const gaze = new Vector2()
  let attached = false
  vrm.scene.traverse(object => {
    if (!(object instanceof Mesh)) return
    for (const mat of [object.material].flat()) {
      if (!(mat instanceof ShaderMaterial) || !['head front', 'body front'].includes(mat.name)) continue
      const compact = mat.name === 'body front'
      const key = mat.customProgramCacheKey.bind(mat)
      mat.customProgramCacheKey = () => key() + (portrait ? ':pet-portrait' : ':pet-face')
      const original = mat.onBeforeCompile.bind(mat)
      mat.onBeforeCompile = (shader, renderer) => {
        original(shader, renderer)
        Object.assign(shader.uniforms, {
          petEyes: { value: new Vector4().fromArray(points) },
          petMouth: { value: new Vector2().fromArray(points, 4) },
          petRadii: { value: new Vector3().fromArray(points, 6) },
          petTile: { value: tile }, petPaint: { value: portrait },
          petMood: { value: mood }, petGaze: { value: gaze }, petCompact: { value: compact },
        })
        // The generator uses the same texture for lit and shaded MToon paint.
        shader.fragmentShader = shader.fragmentShader
          .replace('void main()', (portrait ? portraitShader : faceShader) + '\nvoid main()')
          .replace('vec4 sampledDiffuseColor = texture2D( map, mapUv );',
                   '$&\n    sampledDiffuseColor.rgb = petExpression(sampledDiffuseColor.rgb, mapUv);')
          .replace('texture2D( shadeMultiplyTexture, shadeMultiplyTextureUv ).rgb;', 'sampledDiffuseColor.rgb;')
      }
      attached = true
    }
  })
  if (!attached) throw new Error('No generated front face material for these landmarks')
  function update(time: number, dancing: boolean, touch: number) {
    const t = time % 13
    const reaction = pulse(touch, 0, 2.1, .26)
    const smile = Math.max(reaction, pulse(t, .55, 4.72, .82) + pulse(t, 8.1, 11.65, .8))
    const joy = Math.max(pulse(touch, .12, 1.72, .33), pulse(t, 2, 4.1, .48) + .63 * pulse(t, 9.28, 10.72, .45))
    const surprise = dancing ? 0 : pulse(t, 5.52, 6.82, .36) * (1 - reaction)
    const shut = Math.max(pulse(touch, .32, .95, .16), dancing ? 0 : pulse(t, 3.16, 3.61, .15),
      blinkAt(time) * (1 - surprise))
    gaze.set(.12 * (pulse(t, .24, 1.9, .19) - pulse(t, 5.03, 6.89, .17)),
      .069 * (pulse(t, 7.25, 8.9, .24) - surprise))
    mood.set(smile, joy, surprise, shut)
    if (portrait) {
      const frame = surprise > .52 ? 5 : joy > .46 ? 2 : smile > .3 ? 1 : 0
      tile.set(frame % 3, Math.floor(frame / 3))
    }
  }
  return { update, dispose() {
    portrait?.dispose()
    portrait?.image.close()
  } }
}
