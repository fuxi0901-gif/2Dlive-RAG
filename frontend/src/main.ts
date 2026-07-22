/**
 * 樱落 · 数字人舞台 Stage - 前端主程序
 * 全屏 Live2D 数字人 + 3D 粒子流场背景 + 浮动玻璃面板
 *
 * 设计哲学：
 *  - Live2D 永远居中可见，面板浮动围绕
 *  - 3000 粒子沿螺旋曲线流动（粉紫渐变 + Bloom 发光）
 *  - GSAP 面板切换动画（同时只允许一个展开）
 *  - 玻璃拟态 + 粒子流场 = 沉浸式舞台
 *
 * 功能：
 *  1. 3D 粒子流场背景（螺旋分布 + 流动动画 + Bloom + Vignette + Grain）
 *  2. 全屏 Live2D 模型 + MotionSync 口型同步
 *  3. 实时语音对话（Web Speech API STT → LLM → TTS → 播放）
 *  4. 企业 RAG 知识问答（流式 + 引用溯源）
 *  5. 多格式文档管理（上传/列表/切片预览/SHA256 去重）
 *  6. 检索测试（基础/增强 + 语音播报）
 */

// ============================================
// 导入
// ============================================
import './style.css'
import * as THREE from 'three'
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js'
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js'
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js'
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js'
import gsap from 'gsap'
import Lenis from 'lenis'
import * as PIXI from 'pixi.js'
import { Live2DModel } from 'pixi-live2d-display/cubism4'
import type { MotionSync } from 'live2d-motionsync'
import type { MotionSync as MotionSyncStream } from 'live2d-motionsync/stream'

// 暴露 PIXI 到 window（live2d-motionsync 依赖 window.PIXI.Ticker）
;(window as any).PIXI = PIXI

// 注册 Live2D Ticker（让模型动起来）
Live2DModel.registerTicker(PIXI.Ticker)

// ============================================
// 配置
// ============================================
const LIVE2D_MODEL_PATH = '/models/hiyori/Hiyori.model3.json'

// ============================================
// 全局状态 — Live2D
// ============================================
let app: PIXI.Application
let model: Live2DModel
let modelOriginalWidth = 0
let modelOriginalHeight = 0
let motionSync: MotionSync | MotionSyncStream | null = null
let mediaStream: MediaStream | null = null
let isLipSyncActive = false

// TTS 状态
let ttsAudio: HTMLAudioElement | null = null
let isTTSPlaying = false
let autoTTS = true

// 实时语音对话状态
let recognition: any = null
let isVoiceChatActive = false

// 检索模式：basic = 基础检索，enhanced = 增强检索（查询改写+重排）
let searchMode: 'basic' | 'enhanced' = 'enhanced'

// 切片预览状态
let chunksPreviewState = {
  docId: '',
  page: 1,
  limit: 20,
  total: 0,
}

// 动效偏好（检测 prefers-reduced-motion）
const prefersReducedMotion =
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches

// 面板状态（当前展开的面板名称，null 表示全部折叠）
let activePanel: string | null = null

// ============================================
// 全局状态 — Three.js 3D 粒子流场
// ============================================
let renderer: THREE.WebGLRenderer
let scene: THREE.Scene
let camera: THREE.OrthographicCamera
let composer: EffectComposer
let grainPass: ShaderPass
let clock: THREE.Clock
let running = true
let rafId = 0

// 移动端检测
const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent)
const pixelRatioCap = isMobile ? 1.5 : 2

// lerp state 容器 — 所有值通过阻尼因子平滑过渡
interface LerpState {
  current: number
  target: number
  ease: number
}

const state: Record<string, LerpState> = {
  cameraY: { current: 0.5, target: 0.5, ease: 0.06 },
  cameraZ: { current: 24, target: 14, ease: 0.05 },  // intro: 从远处 zoom in
  mouseX:  { current: 0, target: 0, ease: 0.12 },
  mouseY:  { current: 0, target: 0, ease: 0.12 },
}

function damp(s: LerpState, dt: number) {
  const f = 1 - Math.pow(1 - s.ease, dt * 60)
  s.current += (s.target - s.current) * f
}

// ============================================
// SVG 图标助手（引用 HTML 中定义的 sprite）
// ============================================
function icon(name: string, cls: string = 'icon'): string {
  return `<svg class="${cls}"><use href="#i-${name}"/></svg>`
}

// ============================================
// 0. WebGL 检测
// ============================================
function detectWebGL(): boolean {
  try {
    const c = document.createElement('canvas')
    const gl = c.getContext('webgl2') || c.getContext('webgl')
    if (!gl) return false
    const dbg = gl.getExtension('WEBGL_debug_renderer_info')
    const r = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : ''
    return !/SwiftShader|Software|llvmpipe/i.test(r)
  } catch {
    return false
  }
}

// ============================================
// 1. 3D 梦幻极光星云风景背景（全屏 Shader）
// ============================================

// 极光星云 Shader — 绘制极光光带 + 远山剪影 + 星空 + 流动云雾
const auroraVertexShader = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`

const auroraFragmentShader = `
  uniform float uTime;
  uniform vec2 uResolution;
  uniform vec2 uMouse;
  varying vec2 vUv;

  // ---- noise utilities ----
  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
  }
  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
  }
  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 5; i++) {
      v += a * noise(p);
      p *= 2.0;
      a *= 0.5;
    }
    return v;
  }

  // ---- aurora band ----
  float auroraBand(float y, float t, float offset, float freq) {
    float wave = sin(y * freq + t * 0.3 + offset) * 0.5 + 0.5;
    wave *= sin(y * freq * 2.3 + t * 0.5 + offset * 1.7) * 0.3 + 0.7;
    return wave;
  }

  vec3 auroraColor(float height) {
    // 从底部粉红到顶部紫色再到青绿
    vec3 c1 = vec3(1.0, 0.42, 0.62);   // 粉红
    vec3 c2 = vec3(0.65, 0.55, 0.98);  // 紫
    vec3 c3 = vec3(0.3, 0.8, 0.7);     // 青绿
    vec3 col = mix(c1, c2, smoothstep(0.0, 0.5, height));
    col = mix(col, c3, smoothstep(0.5, 1.0, height));
    return col;
  }

  void main() {
    vec2 uv = vUv;
    vec2 p = uv;
    // aspect correction
    p.x *= uResolution.x / uResolution.y;

    float t = uTime * 0.15;

    // ---- sky gradient (deep purple to black) ----
    vec3 skyBot = vec3(0.08, 0.03, 0.12);
    vec3 skyTop = vec3(0.02, 0.01, 0.05);
    vec3 col = mix(skyBot, skyTop, smoothstep(0.0, 0.7, uv.y));

    // ---- stars ----
    float starField = hash(floor(p * 200.0));
    float stars = step(0.992, starField) * (0.5 + 0.5 * sin(uTime * 2.0 + starField * 100.0));
    col += vec3(stars) * smoothstep(0.3, 1.0, uv.y);

    // medium stars
    float starField2 = hash(floor(p * 80.0) + 17.3);
    float stars2 = step(0.985, starField2) * 0.6;
    col += vec3(stars2) * smoothstep(0.2, 1.0, uv.y);

    // ---- aurora layers ----
    float auroraStrength = 0.0;
    vec3 auroraCol = vec3(0.0);

    // Layer 1: main aurora band (upper sky)
    float bandY1 = 0.45 + 0.15 * sin(t + p.x * 2.0);
    float dist1 = abs(uv.y - bandY1);
    float band1 = exp(-dist1 * dist1 * 40.0);
    float wave1 = auroraBand(p.x * 3.0, t, 0.0, 1.5);
    float mask1 = band1 * wave1 * fbm(p * 3.0 + t * 0.5);
    auroraCol += auroraColor(0.6) * mask1 * 1.5;
    auroraStrength += mask1;

    // Layer 2: secondary aurora (shifted)
    float bandY2 = 0.55 + 0.12 * sin(t * 1.3 + p.x * 1.5 + 2.0);
    float dist2 = abs(uv.y - bandY2);
    float band2 = exp(-dist2 * dist2 * 55.0);
    float wave2 = auroraBand(p.x * 4.0, t * 1.2, 1.5, 2.0);
    float mask2 = band2 * wave2 * fbm(p * 4.0 + t * 0.7 + 10.0);
    auroraCol += auroraColor(0.8) * mask2 * 1.2;
    auroraStrength += mask2;

    // Layer 3: lower glow
    float bandY3 = 0.35 + 0.1 * sin(t * 0.8 + p.x * 2.5 + 4.0);
    float dist3 = abs(uv.y - bandY3);
    float band3 = exp(-dist3 * dist3 * 30.0);
    float wave3 = auroraBand(p.x * 2.5, t * 0.9, 3.0, 1.2);
    float mask3 = band3 * wave3 * fbm(p * 2.5 + t * 0.4 + 20.0);
    auroraCol += auroraColor(0.2) * mask3 * 1.0;
    auroraStrength += mask3;

    col += auroraCol * 0.8;

    // ---- distant mountains silhouette ----
    float mountainNoise = fbm(p * vec2(3.0, 8.0) + vec2(t * 0.05, 0.0));
    float mountainH = 0.18 + mountainNoise * 0.1;
    float mountainMask = smoothstep(mountainH, mountainH + 0.02, 1.0 - uv.y);
    vec3 mountainCol = vec3(0.03, 0.015, 0.04);
    col = mix(col, mountainCol, mountainMask);

    // second mountain layer (closer, darker)
    float mountain2Noise = fbm(p * vec2(2.0, 6.0) + vec2(t * 0.03 + 100.0, 0.0));
    float mountain2H = 0.12 + mountain2Noise * 0.08;
    float mountain2Mask = smoothstep(mountain2H, mountain2H + 0.02, 1.0 - uv.y);
    col = mix(col, vec3(0.01, 0.005, 0.02), mountain2Mask);

    // ---- ground reflection glow ----
    float groundGlow = exp(-pow((1.0 - uv.y) * 3.0, 2.0));
    col += auroraColor(0.3) * groundGlow * auroraStrength * 0.15;

    // ---- drifting clouds ----
    float clouds = fbm(p * 2.0 + vec2(t * 0.2, 0.0));
    clouds = smoothstep(0.45, 0.7, clouds) * smoothstep(0.2, 0.5, uv.y) * 0.15;
    col = mix(col, vec3(0.15, 0.1, 0.2), clouds);

    // ---- mouse parallax glow ----
    float mouseGlow = exp(-length((uv - uMouse) * vec2(1.0, 1.5)) * 2.0) * 0.08;
    col += vec3(1.0, 0.42, 0.62) * mouseGlow;

    // ---- vignette ----
    float vig = 1.0 - length(uv - 0.5) * 0.8;
    col *= clamp(vig, 0.3, 1.0);

    gl_FragColor = vec4(col, 1.0);
  }
`

function init3DBackground() {
  if (!detectWebGL()) {
    document.body.classList.add('no-webgl')
    return
  }

  const canvas = document.getElementById('webgl-canvas') as HTMLCanvasElement
  if (!canvas) return

  // ── renderer ──
  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: false,
    powerPreference: 'high-performance',
    stencil: false,
    depth: false,
  })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, pixelRatioCap))
  renderer.setSize(window.innerWidth, window.innerHeight)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.1

  // ── scene & camera (orthographic for fullscreen quad) ──
  scene = new THREE.Scene()
  camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)

  // ── fullscreen shader quad ──
  const geom = new THREE.PlaneGeometry(2, 2)
  const auroraUniforms = {
    uTime: { value: 0 },
    uResolution: { value: new THREE.Vector2(window.innerWidth, window.innerHeight) },
    uMouse: { value: new THREE.Vector2(0.5, 0.5) },
  }
  const auroraMat = new THREE.ShaderMaterial({
    vertexShader: auroraVertexShader,
    fragmentShader: auroraFragmentShader,
    uniforms: auroraUniforms,
    depthTest: false,
    depthWrite: false,
  })
  const quad = new THREE.Mesh(geom, auroraMat)
  scene.add(quad)

  // ── post-processing ──
  composer = new EffectComposer(renderer)
  composer.setPixelRatio(Math.min(window.devicePixelRatio, pixelRatioCap))
  composer.setSize(window.innerWidth, window.innerHeight)

  composer.addPass(new RenderPass(scene, camera))

  // UnrealBloom — 让极光发光
  const bloomPass = new UnrealBloomPass(
    new THREE.Vector2(window.innerWidth, window.innerHeight),
    0.45,  // strength
    0.6,   // radius
    0.6,   // threshold
  )
  composer.addPass(bloomPass)

  // OutputPass
  composer.addPass(new OutputPass())

  // Film Grain
  grainPass = new ShaderPass({
    uniforms: {
      tDiffuse: { value: null },
      uTime: { value: 0 },
      uIntensity: { value: 0.04 },
    },
    vertexShader: `
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
    `,
    fragmentShader: `
      uniform sampler2D tDiffuse;
      uniform float uTime;
      uniform float uIntensity;
      varying vec2 vUv;
      float rand(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      void main() {
        vec4 c = texture2D(tDiffuse, vUv);
        float n = rand(vUv + uTime) - 0.5;
        gl_FragColor = vec4(c.rgb + n * uIntensity, c.a);
      }
    `,
  })
  composer.addPass(grainPass)

  // ── 鼠标视差（驱动 shader 中的 mouse glow）──
  window.addEventListener('mousemove', (e) => {
    state.mouseX.target = (e.clientX / window.innerWidth) * 2 - 1
    state.mouseY.target = -((e.clientY / window.innerHeight) * 2 - 1)
    auroraUniforms.uMouse.value.x = e.clientX / window.innerWidth
    auroraUniforms.uMouse.value.y = 1.0 - e.clientY / window.innerHeight
  })

  // ── visibility pause ──
  clock = new THREE.Clock()
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      running = false
      cancelAnimationFrame(rafId)
    } else if (!running) {
      running = true
      clock.getDelta()
      tick()
    }
  })

  // ── intro ──
  if (!prefersReducedMotion) {
    renderer.compile(scene, camera)
    composer.render(0.016)
  }

  // 保存 uniforms 引用供 tick 使用
  ;(window as any).__auroraUniforms = auroraUniforms

  tick()
}

// ── main tick ──
function tick() {
  if (!running) return
  const delta = Math.min(clock.getDelta(), 0.1)
  const t = clock.elapsedTime

  // damp mouse state
  for (const k in state) damp(state[k], delta)

  // 更新 shader uniforms
  const uniforms = (window as any).__auroraUniforms
  if (uniforms) {
    uniforms.uTime.value = t
  }

  // grain
  grainPass.uniforms.uTime.value = t

  composer.render()
  rafId = requestAnimationFrame(tick)
}

// ============================================
// 2. 全局 resize 处理（Three.js + Live2D）
// ============================================
let resizePending = false
function onWindowResize() {
  if (resizePending) return
  resizePending = true
  requestAnimationFrame(() => {
    const w = window.innerWidth, h = window.innerHeight

    // Three.js
    if (renderer && composer) {
      renderer.setSize(w, h)
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, pixelRatioCap))
      composer.setSize(w, h)
      const uniforms = (window as any).__auroraUniforms
      if (uniforms) uniforms.uResolution.value.set(w, h)
    }

    // Live2D
    if (app) {
      app.renderer.resize(w, h)
      layoutLive2D()
    }

    resizePending = false
  })
}

// ============================================
// 3. Live2D 模型（全屏自适应）
// ============================================

// 获取 Live2D 模型的舞台区域尺寸
function getLive2DStage() {
  const w = window.innerWidth
  const h = window.innerHeight
  const canvasW = Math.min(w * 0.5, 600)
  const canvasH = Math.min(h * 0.75, 800)
  return { width: canvasW, height: canvasH }
}

// 重新布局 Live2D 模型（居中 + 避开顶栏和底部面板）
function layoutLive2D() {
  if (!model || !modelOriginalWidth) return

  const stage = getLive2DStage()
  const scale = Math.min(
    (stage.width * 0.9) / modelOriginalWidth,
    (stage.height * 0.9) / modelOriginalHeight
  )
  model.scale.set(scale)

  const scaledW = modelOriginalWidth * scale
  const scaledH = modelOriginalHeight * scale

  // 水平居中
  model.x = (window.innerWidth - scaledW) / 2

  // 垂直定位：避开顶部栏和底部面板
  const topOffset = 80     // top bar 高度 + 边距
  const bottomOffset = 100 // 底部面板折叠高度 + 边距
  const availableH = window.innerHeight - topOffset - bottomOffset
  model.y = topOffset + (availableH - scaledH) / 2
}

async function initLive2D() {
  const statusText = document.getElementById('nav-status-text')!
  const statusPill = document.getElementById('nav-status-pill')!
  statusText.textContent = '加载模型中...'

  app = new PIXI.Application({
    view: document.getElementById('live2d-canvas') as HTMLCanvasElement,
    autoStart: true,
    backgroundAlpha: 0,
    width: window.innerWidth,
    height: window.innerHeight,
    antialias: true,
  })

  try {
    model = await Live2DModel.from(LIVE2D_MODEL_PATH)
    app.stage.addChild(model)

    // 记录原始尺寸用于 resize 时重新计算
    modelOriginalWidth = model.width
    modelOriginalHeight = model.height

    // 布局模型到舞台中央
    layoutLive2D()

    statusText.textContent = '模型已就绪'
    statusPill.classList.add('online')

    // 启用控件
    enableControls()

    // 设置初始参数和播放闲置动作（非关键）
    try {
      ;(model.internalModel.coreModel as any).setParameterValueById('ParamEyeLOpen', 1)
      ;(model.internalModel.coreModel as any).setParameterValueById('ParamEyeROpen', 1)
    } catch (e) {
      console.warn('设置初始参数失败（非关键）:', e)
    }

    try {
      model.motion('Idle')
    } catch (e) {
      console.warn('播放闲置动作失败（非关键）:', e)
    }
  } catch (err) {
    console.error('Live2D 模型加载失败:', err)
    statusText.textContent = '模型加载失败'
    statusPill.classList.add('offline')
  }
}

// ============================================
// 4. MotionSync 口型同步
// ============================================

async function playAudioFile(file: File) {
  stopCurrentAudio()

  try {
    const { MotionSync } = await import('live2d-motionsync')
    motionSync = new MotionSync(model.internalModel)
    await (motionSync as MotionSync).loadDefaultMotionSync()

    isLipSyncActive = true
    updateLipSyncStatus(true)

    const audioUrl = URL.createObjectURL(file)
    await (motionSync as MotionSync).play(audioUrl)

    isLipSyncActive = false
    updateLipSyncStatus(false)
    URL.revokeObjectURL(audioUrl)
  } catch (err) {
    console.error('音频播放失败:', err)
    isLipSyncActive = false
    updateLipSyncStatus(false)
    alert('音频播放失败：' + (err as Error).message)
  }
}

async function startMicLipSync() {
  stopCurrentAudio()

  try {
    const { MotionSync } = await import('live2d-motionsync/stream')
    motionSync = new MotionSync(model.internalModel)
    await (motionSync as MotionSyncStream).loadDefaultMotionSync()

    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true })
    ;(motionSync as MotionSyncStream).play(mediaStream)

    isLipSyncActive = true
    updateLipSyncStatus(true)
  } catch (err) {
    console.error('麦克风启动失败:', err)
    alert('无法访问麦克风：' + (err as Error).message)
  }
}

// 暴露到 window 供外部调用/调试（实时麦克风口型同步）
;(window as any).startMicLipSync = startMicLipSync

function stopCurrentAudio() {
  const wasActive = isLipSyncActive
  isLipSyncActive = false

  if (motionSync) {
    try {
      ;(motionSync as any).reset()
    } catch (e) {
      console.warn('MotionSync reset 失败:', e)
    }
    motionSync = null
  }

  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop())
    mediaStream = null
  }

  if (model) {
    try {
      ;(model.internalModel.coreModel as any).setParameterValueById('ParamMouthOpenY', 0)
    } catch {
      /* ignore */
    }
  }

  if (wasActive) {
    updateLipSyncStatus(false)
  }
}

// ============================================
// 5. TTS 语音合成与播放
// ============================================

async function playTTS(text: string, force: boolean = false) {
  // force=true 时强制播放（用于检索结果"朗读"按钮），不受 autoTTS 开关影响
  if (!autoTTS && !force) return

  // 停止当前正在播放的音频
  if (ttsAudio) {
    ttsAudio.pause()
    ttsAudio = null
  }

  try {
    const response = await fetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, text_language: 'zh' }),
    })

    if (!response.ok) {
      if (response.status === 503) {
        console.warn('TTS 服务未启动，跳过')
        return
      }
      throw new Error(`TTS 请求失败: ${response.status}`)
    }

    const audioBlob = await response.blob()
    const audioUrl = URL.createObjectURL(audioBlob)

    ttsAudio = new Audio(audioUrl)

    ttsAudio.addEventListener('play', () => {
      isTTSPlaying = true
      startTTSLipSync()
    })

    ttsAudio.addEventListener('ended', () => {
      isTTSPlaying = false
      stopTTSLipSync()
      URL.revokeObjectURL(audioUrl)
    })

    ttsAudio.addEventListener('pause', () => {
      isTTSPlaying = false
      stopTTSLipSync()
    })

    await ttsAudio.play()
  } catch (err) {
    console.error('TTS 播放失败:', err)
  }
}

// 使用 Web Audio API 分析 TTS 音频并驱动口型
let ttsAudioContext: AudioContext | null = null
let ttsAnalyser: AnalyserNode | null = null
let ttsSource: MediaElementAudioSourceNode | null = null
let ttsLipSyncFrame: number | null = null

function startTTSLipSync() {
  if (!ttsAudio) return

  try {
    ttsAudioContext = new AudioContext()
    ttsSource = ttsAudioContext.createMediaElementSource(ttsAudio)
    ttsAnalyser = ttsAudioContext.createAnalyser()
    ttsAnalyser.fftSize = 256

    ttsSource.connect(ttsAnalyser)
    ttsAnalyser.connect(ttsAudioContext.destination)

    const dataArray = new Uint8Array(ttsAnalyser.frequencyBinCount)

    const update = () => {
      if (!isTTSPlaying || !ttsAnalyser) return

      ttsAnalyser.getByteFrequencyData(dataArray)

      let sum = 0
      for (let i = 0; i < dataArray.length; i++) {
        sum += dataArray[i] * dataArray[i]
      }
      const rms = Math.sqrt(sum / dataArray.length)
      const mouthOpen = Math.min(rms / 128, 1)

      if (model) {
        try {
          ;(model.internalModel.coreModel as any).setParameterValueById('ParamMouthOpenY', mouthOpen)
        } catch {
          /* ignore */
        }
      }

      ttsLipSyncFrame = requestAnimationFrame(update)
    }

    update()
  } catch (err) {
    console.error('TTS 口型同步启动失败:', err)
  }
}

function stopTTSLipSync() {
  if (ttsLipSyncFrame) {
    cancelAnimationFrame(ttsLipSyncFrame)
    ttsLipSyncFrame = null
  }
  if (ttsAudioContext) {
    ttsAudioContext.close().catch(() => {})
    ttsAudioContext = null
  }
  ttsAnalyser = null
  ttsSource = null

  if (model) {
    try {
      ;(model.internalModel.coreModel as any).setParameterValueById('ParamMouthOpenY', 0)
    } catch {
      /* ignore */
    }
  }
}

// ============================================
// 6. 实时语音对话（Web Speech API STT）
// ============================================

function initVoiceChat() {
  const SpeechRecognition =
    (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition

  if (!SpeechRecognition) {
    console.warn('浏览器不支持 Web Speech API')
    return
  }

  recognition = new SpeechRecognition()
  recognition.lang = 'zh-CN'
  recognition.continuous = false
  recognition.interimResults = false

  recognition.onresult = (event: any) => {
    const result = event.results[0][0].transcript
    console.log('语音识别结果:', result)

    // 自动填充到聊天输入框并发送
    const chatInput = document.getElementById('chat-input') as HTMLInputElement
    chatInput.value = result
    sendChatMessage()
  }

  recognition.onerror = (event: any) => {
    console.error('语音识别错误:', event.error)
    isVoiceChatActive = false
    updateVoiceChatButton()
  }

  recognition.onend = () => {
    isVoiceChatActive = false
    updateVoiceChatButton()
  }
}

function toggleVoiceChat() {
  if (!recognition) {
    alert('浏览器不支持语音识别，请使用 Chrome / Edge 浏览器')
    return
  }

  if (isVoiceChatActive) {
    recognition.stop()
    isVoiceChatActive = false
  } else {
    try {
      recognition.start()
      isVoiceChatActive = true
    } catch (err) {
      console.error('启动语音识别失败:', err)
    }
  }
  updateVoiceChatButton()
}

function updateVoiceChatButton() {
  const micBtn = document.getElementById('btn-mic') as HTMLButtonElement
  const micChatBtn = document.getElementById('btn-mic-chat') as HTMLButtonElement

  if (micBtn) {
    if (isVoiceChatActive) {
      micBtn.classList.add('active')
      micBtn.querySelector('.btn-label')!.textContent = '聆听中...'
    } else {
      micBtn.classList.remove('active')
      micBtn.querySelector('.btn-label')!.textContent = '语音对话'
    }
  }

  if (micChatBtn) {
    if (isVoiceChatActive) {
      micChatBtn.classList.add('active')
    } else {
      micChatBtn.classList.remove('active')
    }
  }
}

// ============================================
// 7. 面板切换逻辑（GSAP 动画 + 同时只允许一个展开）
// ============================================

function togglePanel(name: 'chat' | 'search' | 'knowledge') {
  if (activePanel === name) {
    // 移动端不允许折叠唯一展开的面板（否则无法再展开其他面板）
    if (isMobile) return
    collapsePanel(name)
    activePanel = null
  } else {
    if (activePanel) collapsePanel(activePanel)
    expandPanel(name)
    activePanel = name
  }
}

function expandPanel(name: string) {
  const panel = document.getElementById(`panel-${name}`)
  if (!panel) return
  const body = panel.querySelector('.panel-body') as HTMLElement
  if (!body) return

  panel.classList.add('panel-expanded')

  if (prefersReducedMotion) {
    gsap.set(body, { height: 'auto', opacity: 1 })
  } else {
    gsap.to(body, {
      height: 'auto',
      opacity: 1,
      duration: 0.4,
      ease: 'power2.out',
    })
  }
}

function collapsePanel(name: string) {
  const panel = document.getElementById(`panel-${name}`)
  if (!panel) return
  const body = panel.querySelector('.panel-body') as HTMLElement
  if (!body) return

  panel.classList.remove('panel-expanded')

  if (prefersReducedMotion) {
    gsap.set(body, { height: 0, opacity: 0 })
  } else {
    gsap.to(body, {
      height: 0,
      opacity: 0,
      duration: 0.3,
      ease: 'power2.in',
    })
  }
}

function initPanels() {
  document.querySelectorAll('.panel-header').forEach((header) => {
    const panelName = header.getAttribute('data-panel') as 'chat' | 'search' | 'knowledge' | null
    if (panelName) {
      header.addEventListener('click', () => togglePanel(panelName))
    }
  })

  // 移动端自动展开对话面板（避免所有面板隐藏无法操作）
  if (isMobile) {
    expandPanel('chat')
    activePanel = 'chat'
  }
}

// ============================================
// 8. UI 交互控件
// ============================================

function enableControls() {
  const uploadInput = document.getElementById('audio-upload') as HTMLInputElement
  const playBtn = document.getElementById('btn-play') as HTMLButtonElement
  const stopBtn = document.getElementById('btn-stop') as HTMLButtonElement
  const micBtn = document.getElementById('btn-mic') as HTMLButtonElement
  const micChatBtn = document.getElementById('btn-mic-chat') as HTMLButtonElement
  const motionBtn = document.getElementById('btn-motion') as HTMLButtonElement
  const expressionBtn = document.getElementById('btn-expression') as HTMLButtonElement

  let selectedFile: File | null = null

  // 文件上传
  if (uploadInput) {
    uploadInput.disabled = false
    uploadInput.addEventListener('change', (e) => {
      const target = e.target as HTMLInputElement
      if (target.files && target.files[0]) {
        selectedFile = target.files[0]
        const fileNameEl = document.getElementById('file-name')!
        fileNameEl.textContent = '已选择: ' + selectedFile.name
      }
    })
  }

  // 播放音频
  if (playBtn) {
    playBtn.disabled = false
    playBtn.addEventListener('click', async () => {
      if (selectedFile) {
        playBtn.disabled = true
        await playAudioFile(selectedFile)
        playBtn.disabled = false
      }
    })
  }

  // 停止
  stopBtn.disabled = false
  stopBtn.addEventListener('click', stopCurrentAudio)

  // 麦克风 / 语音对话（顶部栏）
  micBtn.disabled = false
  micBtn.addEventListener('click', toggleVoiceChat)

  // 麦克风 / 语音对话（对话面板输入栏）
  if (micChatBtn) {
    micChatBtn.disabled = false
    micChatBtn.addEventListener('click', toggleVoiceChat)
  }

  // 随机动作
  motionBtn.disabled = false
  motionBtn.addEventListener('click', () => {
    model.motion('Idle')
  })

  // 随机动作（Hiyori 无表情文件，改为播放 TapBody 动作）
  expressionBtn.disabled = false
  expressionBtn.addEventListener('click', () => {
    try {
      model.motion('TapBody')
    } catch (e) {
      console.warn('播放动作失败:', e)
    }
  })

  // === 企业知识问答 ===
  const chatInput = document.getElementById('chat-input') as HTMLInputElement
  const sendBtn = document.getElementById('btn-send') as HTMLButtonElement

  chatInput.disabled = false
  sendBtn.disabled = false

  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendChatMessage()
    }
  })

  sendBtn.addEventListener('click', sendChatMessage)

  // 自动 TTS 开关
  const autoTtsToggle = document.getElementById('auto-tts-toggle') as HTMLInputElement
  if (autoTtsToggle) {
    autoTtsToggle.addEventListener('change', () => {
      autoTTS = autoTtsToggle.checked
    })
  }

  // === 知识库管理 ===
  initKnowledgeBase()

  // === 切片预览模态框 ===
  initChunksPreviewModal()

  // === 检索模式切换 ===
  initSearchModeToggle()

  // === 语音对话初始化 ===
  initVoiceChat()
}

// ============================================
// 9. 知识库管理
// ============================================

function initKnowledgeBase() {
  const uploadZone = document.getElementById('upload-zone')!
  const docUpload = document.getElementById('doc-upload') as HTMLInputElement
  const refreshBtn = document.getElementById('btn-refresh-docs') as HTMLButtonElement
  const searchInput = document.getElementById('search-input') as HTMLInputElement
  const searchBtn = document.getElementById('btn-search') as HTMLButtonElement

  uploadZone.addEventListener('click', () => {
    docUpload.click()
  })

  // 键盘支持：Enter / Space 触发上传
  uploadZone.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      docUpload.click()
    }
  })

  docUpload.addEventListener('change', (e) => {
    const target = e.target as HTMLInputElement
    if (target.files && target.files.length > 0) {
      uploadDocuments(target.files)
      target.value = ''
    }
  })

  ;['dragenter', 'dragover'].forEach((eventName) => {
    uploadZone.addEventListener(eventName, (e) => {
      e.preventDefault()
      e.stopPropagation()
      uploadZone.classList.add('upload-zone-active')
    })
  })

  ;['dragleave', 'drop'].forEach((eventName) => {
    uploadZone.addEventListener(eventName, (e) => {
      e.preventDefault()
      e.stopPropagation()
      uploadZone.classList.remove('upload-zone-active')
    })
  })

  uploadZone.addEventListener('drop', (e) => {
    const dt = (e as DragEvent).dataTransfer
    if (dt && dt.files && dt.files.length > 0) {
      uploadDocuments(dt.files)
    }
  })

  refreshBtn.addEventListener('click', () => {
    loadKnowledgeBaseStats()
    loadDocumentsList()
  })

  searchBtn.addEventListener('click', () => {
    testSearch()
  })

  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      testSearch()
    }
  })

  loadKnowledgeBaseStats()
  loadDocumentsList()
}

function initChunksPreviewModal() {
  const overlay = document.getElementById('chunks-modal-overlay')!
  const closeBtn = document.getElementById('chunks-modal-close')!

  closeBtn.addEventListener('click', closeChunksPreview)
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeChunksPreview()
  })

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && overlay.classList.contains('modal-open')) {
      closeChunksPreview()
    }
  })

  const prevBtn = document.getElementById('chunks-prev') as HTMLButtonElement
  const nextBtn = document.getElementById('chunks-next') as HTMLButtonElement
  prevBtn.addEventListener('click', () => {
    if (chunksPreviewState.page > 1) {
      chunksPreviewState.page--
      loadChunks(chunksPreviewState.docId)
    }
  })
  nextBtn.addEventListener('click', () => {
    const totalPages = Math.ceil(chunksPreviewState.total / chunksPreviewState.limit)
    if (chunksPreviewState.page < totalPages) {
      chunksPreviewState.page++
      loadChunks(chunksPreviewState.docId)
    }
  })
}

function initSearchModeToggle() {
  const toggle = document.getElementById('search-mode-toggle') as HTMLSelectElement
  if (toggle) {
    toggle.value = searchMode
    toggle.addEventListener('change', (e) => {
      searchMode = (e.target as HTMLSelectElement).value as 'basic' | 'enhanced'
      const hintEl = document.getElementById('search-mode-hint')!
      if (searchMode === 'enhanced') {
        hintEl.textContent = '增强模式：查询改写 → 多路召回 → RRF 融合 → Cross-Encoder 重排'
        hintEl.className = 'search-mode-hint hint-enhanced'
      } else {
        hintEl.textContent = '基础模式：向量 + BM25 + RRF 融合'
        hintEl.className = 'search-mode-hint hint-basic'
      }
    })
  }
}

async function loadKnowledgeBaseStats() {
  const statDocs = document.getElementById('stat-docs')!
  const statChunks = document.getElementById('stat-chunks')!
  const statEmbedding = document.getElementById('stat-embedding')!
  const statBm25 = document.getElementById('stat-bm25')!
  const statRerank = document.getElementById('stat-rerank')!
  const statRewrite = document.getElementById('stat-rewrite')!

  try {
    const response = await fetch('/api/documents/stats')
    if (!response.ok) throw new Error(`HTTP ${response.status}`)

    const data = await response.json()
    statDocs.textContent = String(data.total_documents ?? 0)
    statChunks.textContent = String(data.total_chunks ?? 0)
    statEmbedding.textContent = data.embedding_available ? '✓' : '⚠'
    statEmbedding.className = 'stat-value ' + (data.embedding_available ? 'stat-ok' : 'stat-warn')
    statBm25.textContent = data.bm25_available ? '✓' : '✗'
    statBm25.className = 'stat-value ' + (data.bm25_available ? 'stat-ok' : 'stat-error')

    const rerankEnabled = data.rerank_enabled && data.rerank_available
    statRerank.textContent = rerankEnabled ? '✓' : data.rerank_enabled ? '⚠' : '✗'
    statRerank.className =
      'stat-value ' +
      (rerankEnabled ? 'stat-ok' : data.rerank_enabled ? 'stat-warn' : 'stat-error')

    const rewriteEnabled = data.query_rewrite_enabled
    statRewrite.textContent = rewriteEnabled ? '✓' : '✗'
    statRewrite.className = 'stat-value ' + (rewriteEnabled ? 'stat-ok' : 'stat-error')

    const tokenEl = document.getElementById('stat-tokens')!
    if (tokenEl) {
      const totalTokens = data.total_tokens || 0
      tokenEl.textContent =
        totalTokens > 1000 ? `${(totalTokens / 1000).toFixed(1)}k` : String(totalTokens)
    }

    const parentChildEl = document.getElementById('stat-parent-child')!
    if (parentChildEl) {
      const pcEnabled = data.parent_child_enabled
      parentChildEl.textContent = pcEnabled ? '✓' : '✗'
      parentChildEl.className = 'stat-value ' + (pcEnabled ? 'stat-ok' : 'stat-error')
    }
  } catch (err) {
    console.error('加载统计失败:', err)
    statDocs.textContent = '?'
    statChunks.textContent = '?'
    statEmbedding.textContent = '?'
    statBm25.textContent = '?'
    statRerank.textContent = '?'
    statRewrite.textContent = '?'
  }
}

async function loadDocumentsList() {
  const docsListEl = document.getElementById('docs-list')!

  try {
    const response = await fetch('/api/documents/list')
    if (!response.ok) throw new Error(`HTTP ${response.status}`)

    const data = await response.json()
    const docs = data.documents || []

    if (docs.length === 0) {
      docsListEl.innerHTML = `<div class="docs-empty">${icon('file')} 暂无文档，请上传</div>`
      return
    }

    docsListEl.innerHTML = docs
      .map((doc: any, i: number) => {
        const sizeStr = formatFileSize(doc.file_size || 0)
        const timeStr = formatTime(doc.upload_time)
        const ext = (doc.file_ext || '').replace('.', '').toUpperCase()
        const tokenStr = doc.token_count ? formatTokenCount(doc.token_count) : ''
        const stagger = prefersReducedMotion ? '' : `animation-delay:${i * 40}ms;`
        return `
          <div class="doc-item" data-doc-id="${doc.doc_id}" style="${stagger}">
            <div class="doc-icon">${getDocIcon(ext)}</div>
            <div class="doc-info">
              <div class="doc-name" title="${escapeHtml(doc.file_name)}">${escapeHtml(doc.file_name)}</div>
              <div class="doc-meta">
                <span>${sizeStr}</span>
                <span>·</span>
                <span>${doc.chunk_count || 0} 切片</span>
                ${tokenStr ? `<span>·</span><span>${tokenStr}</span>` : ''}
                <span>·</span>
                <span>${timeStr}</span>
              </div>
            </div>
            <div class="doc-actions">
              <button class="doc-action-btn" data-action="view-chunks" data-doc-id="${doc.doc_id}" data-doc-name="${escapeHtml(doc.file_name)}" title="查看切片" aria-label="查看切片">${icon('view')}</button>
              <button class="doc-action-btn delete" data-action="delete" data-doc-id="${doc.doc_id}" title="删除" aria-label="删除文档">${icon('trash')}</button>
            </div>
          </div>
        `
      })
      .join('')

    docsListEl.querySelectorAll('[data-action="view-chunks"]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation()
        const target = e.currentTarget as HTMLElement
        const docId = target.getAttribute('data-doc-id') || ''
        const docName = target.getAttribute('data-doc-name') || ''
        openChunksPreview(docId, docName)
      })
    })

    docsListEl.querySelectorAll('[data-action="delete"]').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        e.stopPropagation()
        const target = e.currentTarget as HTMLElement
        const docId = target.getAttribute('data-doc-id') || ''
        if (confirm('确定要删除这篇文档吗？')) {
          await deleteDocument(docId)
        }
      })
    })
  } catch (err) {
    console.error('加载文档列表失败:', err)
    docsListEl.innerHTML = '<div class="docs-empty">加载失败</div>'
  }
}

function getDocIcon(ext: string): string {
  const iconMap: { [key: string]: string } = {
    PDF: 'file',
    DOC: 'file',
    DOCX: 'file',
    XLS: 'file',
    XLSX: 'file',
    CSV: 'file',
    PPT: 'file',
    PPTX: 'file',
    MD: 'file',
    MARKDOWN: 'file',
    TXT: 'file',
    HTML: 'globe',
    HTM: 'globe',
    JSON: 'code',
    XML: 'code',
    RTF: 'file',
    EPUB: 'book-open',
    EML: 'mail',
    PNG: 'image',
    JPG: 'image',
    JPEG: 'image',
    BMP: 'image',
    TIFF: 'image',
    TIF: 'image',
    WEBP: 'image',
  }
  return icon(iconMap[ext] || 'file')
}

async function uploadDocuments(fileList: FileList) {
  const files = Array.from(fileList)
  if (files.length === 0) return

  const progressEl = document.getElementById('upload-progress')! as HTMLElement
  const progressText = document.getElementById('upload-progress-text')!
  const progressPercent = document.getElementById('upload-progress-percent')!
  const progressFill = document.getElementById('upload-progress-fill')!

  progressEl.style.display = 'block'
  progressText.textContent = `正在上传 ${files.length} 个文件...`
  progressPercent.textContent = '0%'
  progressFill.style.width = '0%'

  const formData = new FormData()
  files.forEach((file) => {
    formData.append('files', file)
  })

  try {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/documents/upload')

    xhr.upload.addEventListener('progress', (e) => {
      if (e.lengthComputable) {
        const percent = Math.round((e.loaded / e.total) * 100)
        progressPercent.textContent = `${percent}%`
        progressFill.style.width = `${percent}%`
        progressText.textContent = `正在上传 ${files.length} 个文件... ${formatFileSize(
          e.loaded
        )}/${formatFileSize(e.total)}`
      }
    })

    xhr.addEventListener('load', () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        const result = JSON.parse(xhr.responseText)
        const successCount = result.success_count || 0
        const errorCount = result.error_count || 0
        const duplicateCount = result.duplicate_count || 0
        const duplicates = result.duplicates || []

        let message = ''
        if (successCount > 0 && errorCount === 0 && duplicateCount === 0) {
          message = `✓ 上传成功 ${successCount} 个文档`
        } else if (successCount === 0 && errorCount > 0) {
          message = `✗ 全部失败：${result.errors?.[0]?.error || '未知错误'}`
        } else {
          const parts = []
          if (successCount > 0) parts.push(`成功 ${successCount}`)
          if (duplicateCount > 0) parts.push(`重复 ${duplicateCount}`)
          if (errorCount > 0) parts.push(`失败 ${errorCount}`)
          message = `⚠ ${parts.join(' / ')}`
        }

        if (duplicates.length > 0) {
          const dupNames = duplicates.map((d: any) => d.file).join(', ')
          message += `（重复: ${dupNames}）`
        }

        progressText.textContent = message
        progressFill.style.width = '100%'

        loadKnowledgeBaseStats()
        loadDocumentsList()

        setTimeout(() => {
          progressEl.style.display = 'none'
        }, 3000)
      } else {
        let errorMsg = `HTTP ${xhr.status}`
        try {
          const err = JSON.parse(xhr.responseText)
          errorMsg = err.detail || err.message || errorMsg
        } catch {}
        progressText.textContent = `✗ 上传失败：${errorMsg}`
      }
    })

    xhr.addEventListener('error', () => {
      progressText.textContent = '✗ 网络错误，上传失败'
    })

    xhr.send(formData)
  } catch (err) {
    console.error('上传失败:', err)
    progressText.textContent = '✗ 上传失败：' + (err as Error).message
  }
}

async function deleteDocument(docId: string) {
  try {
    const response = await fetch(`/api/documents/${docId}`, {
      method: 'DELETE',
    })
    if (!response.ok) {
      const err = await response.json().catch(() => ({}))
      throw new Error(err.detail || `HTTP ${response.status}`)
    }

    loadKnowledgeBaseStats()
    loadDocumentsList()
  } catch (err) {
    console.error('删除文档失败:', err)
    alert('删除失败：' + (err as Error).message)
  }
}

// ============================================
// 10. 切片预览
// ============================================

function openChunksPreview(docId: string, docName: string) {
  chunksPreviewState = { docId, page: 1, limit: 20, total: 0 }

  const overlay = document.getElementById('chunks-modal-overlay')!
  const titleEl = document.getElementById('chunks-modal-title')!
  titleEl.textContent = `切片预览：${docName}`
  overlay.classList.add('modal-open')

  loadChunks(docId)
}

function closeChunksPreview() {
  const overlay = document.getElementById('chunks-modal-overlay')!
  overlay.classList.remove('modal-open')
  const body = document.getElementById('chunks-modal-body')!
  body.innerHTML = ''
}

async function loadChunks(docId: string) {
  const body = document.getElementById('chunks-modal-body')!
  const pageInfo = document.getElementById('chunks-page-info')!

  body.innerHTML = '<div class="chunks-loading">加载中...</div>'

  try {
    const offset = (chunksPreviewState.page - 1) * chunksPreviewState.limit
    const url = `/api/documents/${docId}/chunks?limit=${chunksPreviewState.limit}&offset=${offset}`
    const response = await fetch(url)
    if (!response.ok) throw new Error(`HTTP ${response.status}`)

    const data = await response.json()
    chunksPreviewState.total = data.total || 0
    const chunks = data.chunks || []

    if (chunks.length === 0) {
      body.innerHTML = '<div class="chunks-empty">无切片数据</div>'
      pageInfo.textContent = '0 / 0'
      return
    }

    body.innerHTML = chunks
      .map((c: any, i: number) => {
        const globalIndex = offset + i + 1
        const type = c.chunk_type || 'text'
        const page = c.page || 1
        const section = c.section || ''
        const tokenCount = c.token_count || 0

        const stagger = prefersReducedMotion ? '' : `animation-delay:${i * 30}ms;`

        return `
          <div class="chunk-card" style="${stagger}">
            <div class="chunk-header">
              <span>#${globalIndex}</span>
              <span class="chunk-type">${type}</span>
              ${section ? `<span>§ ${escapeHtml(section)}</span>` : ''}
              <span>P.${page}</span>
              <span>${tokenCount} tok</span>
            </div>
            <div class="chunk-content">${escapeHtml(c.content)}</div>
          </div>
        `
      })
      .join('')

    const totalPages = Math.ceil(chunksPreviewState.total / chunksPreviewState.limit)
    pageInfo.textContent = `${chunksPreviewState.page} / ${totalPages}`

    const prevBtn = document.getElementById('chunks-prev') as HTMLButtonElement
    const nextBtn = document.getElementById('chunks-next') as HTMLButtonElement
    prevBtn.disabled = chunksPreviewState.page <= 1
    nextBtn.disabled = chunksPreviewState.page >= totalPages
  } catch (err) {
    console.error('加载切片失败:', err)
    body.innerHTML = `<div class="chunks-empty">加载失败：${(err as Error).message}</div>`
  }
}

// ============================================
// 11. 检索测试（含语音播报按钮）
// ============================================

async function testSearch() {
  const searchInput = document.getElementById('search-input') as HTMLInputElement
  const searchResultsEl = document.getElementById('search-results')!
  const searchBtn = document.getElementById('btn-search') as HTMLButtonElement

  const question = searchInput.value.trim()
  if (!question) {
    searchResultsEl.innerHTML = `<div class="docs-empty">${icon('search')} 请输入查询内容</div>`
    return
  }

  searchBtn.disabled = true
  searchResultsEl.innerHTML = `<div class="docs-empty">${icon('search')} 正在检索...</div>`

  try {
    const endpoint =
      searchMode === 'enhanced' ? '/api/documents/search/enhanced' : '/api/documents/search'
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: 5 }),
    })

    if (!response.ok) throw new Error(`HTTP ${response.status}`)

    const data = await response.json()
    const results = data.results || []

    if (results.length === 0) {
      searchResultsEl.innerHTML = '<div class="docs-empty">无匹配结果</div>'
      return
    }

    const keywords = extractKeywords(question)

    // 顶部摘要
    let summaryHtml = `<div class="search-mode-hint hint-enhanced">命中 ${results.length} 个片段</div>`

    // 渲染结果（每条都加语音播报按钮）
    searchResultsEl.innerHTML = `
      ${summaryHtml}
      ${results
        .map((r: any, i: number) => {
          const score = (r.score || 0).toFixed(3)
          const source = r.source || ''
          const section = r.section || ''
          const chunkType = r.chunk_type || 'text'
          const highlightedContent = highlightKeywords(r.content, keywords)
          const stagger = prefersReducedMotion ? '' : `animation-delay:${i * 50}ms;`

          return `
            <div class="search-result-item" style="${stagger}">
              <div class="search-result-header">
                <span class="search-result-source">${icon('file')} ${escapeHtml(source)} ${
                  section ? '· § ' + escapeHtml(section) : ''
                }</span>
                <span class="search-result-score">${score}</span>
              </div>
              <div class="search-result-content">${highlightedContent}</div>
              <div class="search-result-actions">
                <button class="tts-result-btn" data-text="${escapeHtml(r.content)}">${icon(
                  'volume'
                )} 朗读</button>
                <span style="font-size:10px;color:var(--text-tertiary);align-self:center;">[${chunkType}]</span>
              </div>
            </div>
          `
        })
        .join('')}
    `

    // 绑定朗读按钮
    searchResultsEl.querySelectorAll('.tts-result-btn').forEach((btn) => {
      btn.addEventListener('click', async (e) => {
        const target = e.currentTarget as HTMLElement
        const text = target.getAttribute('data-text') || ''
        if (target.classList.contains('playing')) {
          // 停止
          if (ttsAudio) {
            ttsAudio.pause()
            ttsAudio = null
          }
          target.classList.remove('playing')
          target.innerHTML = `${icon('volume')} 朗读`
        } else {
          // 移除其他按钮的播放状态
          searchResultsEl.querySelectorAll('.tts-result-btn.playing').forEach((b) => {
            b.classList.remove('playing')
            b.innerHTML = `${icon('volume')} 朗读`
          })
          target.classList.add('playing')
          target.innerHTML = `${icon('pause')} 停止`
          await playTTS(text, true)
          target.classList.remove('playing')
          target.innerHTML = `${icon('volume')} 朗读`
        }
      })
    })
  } catch (err) {
    console.error('检索失败:', err)
    searchResultsEl.innerHTML =
      '<div class="docs-empty">检索失败：' + (err as Error).message + '</div>'
  } finally {
    searchBtn.disabled = false
  }
}

function extractKeywords(query: string): string[] {
  const stopWords = new Set([
    '的', '了', '是', '在', '有', '和', '与', '或', '及', '一个', '一种',
    '什么', '怎么', '如何', '为什么', '哪', '哪些', '哪个', '谁', '哪里',
    '我', '你', '他', '她', '它', '我们', '你们', '他们', '这', '那',
    '可以', '能够', '应该', '需要', '必须', '可能', '也许',
    '请', '告诉', '说说', '讲讲', '介绍', '解释', '一下',
    '?', '？', '，', ',', '。', '.', '、',
  ])

  const tokens: string[] = []
  const enWords = query.match(/[a-zA-Z][a-zA-Z0-9_-]+/g) || []
  tokens.push(...enWords)
  const cnSegments = query.match(/[\u4e00-\u9fa5]+/g) || []
  for (const seg of cnSegments) {
    if (seg.length <= 3) {
      tokens.push(seg)
    } else {
      for (let i = 0; i < seg.length - 1; i++) {
        tokens.push(seg.substring(i, i + 2))
      }
      for (let i = 0; i < seg.length - 2; i++) {
        tokens.push(seg.substring(i, i + 3))
      }
    }
  }

  const unique = [...new Set(tokens)]
    .filter((t) => t.length >= 2 && !stopWords.has(t))
    .sort((a, b) => b.length - a.length)

  return unique.slice(0, 8)
}

function highlightKeywords(text: string, keywords: string[]): string {
  if (!text || keywords.length === 0) return escapeHtml(text)

  let escaped = escapeHtml(text)
  const sortedKeywords = [...keywords].sort((a, b) => b.length - a.length)

  for (const kw of sortedKeywords) {
    if (!kw) continue
    const escapedKw = kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const regex = new RegExp(escapedKw, 'gi')
    escaped = escaped.replace(
      regex,
      (match) => `<mark>${match}</mark>`
    )
  }
  return escaped
}

// ============================================
// 12. 企业知识问答（SSE 流式 + 引用溯源 + typing indicator）
// ============================================

async function sendChatMessage() {
  const chatInput = document.getElementById('chat-input') as HTMLInputElement
  const sendBtn = document.getElementById('btn-send') as HTMLButtonElement
  const messagesEl = document.getElementById('chat-messages')!

  const question = chatInput.value.trim()
  if (!question) return

  chatInput.disabled = true
  sendBtn.disabled = true
  chatInput.value = ''

  // 移除欢迎消息
  const welcome = messagesEl.querySelector('.chat-welcome')
  if (welcome) welcome.remove()

  // 显示用户消息
  appendChatMessage('user', question)

  // 创建 AI 消息占位（typing indicator + 流式输出）
  const assistantDiv = document.createElement('div')
  assistantDiv.className = 'message assistant'
  assistantDiv.innerHTML = `
    <div class="message-avatar">${icon('sakura')}</div>
    <div class="message-content">
      <div class="message-text streaming">
        <div class="typing-indicator">
          <span class="dot"></span>
          <span class="dot"></span>
          <span class="dot"></span>
        </div>
      </div>
      <div class="message-citations"></div>
    </div>
  `
  messagesEl.appendChild(assistantDiv)
  const textEl = assistantDiv.querySelector('.message-text') as HTMLElement
  const citationsEl = assistantDiv.querySelector('.message-citations') as HTMLElement

  let firstTokenReceived = false

  try {
    const response = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, stream: true, use_enhanced: true }),
    })

    const reader = response.body!.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let finalText = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n\n')
      buffer = lines.pop() || ''

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const data = line.slice(6)
        if (data === '[DONE]') continue

        try {
          const event = JSON.parse(data)

          if (event.type === 'sources') {
            renderCitations(citationsEl, event)
          } else if (event.type === 'token') {
            // 首个 token 到达时移除 typing indicator
            if (!firstTokenReceived) {
              firstTokenReceived = true
              textEl.innerHTML = ''
            }
            textEl.textContent += event.content
            finalText += event.content
            messagesEl.scrollTop = messagesEl.scrollHeight
          } else if (event.type === 'done') {
            // 若始终未收到 token，清空 typing indicator
            if (!firstTokenReceived) {
              textEl.innerHTML = ''
            }
            textEl.classList.remove('streaming')
            if (event.citations && event.citations.length > 0 && !citationsEl.children.length) {
              renderCitations(citationsEl, event)
            }
            reader.cancel()
            break
          } else if (event.type === 'error') {
            if (!firstTokenReceived) {
              textEl.innerHTML = ''
            }
            textEl.textContent += '\n[错误: ' + event.message + ']'
            textEl.classList.remove('streaming')
          }
        } catch {
          // 忽略解析失败的行
        }
      }
    }

    // 自动 TTS 朗读 AI 回答
    if (autoTTS && finalText && !finalText.startsWith('[')) {
      playTTS(finalText)
    }
  } catch (err) {
    textEl.innerHTML = ''
    textEl.textContent = '[请求失败: 后端服务未启动或网络错误]'
    textEl.classList.remove('streaming')
    console.error('聊天请求失败:', err)
  } finally {
    chatInput.disabled = false
    sendBtn.disabled = false
    chatInput.focus()
    messagesEl.scrollTop = messagesEl.scrollHeight
  }
}

function renderCitations(container: HTMLElement, event: any) {
  const citations = event.citations || []
  const rerankUsed = event.rerank_used

  let html = ''

  if (citations.length > 0) {
    html += `
      <div class="citation-list">
        <div style="display:flex;align-items:center;gap:4px;font-size:10px;color:var(--text-tertiary);margin-bottom:4px;">
          ${icon('book')} 参考来源（${citations.length}）${rerankUsed ? ' · 已重排' : ''}
        </div>
        ${citations
          .map((c: any, i: number) => {
            const source = c.source || ''
            const page = c.page || ''
            const section = c.section || ''
            const chunkType = c.chunk_type || 'text'
            const snippet = c.snippet || ''
            const keywords = extractKeywords(event.question || '')
            const highlightedSnippet = snippet ? highlightKeywords(snippet, keywords) : ''

            return `
              <div style="margin-bottom:6px;padding:6px;background:rgba(255,255,255,0.05);border-radius:6px;">
                <div style="display:flex;align-items:center;gap:4px;font-size:10px;color:#C4B5FD;">
                  [${i + 1}] ${icon('file')} ${escapeHtml(source)}
                  ${page ? `· P.${page}` : ''}
                  ${section ? `· § ${escapeHtml(section)}` : ''}
                  <span class="citation-tag">${chunkType}</span>
                </div>
                ${
                  highlightedSnippet
                    ? `<div style="font-size:11px;color:var(--text-secondary);margin-top:2px;">${highlightedSnippet}</div>`
                    : ''
                }
              </div>
            `
          })
          .join('')}
      </div>
    `
  } else {
    html += '<div style="font-size:10px;color:var(--text-tertiary);">⚠ 知识库未命中</div>'
  }

  container.innerHTML = html
}

function appendChatMessage(role: 'user' | 'assistant', text: string) {
  const messagesEl = document.getElementById('chat-messages')!
  const div = document.createElement('div')
  div.className = 'message ' + role
  const avatarIcon = role === 'user' ? 'user' : 'sakura'
  div.innerHTML = `
    <div class="message-avatar">${icon(avatarIcon)}</div>
    <div class="message-content">${escapeHtml(text)}</div>
  `
  messagesEl.appendChild(div)
  messagesEl.scrollTop = messagesEl.scrollHeight
}

function escapeHtml(text: string): string {
  const div = document.createElement('div')
  div.textContent = text
  return div.innerHTML
}

function updateLipSyncStatus(active: boolean) {
  const indicator = document.getElementById('lipsync-indicator')
  if (!indicator) return
  const iconEl = indicator.querySelector('.lipsync-icon')!
  const text = indicator.querySelector('.lipsync-text')!

  if (active) {
    indicator.classList.add('active')
    iconEl.innerHTML = icon('mic')
    text.textContent = '口型同步中'
  } else {
    indicator.classList.remove('active')
    iconEl.innerHTML = icon('sleep')
    text.textContent = '待机'
  }
}

// ============================================
// 工具函数
// ============================================

function formatFileSize(bytes: number): string {
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const i = Math.floor(Math.log(bytes) / Math.log(1024))
  return (bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1) + ' ' + units[i]
}

function formatTokenCount(tokens: number): string {
  if (tokens >= 1000000) return `${(tokens / 1000000).toFixed(1)}M tok`
  if (tokens >= 1000) return `${(tokens / 1000).toFixed(1)}k tok`
  return `${tokens} tok`
}

function formatTime(isoString: string): string {
  if (!isoString) return ''
  try {
    const d = new Date(isoString)
    const mm = String(d.getMonth() + 1).padStart(2, '0')
    const dd = String(d.getDate()).padStart(2, '0')
    const hh = String(d.getHours()).padStart(2, '0')
    const mi = String(d.getMinutes()).padStart(2, '0')
    return `${mm}-${dd} ${hh}:${mi}`
  } catch {
    return isoString.slice(0, 16)
  }
}

// ============================================
// Lenis 平滑滚动（仅用于知识库列表和检索结果）
// ============================================

function initSmoothScroll(el: HTMLElement): void {
  try {
    const lenis = new Lenis({
      wrapper: el,
      content: el,
      duration: 1.2,
      easing: (t: number) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
      prevent: () => false,
    })
    function raf(time: number) {
      lenis.raf(time)
      requestAnimationFrame(raf)
    }
    requestAnimationFrame(raf)
  } catch (err) {
    console.warn('Lenis smooth scroll init failed:', err)
  }
}

// ============================================
// 启动
// ============================================

// 1. Three.js 3D 粒子流场背景
init3DBackground()

// 2. 面板切换交互
initPanels()

// 3. Lenis 平滑滚动（知识库列表 + 检索结果）
const docsListEl = document.getElementById('docs-list')
if (docsListEl) initSmoothScroll(docsListEl)
const searchResultsEl = document.getElementById('search-results')
if (searchResultsEl) initSmoothScroll(searchResultsEl)

// 4. 全局 resize 监听（Three.js + Live2D 自适应）
window.addEventListener('resize', onWindowResize)

// 5. Live2D 模型加载（异步）
initLive2D()
