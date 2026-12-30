import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import type { ComponentItem, DesignSpec, FinItem, Pose, Profile, Properties } from './types'

interface Props {
  profile: Profile | null
  properties: Properties | null
  pose?: Pose | null
  trajectory?: number[] | null
  simMode?: boolean
  fins?: FinItem[] | null
  components?: ComponentItem[] | null
  spec: DesignSpec
  importedGeo?: THREE.BufferGeometry | null
}

interface SceneState {
  renderer: THREE.WebGLRenderer
  scene: THREE.Scene
  camera: THREE.PerspectiveCamera
  controls: OrbitControls
  vehGroup: THREE.Group
  bodyMesh: THREE.Mesh
  capMesh: THREE.Mesh
  importedMesh: THREE.Mesh
  cgDot: THREE.Mesh
  cbDot: THREE.Mesh
  cpDot: THREE.Mesh
  labelGroup: THREE.Group
  finGroup: THREE.Group
  compGroup: THREE.Group
  propGroup: THREE.Group
  water: THREE.Mesh
  grid: THREE.GridHelper
  trail: THREE.Line
  observer: ResizeObserver
}

// NED (x ileri, y sancak, z asagi) -> sahne (X ileri, Y yukari, Z sancak)
const NED_TO_SCENE = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, -1, 0,
  0, 1, 0, 0,
  0, 0, 0, 1,
)

// Lathe cercevesi -> govde cercevesi: -120 derece (x,y,z,w sirasiyla)
const LATHE_TO_BODY = new THREE.Quaternion(-0.5, -0.5, -0.5, 0.5)

const tmpQuat = new THREE.Quaternion()
const tmpMatR = new THREE.Matrix4()
const tmpMatTotal = new THREE.Matrix4()

function buildBody(profile: Profile): THREE.BufferGeometry {
  const points: THREE.Vector2[] = []
  for (let i = 0; i < profile.x.length; i++) {
    points.push(new THREE.Vector2(Math.max(profile.r[i], 0), profile.x[i]))
  }
  const geo = new THREE.LatheGeometry(points, 72)
  geo.applyQuaternion(LATHE_TO_BODY)
  return geo
}

// Kanatcik planformi: taper (uc/kok) + sweep (geri supurme).
// Yerel cerceve design/mesh.py fin_box_mesh ile ayni: x = kordon (profil
// +x = burundan kuyruga), y = aciklik, z = normal. sweep > 0 -> uc kuyruga
// (yerel +x) kayar; 12 ucgen, tek 8-kose kapali prizma (BufferGeometry
// non-indexed -> facet normal = duz yuzey).
function buildFinGeometry(f: FinItem): THREE.BufferGeometry {
  const span = f.span_m
  const th = f.thickness_m ?? 0.002
  const rootHalf = f.chord_m / 2
  const tipHalf = Math.max((f.chord_m * (f.taper ?? 1)) / 2, 1e-6)
  const tipShift = span * Math.tan(((f.sweep_deg ?? 0) * Math.PI) / 180)
  const y0 = -span / 2
  const y1 = span / 2
  const z0 = -th / 2
  const z1 = th / 2
  const corners: [number, number, number][] = [
    [-rootHalf, y0, z0], [rootHalf, y0, z0],
    [tipShift - tipHalf, y1, z0], [tipShift + tipHalf, y1, z0],
    [-rootHalf, y0, z1], [rootHalf, y0, z1],
    [tipShift - tipHalf, y1, z1], [tipShift + tipHalf, y1, z1],
  ]
  const tris = [
    [4, 5, 7], [4, 7, 6], [0, 2, 3], [0, 3, 1],
    [1, 3, 7], [1, 7, 5], [0, 4, 6], [0, 6, 2],
    [2, 6, 7], [2, 7, 3], [0, 1, 5], [0, 5, 4],
  ]
  const pos = new Float32Array(tris.length * 9)
  let k = 0
  for (const t of tris) {
    for (const i of t) {
      pos[k++] = corners[i][0]
      pos[k++] = corners[i][1]
      pos[k++] = corners[i][2]
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.computeVertexNormals()
  return geo
}

function nedToScene(out: THREE.BufferAttribute, src: number[]) {
  const n = Math.floor(src.length / 3)
  const arr = out.array as Float32Array
  for (let i = 0; i < n; i++) {
    const x = src[3 * i]
    const y = src[3 * i + 1]
    const z = src[3 * i + 2]
    arr[3 * i] = x
    arr[3 * i + 1] = -z
    arr[3 * i + 2] = y
  }
  out.needsUpdate = true
}

/** Profil boyunca yaricap (m): en yakin istasyonlar arasinda dogrusal. */
function radiusAtX(profile: Profile, x: number): number {
  const n = profile.x.length
  if (n === 0) return 0
  if (x <= profile.x[0]) return profile.r[0]
  if (x >= profile.x[n - 1]) return profile.r[n - 1]
  for (let i = 1; i < n; i++) {
    if (profile.x[i] >= x) {
      const t = (x - profile.x[i - 1]) / (profile.x[i] - profile.x[i - 1] || 1)
      return profile.r[i - 1] + t * (profile.r[i] - profile.r[i - 1])
    }
  }
  return profile.r[n - 1]
}

/** Kamera her nereden bakarsa baksin okunur sticker etiket (canvas + Sprite). */
function makeLabelSprite(text: string, hex: string): THREE.Sprite {
  const canvas = document.createElement('canvas')
  canvas.width = 256
  canvas.height = 64
  const ctx = canvas.getContext('2d')
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.fillStyle = 'rgba(11, 18, 32, 0.82)'
    const r = 14
    ctx.beginPath()
    ctx.moveTo(r, 4)
    ctx.arcTo(252, 4, 252, 60, r)
    ctx.arcTo(252, 60, 4, 60, r)
    ctx.arcTo(4, 60, 4, 4, r)
    ctx.arcTo(4, 4, 252, 4, r)
    ctx.closePath()
    ctx.fill()
    ctx.strokeStyle = hex
    ctx.lineWidth = 4
    ctx.stroke()
    ctx.fillStyle = hex
    ctx.font = 'bold 30px ui-monospace, Consolas, monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 2)
  }
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  const mat = new THREE.SpriteMaterial({
    map: tex, transparent: true, depthTest: false, depthWrite: false,
  })
  const sprite = new THREE.Sprite(mat)
  sprite.renderOrder = 999
  return sprite
}

function disposeSprites(group: THREE.Group) {
  for (let i = group.children.length - 1; i >= 0; i--) {
    const ch = group.children[i] as THREE.Sprite
    group.remove(ch)
    const mat = ch.material as THREE.SpriteMaterial
    mat.map?.dispose()
    mat.dispose()
  }
}

export default function BodyViewer({ profile, properties, pose, trajectory, simMode, fins, components, spec, importedGeo }: Props) {
  const mountRef = useRef<HTMLDivElement>(null)
  const stateRef = useRef<SceneState | null>(null)
  const lastFitRef = useRef(0)
  const simModeRef = useRef(false)
  const [viewerReady, setViewerReady] = useState(false)
  const [meshError, setMeshError] = useState('')
  const [markers, setMarkers] = useState(false)
  const input = JSON.stringify(spec)

  useEffect(() => {
    const st = stateRef.current
    if (!st) return
    const group = st.propGroup
    for (let i = group.children.length - 1; i >= 0; i--) {
      const ch = group.children[i] as THREE.Mesh
      group.remove(ch); ch.geometry.dispose(); (ch.material as THREE.Material).dispose()
    }
    const ctrl = new AbortController()
    setMeshError('')
    fetch('/api/design/propulsion-mesh', {method:'POST', headers:{'Content-Type':'application/json'}, body:input, signal:ctrl.signal})
      .then(async res => { if (!res.ok) throw Error(); return await res.json() as { parts: {name:string;vertices:number[][];faces:number[][]}[] } })
      .then(({parts}) => {
        if (ctrl.signal.aborted) return
        for (const p of parts) {
          const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.Float32BufferAttribute(p.vertices.flat(),3)); geo.setIndex(p.faces.flat()); geo.computeVertexNormals()
          group.add(new THREE.Mesh(geo,new THREE.MeshStandardMaterial({color:p.name==='rotor'?0xac6634:0x75818a, metalness:.25, roughness:.56, side:THREE.DoubleSide})))
        }
      }).catch(() => { if (!ctrl.signal.aborted) setMeshError('Kıç montaj ağı yüklenemedi.') })
    return () => { ctrl.abort(); for (const ch of [...group.children]) { group.remove(ch); (ch as THREE.Mesh).geometry.dispose(); ((ch as THREE.Mesh).material as THREE.Material).dispose() } }
  }, [input, viewerReady])

  useEffect(() => {
    const mount = mountRef.current
    if (!mount) return

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0xffffff)
    scene.fog = new THREE.Fog(0xffffff, 4, 14)

    const camera = new THREE.PerspectiveCamera(38, 1, 0.01, 300)
    camera.position.set(1.1, 0.7, 1.2)

    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.05
    mount.appendChild(renderer.domElement)

    const hemi = new THREE.HemisphereLight(0x9fb8c8, 0x1b2733, 1.1)
    scene.add(hemi)
    const key = new THREE.DirectionalLight(0xffffff, 1.7)
    key.position.set(2.5, 3.0, 2.0)
    scene.add(key)
    const fill = new THREE.DirectionalLight(0x7fb4ff, 0.5)
    fill.position.set(-2.5, -1.0, 1.5)
    scene.add(fill)

    const group = new THREE.Group()
    scene.add(group)

    const vehGroup = new THREE.Group()
    vehGroup.quaternion.setFromRotationMatrix(NED_TO_SCENE)
    group.add(vehGroup)

    const axes = new THREE.AxesHelper(0.12)
    vehGroup.add(axes)

    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0x49b6d9,
      metalness: 0.25,
      roughness: 0.45,
      side: THREE.DoubleSide,
    })
    const bodyMesh = new THREE.Mesh(new THREE.BufferGeometry(), bodyMat)
    vehGroup.add(bodyMesh)

    const capMat = new THREE.MeshStandardMaterial({
      color: 0x2f8fb0,
      metalness: 0.2,
      roughness: 0.6,
      side: THREE.DoubleSide,
    })
    const capMesh = new THREE.Mesh(new THREE.BufferGeometry(), capMat)
    vehGroup.add(capMesh)

    // disaridan yuklenen STL govdesi (parametreli govdenin yerine gecer)
    const importedMat = new THREE.MeshStandardMaterial({
      color: 0xd97b5b,
      metalness: 0.2,
      roughness: 0.5,
      side: THREE.DoubleSide,
    })
    const importedMesh = new THREE.Mesh(new THREE.BufferGeometry(), importedMat)
    importedMesh.visible = false
    vehGroup.add(importedMesh)

    const dotGeo = new THREE.SphereGeometry(1, 20, 16)
    const cgDot = new THREE.Mesh(
      dotGeo,
      new THREE.MeshBasicMaterial({ color: 0xff4d4d }),
    )
    const cbDot = new THREE.Mesh(
      dotGeo,
      new THREE.MeshBasicMaterial({ color: 0x58a6ff }),
    )
    const cpDot = new THREE.Mesh(
      dotGeo,
      new THREE.MeshBasicMaterial({ color: 0xffa64d }),
    )
    vehGroup.add(cgDot, cbDot, cpDot)

    const labelGroup = new THREE.Group()
    const finGroup = new THREE.Group()
    const compGroup = new THREE.Group()
    const propGroup = new THREE.Group()
    vehGroup.add(labelGroup, finGroup, compGroup, propGroup)

    const waterGeo = new THREE.PlaneGeometry(200, 200)
    waterGeo.rotateX(-Math.PI / 2)
    const waterMat = new THREE.MeshStandardMaterial({
      color: 0x154a6e,
      transparent: true,
      opacity: 0.4,
      roughness: 0.9,
      metalness: 0,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
    const water = new THREE.Mesh(waterGeo, waterMat)
    water.position.y = 0
    water.visible = false
    group.add(water)

    const grid = new THREE.GridHelper(200, 80, 0x2e4a70, 0x1c2b45)
    const gridMats = Array.isArray(grid.material) ? grid.material : [grid.material]
    for (const gm of gridMats) {
      gm.transparent = true
      gm.opacity = 0.35
    }
    grid.position.y = 0.01
    grid.visible = false
    group.add(grid)

    const trailGeo = new THREE.BufferGeometry()
    trailGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array(0), 3),
    )
    const trailMat = new THREE.LineBasicMaterial({
      color: 0x58a6ff,
      transparent: true,
      opacity: 0.9,
    })
    const trail = new THREE.Line(trailGeo, trailMat)
    trail.visible = false
    group.add(trail)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = false
    controls.autoRotate = false
    controls.minDistance = 0.2
    controls.maxDistance = 60

    const resize = () => {
      const w = mount.clientWidth
      const h = mount.clientHeight
      if (w === 0 || h === 0) return
      renderer.setSize(w, h)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    resize()
    const observer = new ResizeObserver(resize)
    observer.observe(mount)

    // Dongu kimligi effect kapsaminda tutulur: cleanup SON planlanan kareyi
    // iptal eder. (Onceki halde yalnizca ilk kare iptal ediliyordu; dongu
    // unmount sonrasi da calismaya devam ediyordu — sekme degistirdikce
    // birikip GPU/CPU yiyordu.)
    let rafId = 0
    const animate = () => {
      if (simModeRef.current) {
        controls.target.lerp(vehGroup.position, 0.12)
        const want = Math.max(0.1, vehGroup.position.y + 1.2)
        camera.position.y += (want - camera.position.y) * 0.08
      }
      controls.update()
      renderer.render(scene, camera)
      rafId = requestAnimationFrame(animate)
    }
    rafId = requestAnimationFrame(animate)

    stateRef.current = {
      renderer, scene, camera, controls, vehGroup,
      bodyMesh, capMesh, importedMesh, cgDot, cbDot, cpDot,
      labelGroup, finGroup, compGroup, propGroup,
      water, grid, trail, observer,
    }
    setViewerReady(true)

    return () => {
      cancelAnimationFrame(rafId)
      observer.disconnect()
      controls.dispose()
      bodyMesh.geometry.dispose()
      bodyMat.dispose()
      capMesh.geometry.dispose()
      capMat.dispose()
      importedMesh.geometry.dispose()
      importedMat.dispose()
      cgDot.material.dispose()
      cbDot.material.dispose()
      cpDot.material.dispose()
      disposeSprites(labelGroup)
      dotGeo.dispose()
      waterGeo.dispose()
      waterMat.dispose()
      grid.geometry.dispose()
      gridMats.forEach((gm) => gm.dispose())
      trailGeo.dispose()
      trailMat.dispose()
      renderer.dispose()
      mount.removeChild(renderer.domElement)
      stateRef.current = null
    }
  }, [])

  useEffect(() => {
    const st = stateRef.current
    if (!st) return

    if (profile) {
      st.bodyMesh.geometry.dispose()
      st.bodyMesh.geometry = buildBody(profile)
      st.bodyMesh.geometry.computeBoundingSphere()

      const rEnd = profile.r[profile.r.length - 1]
      st.capMesh.geometry.dispose()
      if (rEnd > 1e-6) {
        const cap = new THREE.CircleGeometry(rEnd, 48)
        cap.rotateY(Math.PI / 2)
        cap.translate(profile.L, 0, 0)
        st.capMesh.geometry = cap
        st.capMesh.visible = true
      } else {
        st.capMesh.geometry = new THREE.BufferGeometry()
        st.capMesh.visible = false
      }

      const fit = profile.L * 1.15 + 0.25
      if (!lastFitRef.current) {
        lastFitRef.current = fit
        const dir = st.camera.position.clone().normalize()
        if (dir.lengthSq() < 1e-6) dir.set(0.7, 0.5, 0.8)
        st.camera.position.copy(dir.multiplyScalar(fit * 1.6))
        st.controls.target.set(profile.L / 2, 0, 0)
        st.controls.update()
      }
    }

    const s = profile ? Math.max(profile.L * 0.012, 0.005) : 0.006
    st.cgDot.scale.setScalar(s)
    st.cbDot.scale.setScalar(s)
    st.cpDot.scale.setScalar(s)
    if (properties) {
      const [cx, cy, cz] = properties.mass.cg_m
      st.cgDot.position.set(cx, cy, cz)
      const [bx, by, bz] = properties.mass.cb_m
      st.cbDot.position.set(bx, by, bz)
      st.cgDot.visible = true
      st.cbDot.visible = true
      const xcp = properties.stability?.xcp_pitch_m
      if (xcp != null && Number.isFinite(xcp)) {
        st.cpDot.position.set(xcp, 0, 0)
        st.cpDot.visible = true
      } else {
        st.cpDot.visible = false
      }

      // --- 3B sticker etiketler (CG / CB / CP) -------------------------
      // NED cercevesinde -z yukari yondur; etiketler govdenin hemen
      // uzerine (yanal yuzeye) oturur ve Sprite oldugu icin kameradan
      // her zaman okunur.
      disposeSprites(st.labelGroup)
      if (profile) {
        const L = profile.L
        const sw = Math.max(0.16 * L, 0.05)
        const sh = sw / 4
        const add = (text: string, hex: string, x: number) => {
          const r = radiusAtX(profile, x)
          const sp = makeLabelSprite(text, hex)
          sp.scale.set(sw, sh, 1)
          sp.position.set(x, 0, -(r + sh * 0.85))
          st.labelGroup.add(sp)
        }
        add(`CG ${properties.mass.cg_m[0].toFixed(3)} m`, '#ff4d4d', properties.mass.cg_m[0])
        add(`CB ${properties.mass.cb_m[0].toFixed(3)} m`, '#58a6ff', properties.mass.cb_m[0])
        if (xcp != null && Number.isFinite(xcp)) {
          add(`CP ${xcp.toFixed(3)} m`, '#ffa64d', xcp)
        }
      }
    } else {
      st.cgDot.visible = false
      st.cbDot.visible = false
      st.cpDot.visible = false
      disposeSprites(st.labelGroup)
    }
  }, [profile, properties])

  useEffect(() => {
    const st = stateRef.current
    if (!st) return
    const has = !!importedGeo
    st.bodyMesh.visible = !has
    const rEnd = profile && profile.r.length > 0
      ? profile.r[profile.r.length - 1] : 0
    st.capMesh.visible = !has && rEnd > 1e-6
    const next = importedGeo ?? new THREE.BufferGeometry()
    if (next !== st.importedMesh.geometry) {
      st.importedMesh.geometry.dispose()
      st.importedMesh.geometry = next
    }
    st.importedMesh.visible = has
  }, [importedGeo, profile])

  useEffect(() => {
    const st = stateRef.current
    if (!st) return
    const clear = (gr: THREE.Group) => {
      for (let i = gr.children.length - 1; i >= 0; i--) {
        const ch = gr.children[i] as THREE.Mesh
        gr.remove(ch)
        ch.geometry.dispose()
        ;(ch.material as THREE.Material).dispose()
      }
    }
    clear(st.finGroup)
    clear(st.compGroup)
    const cbX = properties?.geometry.cb_x_m
    if (cbX != null && fins && fins.length > 0) {
      const finMat = new THREE.MeshStandardMaterial({
        color: 0x7fd4a8, metalness: 0.15, roughness: 0.55,
        side: THREE.DoubleSide,
      })
      const ex = new THREE.Vector3(1, 0, 0)
      for (const f of fins) {
        const phi = ((f.phi_deg ?? 0) * Math.PI) / 180
        const sv = new THREE.Vector3(0, Math.sin(phi), Math.cos(phi))
        const nv = new THREE.Vector3(0, -Math.cos(phi), Math.sin(phi))
        const basis = new THREE.Matrix4().makeBasis(ex, sv, nv)
        const geo = buildFinGeometry(f)
        const mesh = new THREE.Mesh(geo, finMat.clone())
        mesh.quaternion.setFromRotationMatrix(basis)
        // buildFinGeometry is centered on the span midplane and its tapered
        // shape already places the volume centroid off that plane. Keep the
        // CAD placement at h_m; adding the centroid offset here would apply it
        // twice and disagree with the mesh/mass model.
        mesh.position.set(
          cbX - f.x_m,
          (f.h_m ?? 0) * sv.y,
          (f.h_m ?? 0) * sv.z,
        )
        st.finGroup.add(mesh)
      }
      finMat.dispose()
    }
    if (components && components.length > 0) {
      const compMat = new THREE.MeshStandardMaterial({
        color: 0xe0a458, metalness: 0.1, roughness: 0.6,
      })
      for (const c of components) {
        const s = 0.02 * Math.cbrt(Math.max(c.mass_kg, 0.05))
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(s, s, s), compMat.clone())
        mesh.position.set(c.x_m, c.y_m ?? 0, c.z_m ?? 0)
        st.compGroup.add(mesh)
      }
      compMat.dispose()
    }
  }, [fins, components, properties])

  useEffect(() => {
    const st = stateRef.current
    if (!st) return
    if (pose) {
      const [px, py, pz] = pose.p
      st.vehGroup.position.set(px, -pz, py)
      const [w, x, y, z] = pose.q
      tmpQuat.set(x, y, z, w).normalize()
      tmpMatR.makeRotationFromQuaternion(tmpQuat)
      tmpMatTotal.multiplyMatrices(NED_TO_SCENE, tmpMatR)
      st.vehGroup.quaternion.setFromRotationMatrix(tmpMatTotal)
    } else {
      st.vehGroup.position.set(0, 0, 0)
      st.vehGroup.quaternion.setFromRotationMatrix(NED_TO_SCENE)
    }
  }, [pose])

  useEffect(() => {
    simModeRef.current = !!simMode
    const st = stateRef.current
    if (!st) return
    st.water.visible = !!simMode
    st.grid.visible = !!simMode
    st.labelGroup.visible = !simMode && markers

    const fog = st.scene.fog
    if (fog instanceof THREE.Fog) {
      fog.near = simMode ? 12 : 4
      fog.far = simMode ? 60 : 14
    }

    if (trajectory && trajectory.length >= 6) {
      const n = Math.floor(trajectory.length / 3)
      st.trail.geometry.dispose()
      const geo = new THREE.BufferGeometry()
      geo.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(n * 3), 3),
      )
      nedToScene(geo.getAttribute('position') as THREE.BufferAttribute, trajectory)
      st.trail.geometry = geo
      st.trail.visible = !!simMode
    } else {
      st.trail.visible = false
    }
  }, [trajectory, simMode, markers])

  function inspect(view: string) {
    const st = stateRef.current; if (!st || !profile) return
    const stern = view === 'Kıç'; const dir = view === 'Yan' ? [0,0,1] : stern ? [1,0,0] : [.7,.42,1]
    st.controls.target.set(stern ? profile.L + .018 : profile.L/2,0,0)
    st.camera.position.copy(st.controls.target).add(new THREE.Vector3(...dir).normalize().multiplyScalar(stern ? Math.max(.25, spec.D_max*2.7) : profile.L*1.7/Math.min(1,st.camera.aspect)))
    st.controls.update()
  }
  return <><div className="viewer" ref={mountRef} />{!simMode && <div className="inspection-bar" aria-label="Görünüm denetimleri">{['Yan','Kıç','İzometrik'].map(v=><button type="button" key={v} onClick={()=>inspect(v)}>{v}</button>)}<label><input type="checkbox" checked={markers} onChange={e=>setMarkers(e.target.checked)} /> Merkez etiketleri</label>{meshError && <span role="alert">{meshError}</span>}</div>}</>
}
