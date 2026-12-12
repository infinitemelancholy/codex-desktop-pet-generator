export type FetchResource = (url: string) => Promise<Response>

export interface AssetRef {
  url: URL
  sha256: string
}

export interface PetManifest {
  revision: string
  outfits: Map<string, { label: string; model: AssetRef; face?: number[]; expressions?: AssetRef }>
  actions: Map<string, { label: string; motion: AssetRef; fits: Map<string, AssetRef> }>
}

function object(value: unknown): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error('Expected an object in the pet manifest')
  }
  return value as Record<string, unknown>
}

function asset(value: unknown, manifestUrl: string): AssetRef {
  const { url, sha256 } = object(value)
  if (typeof url !== 'string' || !url || typeof sha256 !== 'string' || !/^[a-f\d]{64}$/i.test(sha256)) {
    throw new Error('Expected a resource URL and SHA-256 in the pet manifest')
  }
  return { url: new URL(url, manifestUrl), sha256: sha256.toLowerCase() }
}

export async function loadManifest(url: URL): Promise<PetManifest> {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`Manifest request failed (HTTP ${response.status})`)

  return parseManifest(await response.json(), response.url)
}

export function parseManifest(value: unknown, manifestUrl: string): PetManifest {
  const { version, revision, outfits, actions } = object(value)
  if (version !== 1 || typeof revision !== 'string' || !revision) {
    throw new Error('Expected a revision and pet manifest version 1')
  }

  const modelEntries = Object.entries(object(outfits)).map(([id, value]) => {
    const { label, model, face, expressions } = object(value)
    if (face !== undefined && (!Array.isArray(face) || face.length !== 9 ||
          face.some(v => !Number.isFinite(v) || v <= 0) || face[2] <= face[0])) {
      throw new Error('Expected the eye and mouth centres and radii in front texture pixels')
    }
    const paint = expressions === undefined ? undefined : asset(expressions, manifestUrl)
    return [id, { label: typeof label === 'string' ? label : id, model: asset(model, manifestUrl),
      face, expressions: paint }] as const
  })
  if (modelEntries.length === 0) throw new Error('The pet manifest has no outfits')

  const actionEntries = Object.entries(object(actions)).map(([id, value]) => {
    const { label, motion, fits } = object(value)
    const fitted = Object.entries(object(fits ?? {})).map(([outfit, ref]) => [outfit, asset(ref, manifestUrl)] as const)
    return [id, { label: typeof label === 'string' ? label : id, motion: asset(motion, manifestUrl), fits: new Map(fitted) }] as const
  })
  return { revision, outfits: new Map(modelEntries), actions: new Map(actionEntries) }
}

export async function loadAsset(ref: AssetRef, fetchResource: FetchResource): Promise<{ bytes: ArrayBuffer; sha256: string }> {
  const response = await fetchResource(ref.url.href)
  if (!response.ok) throw new Error(`Resource request failed (HTTP ${response.status}) for ${ref.url.pathname}`)
  const bytes = await response.arrayBuffer()
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')
  if (sha256 !== ref.sha256) throw new Error(`SHA-256 mismatch for ${ref.url.pathname}`)
  return { bytes, sha256 }
}
