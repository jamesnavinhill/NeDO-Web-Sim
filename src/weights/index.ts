import { parseNedoWeights, type ParsedNedoWeights } from '../core/weights.ts';

// Vite library mode inlines assets by default, ignoring assetsInlineLimit.
// Explicitly keep all checkpoint binaries separately fetchable on demand.

export const WEIGHTS_2026_12_08_FP32_URL = new URL(
  '../../assets/weights/nedo-2026-12-08.fp32.nedw?no-inline',
  import.meta.url,
);

export const WEIGHTS_2026_12_08_FP16_URL = new URL(
  '../../assets/weights/nedo-2026-12-08.fp16.nedw?no-inline',
  import.meta.url,
);

export const WEIGHTS_2026_12_05_FP32_URL = new URL(
  '../../assets/weights/nedo-2026-12-05.fp32.nedw?no-inline',
  import.meta.url,
);

export const WEIGHTS_2026_12_05_FP16_URL = new URL(
  '../../assets/weights/nedo-2026-12-05.fp16.nedw?no-inline',
  import.meta.url,
);

export const DEFAULT_WEIGHTS_FP32_URL = WEIGHTS_2026_12_05_FP32_URL;
export const DEFAULT_WEIGHTS_FP16_URL = WEIGHTS_2026_12_05_FP16_URL;

export const RIGID_WEIGHTS_FP32_URL = new URL(
  '../../assets/weights/nedo-rigid-pr8.fp32.nedw?no-inline',
  import.meta.url,
);

export const RIGID_WEIGHTS_FP16_URL = new URL(
  '../../assets/weights/nedo-rigid-pr8.fp16.nedw?no-inline',
  import.meta.url,
);

export const LOCAL_DEFORMABLE_WEIGHTS_FP32_URL = new URL(
  '../../assets/weights/nedo-deformable-local-pr8.fp32.nedw?no-inline',
  import.meta.url,
);

export const LOCAL_DEFORMABLE_WEIGHTS_FP16_URL = new URL(
  '../../assets/weights/nedo-deformable-local-pr8.fp16.nedw?no-inline',
  import.meta.url,
);

let _cached08Fp32: Promise<ParsedNedoWeights> | null = null;
let _cached08Fp16: Promise<ParsedNedoWeights> | null = null;
let _cached05Fp32: Promise<ParsedNedoWeights> | null = null;
let _cached05Fp16: Promise<ParsedNedoWeights> | null = null;
let _cachedRigidFp32: Promise<ParsedNedoWeights> | null = null;
let _cachedRigidFp16: Promise<ParsedNedoWeights> | null = null;
let _cachedLocalDefFp32: Promise<ParsedNedoWeights> | null = null;
let _cachedLocalDefFp16: Promise<ParsedNedoWeights> | null = null;

async function fetchOrReadUrl(url: URL): Promise<ArrayBuffer> {
  if (url.protocol === 'file:') {
    // Node.js / Vitest path (dynamic specifier keeps browser bundlers clean)
    const fsModule = 'node:fs/promises';
    const fs = (await import(/* @vite-ignore */ fsModule)) as {
      readFile: (path: URL) => Promise<Uint8Array>;
    };
    const buf = await fs.readFile(url);
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch bundled NeDO weights (${url.href}): HTTP ${resp.status}`);
  }
  return resp.arrayBuffer();
}

/**
 * Load and validate the bundled `2026-12-08` pretrained NeDO deformable checkpoint (Apache-2.0).
 * Benchmarks 1.5–3.5× lower gradient RMS than `2026-12-05` across cloth, soft bodies, and
 * animated deformable bodies at identical compute cost.
 */
export function loadWeights20261208(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cached08Fp16) {
      _cached08Fp16 = fetchOrReadUrl(WEIGHTS_2026_12_08_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cached08Fp16;
  }
  if (!_cached08Fp32) {
    _cached08Fp32 = fetchOrReadUrl(WEIGHTS_2026_12_08_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cached08Fp32;
}

/**
 * Load and validate the legacy `2026-12-05` pretrained NeDO deformable checkpoint (Apache-2.0).
 */
export function loadWeights20261205(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cached05Fp16) {
      _cached05Fp16 = fetchOrReadUrl(WEIGHTS_2026_12_05_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cached05Fp16;
  }
  if (!_cached05Fp32) {
    _cached05Fp32 = fetchOrReadUrl(WEIGHTS_2026_12_05_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cached05Fp32;
}

/**
 * Load and validate the default bundled pretrained NeDO deformable checkpoint (`2026-12-05`, Apache-2.0).
 * Cached after first load. Works in browsers (Vite/Rollup/Webpack/ESM) and Node.js.
 */
export function loadDefaultWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  return loadWeights20261205(dtype);
}

/**
 * Load and validate the bundled pretrained `NeDORigid` checkpoint (Newton Neural PR #8, Apache-2.0).
 * Rigid-body & articulation optimizer (455,048 params: 1.74 MiB FP32 / 889 KiB FP16).
 */
export function loadRigidWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cachedRigidFp16) {
      _cachedRigidFp16 = fetchOrReadUrl(RIGID_WEIGHTS_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cachedRigidFp16;
  }
  if (!_cachedRigidFp32) {
    _cachedRigidFp32 = fetchOrReadUrl(RIGID_WEIGHTS_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cachedRigidFp32;
}

/**
 * Load and validate the optional local-frame isotropic `NeDODeformable` checkpoint
 * (Newton Neural PR #8, Apache-2.0, 113,380 params).
 */
export function loadLocalDeformableWeights(dtype: 'fp32' | 'fp16' = 'fp32'): Promise<ParsedNedoWeights> {
  if (dtype === 'fp16') {
    if (!_cachedLocalDefFp16) {
      _cachedLocalDefFp16 = fetchOrReadUrl(LOCAL_DEFORMABLE_WEIGHTS_FP16_URL).then((buf) => parseNedoWeights(buf));
    }
    return _cachedLocalDefFp16;
  }
  if (!_cachedLocalDefFp32) {
    _cachedLocalDefFp32 = fetchOrReadUrl(LOCAL_DEFORMABLE_WEIGHTS_FP32_URL).then((buf) => parseNedoWeights(buf));
  }
  return _cachedLocalDefFp32;
}
