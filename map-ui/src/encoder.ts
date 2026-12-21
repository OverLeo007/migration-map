// Forward pass for the pinned multilingual MiniLM checkpoint, batch size one.
// Keep all parameters in float32. Decode only the vocabulary pages used in a query.
import {binary, cached, json, yieldFrame} from "./blocks"

type Vector = Float32Array
type Tokens = {vocab: [string,number][], layers: number, limit: number, eps: number}
const width = 384, head = 32
const model = cached(async () => {
  const {vocab, layers, limit, eps} = await json<Tokens>("tokenizer")
  const dict = new Map<string, number>()
  let max = 0, penalty = 0
  vocab.forEach(([word, score], id) => {
    dict.set(word, id)
    max = Math.max(max, word.length)
    penalty = Math.min(penalty, score - 10)
  })
  // Unigram segmentation maximizes the sum of the subword log probabilities.
  function tokenize(query: string) {
    const ids = [0]
    for (const word of query.split(/\s+/)) {
      const chars = Array.from("▁" + word)
      const n = chars.length
      const scores = new Float64Array(n + 1).fill(-Infinity)
      const parent = new Int32Array(n + 1), token = new Int32Array(n + 1)
      scores[0] = 0
      for (let i = 0; i < n; i++) {
        let piece = ""
        for (let j = i + 1; j <= n && j <= i + max; j++) {
          piece += chars[j-1]
          const id = dict.get(piece)
          if (id == null && j !== i+1) continue
          const score = scores[i] + (id == null ? penalty : vocab[id][1])
          if (score > scores[j]) {
            scores[j] = score
            parent[j] = i
            token[j] = id ?? 3
          }
        }
      }
      const parts: number[] = []
      for (let j = n; j > 0; j = parent[j]) {
        if (token[j] !== 3 || parts.at(-1) !== 3) parts.push(token[j])
      }
      ids.push(...parts.reverse())
      if (ids.length >= limit - 1) break
    }
    return [...ids.slice(0, limit - 1), 2]
  }
  const offsets = await json<Record<string, [number,number]>>("weights")
  const params = new Float32Array(Math.max(...Object.values(offsets).map(pair => pair[1])))
  for (let i = 0, start = 0; start < params.length; i++) {
    const part = new Float32Array(await binary("layer-" + i, false))
    params.set(part, start)
    start += part.length
    if (i % 5 === 0) await yieldFrame()
  }
  const get = (name: string) => params.subarray(...offsets[name])
  function norm(name: string, rows: Vector[], residual?: Vector[]) {
    const gamma = get(name + ".LayerNorm.weight"), beta = get(name + ".LayerNorm.bias")
    rows.forEach((v, i) => {
      let sum = 0, sq = 0
      for (let j = 0; j < width; j++) {
        if (residual) v[j] += residual[i][j]
        sum += v[j]
        sq += v[j] * v[j]
      }
      const mean = sum / width, scale = 1 / Math.sqrt(sq / width - mean * mean + eps)
      for (let j = 0; j < width; j++) v[j] = (v[j] - mean) * scale * gamma[j] + beta[j]
    })
    return rows
  }
  function linear(name: string, rows: Vector[]) {
    const w = get(name + ".weight"), b = get(name + ".bias")
    return rows.map(v => {
      const out = new Float32Array(b.length)
      for (let i = 0, k = 0; i < b.length; i++) {
        let sum = b[i]
        for (let j = 0; j < v.length; j++) sum += v[j] * w[k++]
        out[i] = sum
      }
      return out
    })
  }
  return {tokenize, get, norm, linear, layers}
})

function attention(q: Vector[], k: Vector[], v: Vector[]) {
  const scores = new Float64Array(q.length)
  return q.map(query => {
    const result = new Float32Array(width)
    for (let h = 0; h < width; h += head) {
      let maximum = -Infinity, total = 0
      for (let i = 0; i < k.length; i++) {
        let dot = 0
        for (let j = h; j < h+head; j++) dot += query[j] * k[i][j]
        scores[i] = dot / Math.sqrt(head)
        maximum = Math.max(maximum, scores[i])
      }
      for (let i = 0; i < k.length; i++) total += scores[i] = Math.exp(scores[i] - maximum)
      for (let j = h; j < h+head; j++) {
        let sum = 0
        for (let i = 0; i < v.length; i++) sum += scores[i] * v[i][j]
        result[j] = sum / total
      }
    }
    return result
  })
}

// GELU via the normal CDF (Abramowitz and Stegun 26.2.17).
function gelu(x: number) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x))
  const p = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
  const tail = Math.exp(-x*x/2) * p / Math.sqrt(2 * Math.PI)
  return x * (x < 0 ? tail : 1 - tail)
}

export async function encode(query: string, block: number) {
  const {get, tokenize, layers, norm, linear} = await model()
  const position = get("embeddings.position_embeddings.weight"), type = get("embeddings.token_type_embeddings.weight")
  const ids = tokenize(query), pages = new Map<number,Vector>()
  const rows = []
  for (const id of ids) {
    const page = Math.floor(id / block)
    if (!pages.has(page)) pages.set(page, new Float32Array(await binary("words-" + page, false)))
    const words = pages.get(page)!, v = new Float32Array(width)
    for (let j = 0; j < width; j++) v[j] = words[id % block * width + j] + type[j] + position[rows.length * width + j]
    rows.push(v)
  }
  let x = norm("embeddings", rows)
  for (let i = 0; i < layers; i++) {
    const prefix = "encoder.layer." + i + "."
    const att = prefix + "attention."
    const v = attention(linear(att+"self.query", x), linear(att+"self.key", x), linear(att+"self.value", x))
    const y = norm(att+"output", linear(att+"output.dense", v), x)
    const hidden = linear(prefix+"intermediate.dense", y)
    for (const row of hidden) for (let j = 0; j < row.length; j++) row[j] = gelu(row[j])
    x = norm(prefix+"output", linear(prefix+"output.dense", hidden), y)
    await yieldFrame()
  }
  const pooled = new Float32Array(width)
  for (const v of x) for (let j = 0; j < width; j++) pooled[j] += v[j]
  const length = Math.hypot(...pooled)
  return pooled.map(z => z / length)
}
