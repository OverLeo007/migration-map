import {binary, cached, json, yieldFrame} from "./blocks"
import {encode} from "./encoder"

const lexical = cached(async () => {
  const terms = await json<string[]>("terms")
  const dict = new Map(terms.map((word, i) => [word, i]))
  const idf = new Float32Array(await binary("idf"))
  const ptr = new Uint32Array(await binary("ptr"))
  const col = new Uint32Array(await binary("col"))
  const tf = new Float32Array(await binary("tf"))
  function queryVector(text: string, source?: number) {
    const v = new Float32Array(idf.length)
    if (source !== undefined) {
      for (let j = ptr[source]; j < ptr[source+1]; j++) v[col[j]] = tf[j]
    } else {
      const words: string[] = text.match(/[\p{L}\p{N}_]{2,}/gu) ?? []
      for (const term of [...words, ...words.slice(1).map((w,i) => words[i]+" "+w)]) {
        const pos = dict.get(term)
        if (pos !== undefined) v[pos]++
      }
      let sq = 0
      for (let i = 0; i < v.length; i++) if (v[i]) {
        v[i] = Math.fround(1 + Math.fround(Math.log(v[i]))) * idf[i]
        sq += v[i] * v[i]
      }
      if (sq) {
        const length = Math.sqrt(sq)
        for (let i = 0; i < v.length; i++) if (v[i]) v[i] /= length
      }
    }
    return (id: number) => {
      let dot = 0
      for (let j = ptr[id]; j < ptr[id+1]; j++)
        dot = Math.fround(dot + Math.fround(tf[j] * v[col[j]]))
      return dot
    }
  }
  return queryVector
})

const width = 384
const vectors = new Map<number,Float32Array>()
async function page(k: number) {
  if (!vectors.has(k)) vectors.set(k, new Float32Array(await binary("vectors-" + k, false)))
  return vectors.get(k)!
}

async function semantic(ids: number[], query: string, source: number | undefined, block: number) {
  const v = source === undefined ? await encode(query, block) :
    (await page(Math.floor(source / block))).slice(source % block * width, (source % block + 1) * width)
  // Group reads by page so the first retrieval stays responsive on large slices.
  const pages = new Set(ids.map(id => Math.floor(id / block)))
  let loaded = 0
  for (const k of pages) if (!vectors.has(k)) {
    await page(k)
    if (++loaded % 12 === 0) await yieldFrame()
  }
  return (id: number) => {
    const data = vectors.get(Math.floor(id / block))!, start = id % block * width
    let dot = 0
    for (let j = 0; j < width; j++) dot += v[j] * data[start+j]
    return Math.fround(dot)
  }
}

export async function rank(ids: number[], block: number, method = "minilm", query = "", source?: number) {
  const text = query.normalize("NFKC").replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g," ")
    .replace(/https?:\/\/\S+|www\.\S+/gi," ").trim().toLowerCase().replace(/ß/g, "ss").replace(/ς/g, "σ")
  if (source === undefined && !text) return []
  const lists: number[][] = [], depth = method === "hybrid" ? 50 : 5
  function top(score: (id: number) => number, positive: boolean) {
    const entries = ids.filter(id => id !== source).map(id => ({id, score: score(id)}))
    lists.push(entries.filter(r => !positive || r.score > 0)
      .sort((a,b) => b.score - a.score || a.id - b.id).slice(0,depth).map(r => r.id))
  }
  if (method !== "minilm") top((await lexical())(text, source), true)
  if (method !== "tfidf") top(await semantic(ids, text, source, block), false)
  if (lists.length === 1) return lists[0]
  const combined = new Map<number,number>()
  for (const list of lists) list.forEach((id, i) => combined.set(id, (combined.get(id) ?? 0) + 1 / (61 + i)))
  return Array.from(combined.keys()).sort((a,b) => combined.get(b)! - combined.get(a)! || a - b).slice(0,5)
}
