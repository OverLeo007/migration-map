import type {Filters, Init, Options, Results} from "./Study"
import {binary, cached, json} from "./blocks"
import {rank} from "./search"

type Local = {
  version: string, frames: Record<string,number>, block: number, topics: Record<string,number[]>,
  threshold: number, size: number
}
export const initData = cached(() => json<Init & {local: Local}>("init"))
const records = cached(async () => ({
  labels: new Int32Array(await binary("labels")),
  questions: new Int32Array(await binary("questions")),
  distance: new Float32Array(await binary("distance")),
  qd: new Float32Array(await binary("qd")),
}))
const frames = new Map<string,Uint32Array>()

async function readString(kind: "raw" | "preview", id: number) {
  const {local} = await initData()
  const items = await json<string[]>(kind + "-" + Math.floor(id / local.block))
  return items[id % local.block]
}

// References address only this export, never source file offsets or author identifiers.
type Hit = {pos: number, idx: number}
function unpack(ref: string): Hit {
  const [pos,idx] = ref.split("/").map(Number)
  return {pos,idx}
}
export const revealText = (ref: string) => readString("raw", unpack(ref).pos)

export async function propose(ref: string, scope: string, target: string) {
  const {local} = await initData(), {labels} = await records(), {pos,idx} = unpack(ref)
  const old = labels[idx]
  const selector = scope === "occurrence" ? pos : scope === "text" ? idx : old
  localStorage.setItem(["migration-map", local.version, scope, selector].join("/"),
    JSON.stringify({scope, selector, old, target}))
}

export async function browse(f: Filters, options: Options): Promise<Results> {
  const start = performance.now()
  const {local,study} = await initData()
  const {labels,questions,distance,qd} = await records()
  const name = f.platform + "-" + f.month, n = local.frames[name]
  if (!frames.has(name)) frames.set(name, new Uint32Array(await binary(name)))
  const data = frames.get(name)!
  if (data.length !== 2*n || labels.length !== local.size) throw new Error("Invalid slice")
  const topics = local.topics[f.topic], mask = {all: 0, exact: 2, mirror: 1}[f.mode]
  const first = new Map<number,Hit>(), freq = new Map<number,number>()
  const reference = options.similar || options.copies
  const source = reference ? unpack(reference) : undefined
  let messages = 0, found = false
  let result: Hit[] = []
  for (let j = 0; j < n; j++) {
    const pos = data[j], bits = data[n+j], idx = bits >>> 2
    if (mask && !(bits & mask)) continue
    if (f.topic !== "*" && !topics.includes(labels[idx])) continue
    if (f.question != null && questions[idx] !== f.question) continue
    messages++
    freq.set(idx, (freq.get(idx) ?? 0) + 1)
    if (!first.has(idx)) first.set(idx, {pos,idx})
    if (source?.idx === idx) {
      if (source.pos === pos) found = true
      if (options.copies) result.push({pos,idx})
    }
  }
  if (source && !found) throw new Error("Selection changed")
  if (!options.copies) {
    if (options.similar || options.query?.trim()) {
      const ids = await rank([...first.keys()], local.block, options.method, options.query, source?.idx)
      result = ids.map(id => first.get(id)!)
    } else result = [...first.values()]
  }
  const offset = options.offset ?? 0
  const items = await Promise.all(result.slice(offset,offset+10).map(async ({pos,idx}) => {
    const pilot = f.platform === "telegram" && ["2025-10","2025-11"].includes(f.month) && labels[idx] === 3
    return {ref: pos + "/" + idx, preview: await readString("preview", idx), occurrences: freq.get(idx)!,
      cluster: labels[idx], question: pilot ? questions[idx] : null, distance: distance[idx], threshold: local.threshold,
      qDistance: pilot ? qd[idx] : null, qThreshold: study.threshold}
  }))
  return {items, messages, unique: freq.size, total: result.length, ms: Math.round(performance.now()-start)}
}
