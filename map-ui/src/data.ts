export type Topic = {
  id: string
  parent: string | null
  title: string
  example?: string | null
  x: number
  y: number
}
export type Platform = "telegram" | "youtube"
export type Mode = "all" | "exact" | "mirror"
export type Cell = {
  month: string
  platform: Platform
  mode: Mode
  partial: boolean
  total: number
  unassigned: number
  counts: Record<string, number>
}
export type Atlas = {
  formatVersion: number
  mapVersion: string
  method: "fixture" | "tfidf" | "minilm"
  coverage: "months" | "sample"
  series: Cell[]
  topics: Topic[]
} & (
  | { source: "synthetic" | "local", projectId: string, datasetId: string, runId: string }
  | { source: "aggregate" }
)
export interface DataSource { load(): Promise<Atlas> }

export const staticFiles: DataSource = {
  async load() {
    const embedded = document.querySelector("#offline-map")
    if (embedded) return JSON.parse(embedded.textContent || "")
    const response = await fetch(new URL("map.json", document.baseURI), { cache: "no-cache" })
    if (!response.ok) throw new Error("map.json")
    return response.json()
  },
}

export const modes = { all: "Все записи", exact: "Без точных копий", mirror: "С учётом зеркала" }
export const platforms = { telegram: "Telegram", youtube: "YouTube" }
export const methods = { fixture: "Сценарий демо", tfidf: "TF-IDF + KMeans", minilm: "MiniLM + KMeans" }
export const palette = ["#008977", "#5d60d7", "#de7043", "#2279bc", "#c29021", "#aa5b9b", "#56874a", "#b25263"]
export const fmt = (n: number) => n.toLocaleString("ru-RU")
export const decimal = (n: number) => n.toLocaleString("ru-RU", {minimumFractionDigits: 1, maximumFractionDigits: 1})
export function label(month: string, short = false) {
  const d = new Date(month + "-01T00:00:00Z")
  const text = d.toLocaleDateString("ru-RU", {
    timeZone: "UTC", month: short ? "short" : "long", year: short ? undefined : "numeric",
  }).replace(/ г\.$|\.$/, "")
  return text[0].toUpperCase() + text.slice(1)
}
export function count(row: Cell, topic: Topic, topics: Topic[]): number {
  return Object.hasOwn(row.counts, topic.id) ? row.counts[topic.id] : topics.reduce(
    (n, child) => n + (child.parent === topic.id ? row.counts[child.id] : 0), 0,
  )
}
export const share = (n: number, row: Cell) => row.total ? decimal(100 * n / row.total) + " %" : "Нет данных"
export function previous(series: Cell[], row: Cell) {
  const date = new Date(row.month + "-01T00:00:00Z")
  date.setUTCMonth(date.getUTCMonth() - 1)
  return series.find(c => c.month === date.toISOString().slice(0, 7))
}
