import { useState } from "react"
import { ArrowLeft, ChevronRight } from "lucide-react"
import { fmt, label, platforms, modes, type Cell } from "./data"

type Node = {id:string, title:string, parent:string|null, cluster:number|null}
export type Tree = {formatVersion:2, version:string, title:string, nodes:Node[],
  leafNumbers?:Record<string,number>,
  series:(Cell & {residual:Record<string,number>})[]}

function Branches({tree,row}:{tree:Tree,row:Cell}) {
  const [trail, move] = useState<string[]>([])
  const [renamed, rename] = useState<Record<string,string>>({})
  const [query, search] = useState("")
  const [title, edit] = useState("")
  const nodes = new Map(tree.nodes.map(t=>[t.id,t]))
  const node = nodes.get(trail.at(-1) || "")
  const caption = (n:Node)=>renamed[n.id] || n.title
  const cell = tree.series.find(c=>c.platform===row.platform && c.mode===row.mode && c.month===row.month)
  if (!cell) return <p>Нет данных для выбранных фильтров.</p>
  const visible = tree.nodes.filter(t=>query.trim()?caption(t).toLowerCase().includes(query.trim().toLowerCase()):t.parent===(node?.id??null))
    .sort((a,b)=>cell.counts[b.id]-cell.counts[a.id] || a.id.localeCompare(b.id))
  function open(t:Node) {
    const next = [t.id]
    let parent = t.parent
    while (parent) { next.unshift(parent); parent=nodes.get(parent)!.parent }
    move(next)
    search("")
    edit("")
  }
  function back(depth:number) {move(trail.slice(0,depth)); search(""); edit("")}
  return <>
    <p>Охват в этом срезе · <b>{cell.total ? (100*(cell.total-cell.unassigned)/cell.total).toLocaleString("ru-RU",{maximumFractionDigits:1})+" %" : "Нет данных"}</b>
      {" "}· {fmt(cell.total-cell.unassigned)} из {fmt(cell.total)} сообщений</p>
    <div className="recordActions trail">
      <button onClick={()=>back(0)}>Все темы</button>
      {trail.map((id,i)=><button onClick={()=>back(i+1)} key={id}><ChevronRight size={14}/>{caption(nodes.get(id)!)}</button>)}
    </div>
    <div className="recordActions">
      {!!node && <button onClick={()=>back(-1)}><ArrowLeft size={16}/>Назад</button>}
      <input type="search" value={query} onChange={e=>search(e.target.value)} aria-label="Найти в дереве" placeholder="Найти в дереве"/>
      <b>{node?fmt(cell.counts[node.id]):fmt(cell.total)} сообщений</b>
      {node && tree.leafNumbers?.[node.id] && <b className="leafNumber">Номер группы · {tree.leafNumbers[node.id]}</b>}
      <span>{node?"Без уточнения":"Без темы"} · {fmt(node?cell.residual[node.id]:cell.unassigned)}</span>
    </div>
    {node && <form className="recordActions" onSubmit={e=>{e.preventDefault(); if(title.trim())rename({...renamed,[node.id]:title.trim()}); edit("")}}>
      <input aria-label="Название узла" placeholder={caption(node)} value={title} onChange={e=>edit(e.target.value)} maxLength={70}/>
      <button disabled={!title.trim()}>Переименовать в этом сеансе</button>
    </form>}
    <div className="branches">
      {visible.map(t=><button key={t.id} onClick={()=>open(t)}>
        <span>{caption(t)}</span><b>{fmt(cell.counts[t.id])}</b><ChevronRight size={14}/>
      </button>)}
    </div>
    {!visible.length && <p>{query?"Совпадений нет":node?"Конечная группа":"Устойчивые группы не найдены"}</p>}
  </>
}

export function Explorer({trees,row}:{trees:Tree[],row:Cell}) {
  const [pos,select] = useState(0)
  const tree = trees[pos]
  return <section className="panel study" aria-label="Автоматическая карта">
    <div className="studyHead"><div><small>Опытная карта · Те же фильтры</small><h2>Навигация по темам</h2></div>
      <select aria-label="Вид дерева" value={pos} onChange={e=>select(Number(e.target.value))}>
        {trees.map((t,i)=><option value={i} key={t.version}>{t.title}</option>)}
      </select>
    </div>
    <p>{platforms[row.platform]} · {label(row.month)} · {modes[row.mode]} · версия {tree.version}</p>
    <p>В пределах PCA или UMAP список и два дерева используют одни и те же листья HDBSCAN. Варианты EOM выделяют свои группы. Связи и названия требуют проверки. Фильтры меняются в верхней части карты.</p>
    <Branches tree={tree} row={row} key={tree.version}/>
  </section>
}
