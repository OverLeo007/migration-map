import { useEffect, useRef, useState } from "react"
import { ArrowDownRight, ArrowUpRight, ChevronLeft, ChevronRight, Fingerprint, MessageSquareText, Search, X } from "lucide-react"
import { fmt, label, modes, platforms, type Atlas, type Cell, type Mode } from "./data"
import type { Extension } from "./main"
import { Explorer, type Tree } from "./Tree"
import "./study.css"

type Contribution = {id:number, counts:number[], change:number, shares:(number|null)[], pp:number|null, flip:boolean}
type Slice = {rows:Contribution[], total:number[], topic:number[], pp:number|null}
type Stratum = {count:number[], rates:(number|null)[], pp:number|null, within:number|null, composition:number|null}
type Init = {
  atlas: Atlas, trees:Tree[], strata: Record<Mode, {pair:Stratum, other:Stratum}>,
  study:{terms:Record<string,{words:string[]}>, slices:Record<Mode,Slice>}
}
type Filters = Pick<Cell,"platform"|"month"|"mode"> & {topic:string, question:number|null}
type Options = {offset?:number, query?:string, method?:string, similar?:string, copies?:string}
type Item = {ref:string, preview:string, occurrences:number, cluster:number, question:number|null,
  distance:number, threshold:number, qDistance:number|null, qThreshold:number}
type Results = {items:Item[], messages:number, unique:number, total:number, ms:number}
const session = location.hash.slice(1)
async function request<T>(action:string, fields:object = {}):Promise<T> {
  const reply = await fetch("/api", {
    method:"POST", cache:"no-store", credentials:"omit", redirect:"error", referrerPolicy:"no-referrer",
    headers:{"Content-Type":"application/json","X-Local-Session":session},
    body:JSON.stringify({action,...fields}),
  })
  if (!reply.ok) throw new Error("local")
  return reply.json()
}

function num(v:number|null, digits=3, sign=true) {
  return v == null ? "Нет данных" : v.toLocaleString("ru-RU", {
    minimumFractionDigits:digits,maximumFractionDigits:digits,signDisplay:sign?"exceptZero":"auto",
  })
}
function pp(v:number|null) { return num(v) + (v==null?"":" п. п.") }
function topicName(c:number, atlas:Atlas) {
  return atlas.topics.find(t=>t.id === "t"+String(c).padStart(2,"0"))?.title ?? "Без темы"
}
function questionName(c:number, study:Init["study"]) {
  return c<0 ? "Без уточнения" : study.terms[c]?.words.slice(0,4).join(" · ") || "Группа "+(c+1)
}

function Record({item, filters, init, go, copies}:{
  item:Item, filters:Filters, init:Init, go:(o:Options)=>void, copies:boolean
}) {
  const [raw,setRaw] = useState("")
  const [notice,setNotice] = useState("")
  const [scope,setScope] = useState("occurrence")
  const [target,setTarget] = useState("")
  const [pending,setPending] = useState(false)
  const ref = item.ref
  async function reveal() {
    if (raw) { setRaw(""); return }
    setPending(true)
    try { setRaw((await request<{text:string}>("reveal",{filters,ref})).text) }
    catch { setNotice("Не удалось проверить исходный файл. Оригинал скрыт.") }
    finally { setPending(false) }
  }
  async function correct() {
    setPending(true)
    try {
      await request("propose",{filters,ref,scope,target})
      setNotice("Предложение записано для этой версии. Итоги карты сохранены.")
    } catch { setNotice("Не удалось записать предложение.") }
    finally { setPending(false) }
  }
  return <article className="record">
    <div className="recordHead"><b>{topicName(item.cluster,init.atlas)}</b>
      {item.question !== null && <span>{questionName(item.question,init.study)}</span>}
      {!copies && <button onClick={()=>go({copies:ref})}>Вхождения · {fmt(item.occurrences)}</button>}
    </div>
    <p className="message">{raw || item.preview}</p>
    <div className="recordActions">
      <button onClick={()=>go({similar:ref})}><Search size={15}/>Похожие</button>
      <button disabled={pending} onClick={reveal}><Fingerprint size={15}/>{raw?"Скрыть оригинал":"Показать оригинал"}</button>
    </div>
    <details>
      <summary>Основание и предложение правки</summary>
      <p>MiniLM и KMeans · расстояние до центра темы {num(item.distance,4,false)}
        {item.cluster<0?" выше порога ":" при пороге "}{num(item.threshold,4,false)}.</p>
      {item.qDistance !== null && <p>Опытная группа · расстояние {num(item.qDistance,4,false)}
        {item.question === -1?" выше порога ":" при пороге "}{num(item.qThreshold,4,false)}.</p>}
      <div className="recordActions">
        <select aria-label="Область правки" value={scope} onChange={e=>setScope(e.target.value)}>
          <option value="occurrence">Только это вхождение</option><option value="text">Все вхождения текста</option>
          <option value="node">Весь узел темы</option>
        </select>
        <select aria-label="Новая подтема" value={target} onChange={e=>setTarget(e.target.value)}>
          <option value="">Выберите подтему</option>
          {init.atlas.topics.filter(t=>t.parent && t.title !== topicName(item.cluster,init.atlas)).map(t=>
            <option key={t.id} value={t.id}>{t.title}</option>)}
          {item.cluster>=0 && <option value="unassigned">Без темы</option>}
        </select>
        <button disabled={!target||pending} onClick={correct}>Записать предложение</button>
      </div>
    </details>
    {notice && <small role="status">{notice}</small>}
  </article>
}

function Messages({initial, init, close}:{initial:Filters,init:Init,close:()=>void}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [filters,setFilters] = useState(initial)
  const [query,setQuery] = useState("")
  const [method,setMethod] = useState("minilm")
  const [history,setHistory] = useState<Options[]>([{}])
  const [result,setResult] = useState<Results>()
  const [failed,setFailed] = useState(false)
  const opts = history.at(-1)!
  const offset = opts.offset || 0
  useEffect(()=>{
    const d = dialog.current!
    d.showModal()
    return ()=>d.close()
  },[])
  useEffect(()=>{
    let live = true
    setResult(undefined)
    setFailed(false)
    request<Results>("browse",{filters,options:opts}).then(r=>{
      if (live) { setResult(r); dialog.current?.scrollTo(0,0) }
    }).catch(()=>{if(live)setFailed(true)})
    return ()=>{live=false}
  },[filters,opts])
  function go(o:Options) { setHistory([...history,{method,...o}]) }
  function page(delta:number) { setHistory([...history.slice(0,-1),{...opts,offset:offset+delta}]) }
  function change(topic:string) {
    setFilters({...initial,topic:topic==="current"?initial.topic:topic,question:topic==="current"?initial.question:null})
    setHistory([{}])
    setQuery("")
  }
  return <dialog ref={dialog} className="messages" aria-label="Локальные сообщения" onCancel={close}>
    <div className="studyHead">
      <div><small>{platforms[filters.platform]} · {label(filters.month)} · {modes[filters.mode]}</small>
        <h2>{opts.copies?"Вхождения текста":opts.similar?"Похожие сообщения":opts.query?"Результаты поиска":"Примеры сообщений"}</h2></div>
      <button autoFocus onClick={close} aria-label="Вернуться к карточке"><X size={21}/></button>
    </div>
    <p>Локальный просмотр. Личные сведения скрываются автоматически. Оригинал может содержать личные данные.</p>
    <form className="studySearch" onSubmit={e=>{e.preventDefault(); if(query.trim())go({query})}}>
      <select aria-label="Где искать" defaultValue="current" onChange={e=>change(e.target.value)}>
        <option value="current">{initial.question!==null ? questionName(initial.question,init.study):
          init.atlas.topics.find(t=>t.id===initial.topic)?.title}</option>
        {initial.question!==null && <option value="t03">Вся подтема</option>}
        <option value="*">Все сообщения месяца</option>
        <option value="unassigned">Без темы</option>
      </select>
      <select aria-label="Метод поиска" value={method} onChange={e=>setMethod(e.target.value)}>
        <option value="minilm">MiniLM</option><option value="tfidf">TF-IDF</option><option value="hybrid">По двум спискам</option>
      </select>
      <input type="search" autoComplete="off" spellCheck={false} aria-label="Запрос" value={query} maxLength={300}
        onChange={e=>setQuery(e.target.value)} placeholder="Введите вопрос"/>
      <button className="primary" disabled={!query.trim()}><Search size={17}/>Найти</button>
    </form>
    <div className="recordActions">
      {history.length>1 && <button onClick={()=>setHistory(history.slice(0,-1))}><ChevronLeft size={16}/>К списку</button>}
      <button onClick={close}>К карточке</button>
      {result && <small role="status">{fmt(result.messages)} сообщений · {fmt(result.unique)} разных текстов · {result.ms} мс на сервере</small>}
    </div>
    {failed ? <p role="alert">Запрос недоступен. Проверьте локальный запуск и фильтры.</p> :
      !result ? <p role="status">Идёт поиск. Первый запуск загружает модель с диска.</p> :
      !result.items.length ? <p>Нет подходящих сообщений.</p> : <>
        {result.items.map(item=><Record key={item.ref} {...{item,filters,init,go}} copies={!!opts.copies}/>)}
        {result.total>10 && <div className="recordActions">
          <button disabled={offset===0} onClick={()=>page(-10)}><ChevronLeft size={16}/>Назад</button>
          <span>{offset+1}–{offset+result.items.length} из {fmt(result.total)}</span>
          <button disabled={offset+10>=result.total} onClick={()=>page(10)}>Далее<ChevronRight size={16}/></button>
        </div>}
      </>}
  </dialog>
}

function Questions({init,row,open,setMode}:{init:Init,row:Cell,open:(q:number|null)=>void,setMode:(m:Mode)=>void}) {
  const {study,strata} = init
  const slice = study.slices[row.mode]
  return <>
    <div className="studyCompare">
      {(["all","mirror"] as const).map(m=>
        <button key={m} aria-pressed={row.mode===m} onClick={()=>setMode(m)}>
          <span>{modes[m]}<small>{study.slices[m].topic.map(fmt).join(" → ")} сообщений</small></span>
          <b>{pp(study.slices[m].pp)}</b>
        </button>)}
    </div>
    <div className="explain"><span>Вклад равен разности долей группы среди всех сообщений Telegram. Знак отмечен до округления.</span>
      <span>Примеры за {row.month.endsWith("10")?"октябрь":"ноябрь"} · {modes[row.mode]}</span></div>
    <div className="tableWrap" tabIndex={0}>
      <table className="questions">
        <thead><tr><th>Характерные слова</th><th>Октябрь</th><th>Ноябрь</th><th>Изменение</th><th>Вклад, п. п.</th><th>Примеры</th></tr></thead>
        <tbody>{slice.rows.map(r=><tr key={r.id} data-question={r.id}>
          <th scope="row">{questionName(r.id,study)}{r.flip && <small className="flip">Смена знака</small>}</th>
          {r.counts.map((v,i)=><td key={i} data-label={i?"Ноябрь":"Октябрь"}>{fmt(v)}<small>{r.shares[i]==null?"Нет данных":num(r.shares[i],1,false)+" % подтемы"}</small></td>)}
          <td data-label="Изменение">{num(r.change,0)}</td>
          <td data-label="Вклад, п. п."><span className={r.pp!=null && r.pp>0?"gain":"loss"}>{!!r.pp && (r.pp>0?<ArrowUpRight size={15}/>:<ArrowDownRight size={15}/>)}{num(r.pp)}</span></td>
          <td><button onClick={()=>open(r.id)}>Открыть<span className="mobileOnly">примеры</span> <ChevronRight size={14}/></button></td>
        </tr>)}</tbody>
        <tfoot><tr><th>Вся подтема</th>{slice.topic.map((n,i)=><td key={i} data-label={i?"Ноябрь":"Октябрь"}>{fmt(n)}<small>из {fmt(slice.total[i])}</small></td>)}
          <td data-label="Изменение">{num(slice.topic[1]-slice.topic[0],0)}</td><td data-label="Вклад, п. п.">{num(slice.pp)}</td><td><button onClick={()=>open(null)}>Все<span className="mobileOnly">сообщения</span></button></td></tr></tfoot>
      </table>
    </div>
    <details><summary>Как меняется вклад пары групп и остальных обсуждений</summary>
      {(["pair","other"] as const).map(k=>{
        const s=strata[row.mode][k]
        return <p key={k}><b>{k==="pair"?"Пара групп":"Остальные группы"} · {pp(s.pp)}.</b> Число сообщений {s.count.join(" → ")}.
          Доля внутри части {s.rates.map(v=>v==null?"нет данных":num(v,3,false)+" %").join(" → ")}.
          Изменение доли даёт {pp(s.within)}, изменение веса части даёт {pp(s.composition)}.</p>
      })}
      <p>При объединении возможного зеркала меняется и знаменатель. Происхождение совпадений неизвестно. Вклады объясняют изменение показателя. Мотивы участников по ним установить нельзя.</p>
    </details>
  </>
}

export async function loadStudy() {
  const init = await request<Init>("init")
  const Study:Extension = ({row,selected,setMode})=>{
    const [active,show] = useState<Filters>()
    const {platform,month,mode}=row
    const pilot = platform==="telegram" && selected.id==="t03" && ["2025-10","2025-11"].includes(month)
    function open(question:number|null) {show({platform,month,mode,topic:selected.id,question})}
    return <>
      <section className="panel study" id="study" aria-label="Локальное исследование">
        <div className="studyHead">
          <div><small>{pilot?"Октябрь → ноябрь 2025 · Опытное разбиение":"Локальный поиск"}</small>
            <h2>{pilot?"Что изменило долю подтемы":selected.title}</h2></div>
          <button className="primary" onClick={()=>open(null)}><MessageSquareText size={17}/>Все сообщения темы</button>
        </div>
        {pilot && <>
          <p>Группы KMeans · {Object.keys(init.study.terms).length}. Остаток показан отдельно. Совпадение задач внутри групп ещё предстоит проверить.</p>
          <Questions {...{init,row,open,setMode}}/>
        </>}
        {active && <Messages initial={active} init={init} close={()=>show(undefined)}/>}
      </section>
      {init.trees.length>0 && <Explorer trees={init.trees} row={row}/>}
    </>
  }
  return {data:init.atlas,Study}
}
