import { useRef, useState, type ComponentType } from "react"
import { createRoot } from "react-dom/client"
import { BookOpen, CalendarDays, Check, ChevronDown, ChevronLeft, ChevronRight, RotateCcw, Search, Send, Video, X } from "lucide-react"
import { methods, modes, platforms, fmt, label, palette, type Atlas, type Cell, type Mode, type Platform, type Topic } from "./data"
import { Islands } from "./Islands"
import { Details } from "./Details"
import "./style.css"
import { loadStudy } from "./Study"

function Brand() {
  return <div className="brand">
    <svg viewBox="0 0 42 42" width="38" height="38" aria-hidden="true">
      <rect x="1" y="1" width="40" height="40" rx="13" fill="#163a3c" />
      {[1,.73,.46,.2].map((s, i) => <path key={s} transform={"translate(21 21) scale(" + s + ")"} d="M-14 3C-15-4-9-7-6-11C-1-18 12-15 13-7C14 0 9 10 2 13C-6 17-13 12-14 3Z"
        fill="none" stroke={i < 2 ? "#96dfbf" : "#f4e3a8"} strokeWidth={1.5/s}/>)}
    </svg>
    <span>Migration Map</span>
  </div>
}

function Lookup({ topics, open }: {topics: Topic[], open(t: Topic): void}) {
  const [query, set] = useState("")
  const matches = topics.filter(t => t.title.toLowerCase().includes(query.trim().toLowerCase()))
  function choose(t: Topic) { set(""); open(t) }
  return <div className="lookup" onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget)) set("") }}>
    <Search size={17} aria-hidden="true"/>
    <input placeholder="Найти тему" aria-label="Найти тему" value={query} onChange={e => set(e.target.value)}
      onKeyDown={e => {
        if (e.key === "Escape" && query) { set(""); e.stopPropagation() }
        if (e.key === "Enter" && matches.length) choose(matches[0])
      }}/>
    {query.trim() && <div className="results">
      {matches.length === 0 && <span>Таких тем нет</span>}
      {matches.map(t => <button key={t.id} onClick={() => choose(t)}>
        {t.title}<small>{topics.find(p => p.id === t.parent)?.title || "Область"}</small>
      </button>)}
    </div>}
  </div>
}

function About({data}: {data: Atlas}) {
  const ref = useRef<HTMLDialogElement>(null)
  return <>
    <button className="textbtn" onClick={() => ref.current?.showModal()}><BookOpen size={17}/>Как читать карту</button>
    <dialog aria-label="Как читать карту" ref={ref} onClick={e => {if (e.target === e.currentTarget) ref.current?.close()}}>
      <div className="dialogbody">
        <div className="section-title"><h2>Как читать карту</h2>
          <button autoFocus onClick={() => ref.current?.close()} aria-label="Закрыть"><X size={20}/></button>
        </div>
        <p><b>Локальная карта за май–ноябрь 2025 года.</b> В исследование вошли 287 158 сообщений из Telegram и YouTube.
          MiniLM и KMeans относят текст к ближайшей подтеме. Если расстояние превышает порог, сообщение остаётся без темы.
          Названия подтем и объединение в шесть областей выбраны вручную. Независимой проверки пока нет.</p>
        <p>Выберите месяц и тему. Ниже карты можно открыть сообщения, искать по словам или смыслу и сравнить деревья тем.
          Для «Деньги и обмен» в Telegram за октябрь и ноябрь есть разбор изменения доли.</p>
        <p><b>Храните этот файл на своём компьютере.</b> Внутри есть оригиналы сообщений.
          Автоматическое скрытие личных данных в списке может быть неполным. Весь поиск выполняется в браузере.</p>
        <h3>Размер, цвет и положение</h3>
        <p>Чем выше доля, тем больше область и насыщеннее её цвет. Оттенок помогает различить области.
          В пределах одной версии положение закреплено.
          Расстояния условны. Нажмите на область, затем на подтему. Esc вернёт общий вид.</p>
        <h3>Знаменатель и динамика</h3>
        <p>Доля учитывает все сообщения выбранной площадки за месяц UTC, включая сообщения без темы.
          Изменение доли показано в процентных пунктах. Звёздочка означает неполный месяц.
          Прочерк на графике означает отсутствие данных.</p>
        <h3>Повторы</h3>
        <p>«Все записи» сохраняют каждое вхождение. «Без точных копий» оставляет одно совпадение времени, автора,
          группы и текста. «С учётом зеркала» дополнительно объединяет совпадения между двумя группами Telegram.
          Это гипотеза о повторной выгрузке.</p>
        <p>В выгрузке YouTube нет записей за 27 октября. Доли описывают эту выгрузку. По ним нельзя оценить число людей или уровень жизни.</p>
        <small>{methods[data.method]} · {data.mapVersion} · формат {data.formatVersion}</small>
      </div>
    </dialog>
  </>
}

function Timeline({ row, series, onPeriod }: {row: Cell, series: Cell[], onPeriod(m: string): void}) {
  const i = series.indexOf(row)
  return <div className="timeline">
    <div className="date"><CalendarDays size={18}/>{label(row.month)}{row.partial && "*"} <span>UTC</span></div>
    <div className="months">
      <button aria-label="Предыдущий месяц" disabled={!i} onClick={() => onPeriod(series[i-1].month)}><ChevronLeft size={17}/></button>
      <div className="ticks">
        {series.map(c => <button key={c.month} title={label(c.month)} aria-label={label(c.month)}
          aria-pressed={row === c} onClick={() => onPeriod(c.month)} className={!c.total ? "empty" : ""}>
          {label(c.month, true)}{c.partial ? "*" : ""}
        </button>)}
      </div>
      <button aria-label="Следующий месяц" disabled={i === series.length-1} onClick={() => onPeriod(series[i+1].month)}><ChevronRight size={17}/></button>
    </div>
  </div>
}

export type Extension = ComponentType<{row: Cell, selected: Topic, setMode(m: Mode): void}>

export function App({ data, Study }: { data: Atlas, Study: Extension }) {
  const roots = data.topics.filter(t => !t.parent)
  const initial = data.series.filter(c => !c.partial && c.total && c.platform === "telegram").at(-1) || data.series[0]
  const [month, setPeriod] = useState(initial.month)
  const [platform, setPlatform] = useState<Platform>("telegram")
  const [mode, setMode] = useState<Mode>("all")
  const start = data.topics.find(t => t.id === "t03") || roots[0]
  const [selected, select] = useState(start)
  const [area, zoom] = useState<Topic | undefined>(roots.find(t => t.id === start.parent))
  const series = data.series.filter(c => c.platform === platform && c.mode === mode).sort((a,b) => a.month.localeCompare(b.month))
  const row = series.find(c => c.month === month)!
  const root = roots.find(t => t.id === (selected.parent || selected.id))!
  const topics = data.topics
  function open(t: Topic) {
    zoom(t.parent ? roots.find(p => p.id === t.parent) : t)
    select(t)
  }
  function back() { zoom(undefined); select(root) }
  function reset() { zoom(undefined); select(roots[0]); setPlatform("telegram"); setMode("all"); setPeriod(initial.month) }

  return <main onKeyDown={e => { if (e.key === "Escape" && !(e.target as HTMLElement).closest("dialog")) back() }}>
    <header>
      <Brand/>
      <span className="badge">Локальная карта · не публиковать</span>
      <div className="topactions"><About data={data}/><button className="textbtn" onClick={reset}><RotateCcw size={16}/>Сбросить</button></div>
    </header>
    <div className="intro">
      <div><h1>Карта обсуждений</h1>
        <p>Жизнь в Таиланде <span>·</span> {platforms[platform]} <span>·</span> {label(month)}{row.partial && " *"}</p>
      </div>
      <div className="controls">
        <div className="switch" role="group" aria-label="Площадка">
          {(["telegram", "youtube"] as Platform[]).map(p =>
            <button key={p} aria-pressed={p === platform} onClick={() => setPlatform(p)}>
              {p === "telegram" ? <Send size={16}/> : <Video size={17}/>}{platforms[p]}
            </button>)}
        </div>
        <label className="selector"><span>Повторы</span><select aria-label="Повторы" value={mode}
          onChange={e => setMode(e.target.value as Mode)}>
          {Object.entries(modes)
            .map(([m,title]) => <option key={m} value={m}>{title}</option>)}
        </select><ChevronDown size={16}/></label>
        <Lookup key={platform} topics={topics} open={open}/>
      </div>
    </div>
    <div className="layout">
      <div className="panel graphic">
        <Islands topics={topics} roots={roots} row={row} selected={selected} area={area} onOpen={open} onBack={back}/>
        <Timeline series={series} row={row} onPeriod={setPeriod}/>
      </div>
      <Details topics={topics} color={palette[roots.indexOf(root) % palette.length]} selected={selected}
        root={root} series={series} row={row} onOpen={open} onPeriod={setPeriod}
        studyLink={selected.id==="t03" && platform==="telegram" && ["2025-10","2025-11"].includes(month)
          ? "Вклады и примеры" : "Сообщения и поиск"}/>
    </div>
    <Study row={row} selected={selected} setMode={setMode}/>
    <footer>
      <div><Check size={15}/><span>Выгрузка за май–ноябрь 2025 · UTC</span></div>
      <span>{row.total ? <>После фильтров <b>{fmt(row.total)}</b> · без темы <b>{fmt(row.unassigned)}</b></> : "Нет данных"}</span>
      {series.some(c => c.partial) && <span>* Неполный месяц</span>}
      <span>{methods[data.method]} · {data.mapVersion}</span>
    </footer>
  </main>
}

const mount = createRoot(document.getElementById("root")!)
loadStudy().then(({data, Study}) => {
  if (data.formatVersion !== 1 || !data.series?.length || !data.topics?.length) throw new Error("format")
  mount.render(<App data={data} Study={Study}/>)
}).catch(() => mount.render(<main role="alert"><h1>Карта не загрузилась</h1>
  <p>Откройте полный локальный HTML в актуальном Chrome или Edge.</p></main>))
