import { ArrowRight, ChevronRight, MessageCircleQuestion } from "lucide-react"
import { count, decimal, fmt, label, previous, share, type Topic, type Cell } from "./data"

function Difference({ n, prev, selected, topics, row }: {
  n: number, prev?: Cell, selected: Topic, topics: Topic[], row: Cell
}) {
  if (!row.total || !prev?.total) return <p className="difference">Нет данных для сравнения с прошлым месяцем</p>
  const old = count(prev, selected, topics)
  const pp = 100 * (n / row.total - old / prev.total)
  const delta = n - old
  const change = (Math.abs(pp) < .005 ? 0 : pp).toLocaleString("ru-RU", {
    minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero",
  })
  return <div className="difference">
    <strong>{change} п. п.</strong>
    <span>{delta > 0 ? "+" : ""}{fmt(delta)} сообщ.</span>
    <span>за месяц{row.partial || prev.partial ? " *" : ""}</span>
  </div>
}

type Props = {
  studyLink?: string,
  color: string, selected: Topic, root: Topic, topics: Topic[], series: Cell[], row: Cell,
  onOpen(t: Topic): void, onPeriod(m: string): void,
}

export function Details({ color, selected, root, topics, series, row, onOpen, onPeriod, studyLink }: Props) {
  const children = topics.filter(t => t.parent === root.id)
  const subs = children.length ? children : topics
  const n = count(row, selected, topics)
  const values = series.map(c => c.total ? count(c, selected, topics) / c.total : 0)
  const max = Math.max(.001, ...values)
  return <aside aria-label="Карточка темы" className="panel details">
    <div aria-live="polite">
      <div className="kicker"><i style={{ backgroundColor: color }}/>
        {selected.parent ? <button onClick={() => onOpen(root)}>{root.title} <ChevronRight size={14}/></button> : children.length ? "Область" : "Тема"}
        {selected.parent && "Подтема"}
      </div>
      <h2>{selected.title}</h2>
      <div className="stat"><strong data-testid="share">{share(n, row)}</strong>
        {!!row.total && <span data-testid="fraction">{fmt(n)} из {fmt(row.total)}<br/>сообщений</span>}
      </div>
      <Difference n={n} row={row} selected={selected} topics={topics} prev={previous(series, row)}/>
      {studyLink && <button className="textbtn" onClick={()=>document.getElementById("study")?.scrollIntoView()}>{studyLink}<ArrowRight size={16}/></button>}
    </div>
    {selected.example && <div className="example"><span><MessageCircleQuestion size={15}/>Пример вопроса</span>{selected.example}</div>}
    <div className="chartblock">
      <div className="section-title"><h3>Доля по месяцам</h3><span>до {decimal(max*100)} %</span></div>
      <div className="chart" role="group" aria-label="Динамика доли">
        {series.map((c, i) => {
          const hint = label(c.month) + " · " + share(count(c, selected, topics), c) + (c.partial ? " · неполный месяц" : "")
          return <button key={c.month} title={hint} aria-label={hint} aria-pressed={row.month === c.month}
            onClick={() => onPeriod(c.month)}>
            <span className="barwrapper">
              {c.total ? <i style={{height: (values[i]/max*100) + "%", minHeight: values[i] ? 2 : 0, backgroundColor: color}}/> : <span>–</span>}
            </span>
            <small>{label(c.month, true)}{c.partial ? "*" : ""}</small>
          </button>
        })}
      </div>
    </div>
    <div className="section-title"><h3>{!children.length ? "Все темы" : selected.parent ? "В этой области" : "Подтемы"}</h3><span>Доля всех</span></div>
    <div className="subtopics">
      {subs.map(t => <button key={t.id} onClick={() => onOpen(t)} aria-pressed={t.id === selected.id}>
        <span>{t.title}</span><b>{row.total ? share(count(row, t, topics), row) : "—"}</b><ArrowRight size={15}/>
      </button>)}
    </div>
  </aside>
}
