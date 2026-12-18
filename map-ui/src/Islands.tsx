import { useLayoutEffect, useRef, useState } from "react"
import { ArrowLeft, ArrowUpRight, Minus, Plus } from "lucide-react"
import { type Cell, type Topic, count, share, palette } from "./data"

function contour(seed: number, scale: number) {
  const points = []
  for (let i = 0; i < 100; i++) {
    const t = i * Math.PI / 50
    const radius = scale * (1 + .072 * Math.sin(3*t + seed) + .038 * Math.sin(5*t - scale + seed) +
      .023 * Math.sin(7*t + 1.8 * seed) + .018 * Math.sin(9*t + 2.4 * scale))
    points.push((Math.cos(t) * radius * 1.085).toFixed(3) + "," + (Math.sin(t) * radius * .93).toFixed(3))
  }
  return "M" + points.join("L") + "Z"
}

function Terrain({ radius, seed, color, active }: {radius: number, seed: number, color: string, active: boolean}) {
  const size = radius * 3.1
  return <svg className="terrain" aria-hidden="true" width={size} height={size} viewBox="-1.55 -1.55 3.1 3.1" style={{ color }}>
    {[1.23,1.10,1,.89,.76,.61,.45,.28].map((s, i) =>
      <path key={s} d={contour(seed + s * .55, s)} fill="currentColor"
        fillOpacity={[.02,.04,.12,.08,.08,.075,.05,.04][i]}
        stroke="currentColor" strokeOpacity={i === 2 ? active ? .96 : .63 : .24}
        strokeWidth={i === 2 ? active ? 2 : 1.35 : .85}
        vectorEffect="non-scaling-stroke" strokeDasharray={i === 0 ? "2 4" : undefined} />)}
    {Array.from({ length: 44 }, (_, i) => {
      const t = i * 2.39996 + seed
      const r = .61 + .55 * ((i * 17) % 43) / 43
      return <circle key={i} cx={1.06*r*Math.cos(t)} cy={.95*r*Math.sin(t)}
        r={i%9 === 0 ? .022 : .011} fill="currentColor" opacity={i%4 === 0 ? .75 : .38} />
    })}
  </svg>
}

type Props = {
  topics: Topic[], roots: Topic[], area: Topic | undefined, row: Cell, selected: Topic,
  onOpen(topic: Topic): void, onBack(): void,
}

export function Islands({topics, roots, area, row, selected, onOpen, onBack}: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({w: 750, h: 440})
  useLayoutEffect(() => {
    const observer = new ResizeObserver(entries => {
      const {width: w, height: h} = entries[0].contentRect
      if (w && h) setSize({ w, h })
    })
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [area])
  const visible = area ? topics.filter(t => t.parent === area.id) : roots
  const overviewOnly = topics.length === roots.length
  const top = Math.min(...visible.map(t => t.y))
  const bottom = Math.max(...visible.map(t => t.y))
  const factor = Math.min(size.w * .27, size.h * .51)
  return <section className="canvas" aria-label="Интерактивная карта">
    <div className="maptop">
      {area ? <button className="back" onClick={onBack}><ArrowLeft size={16}/>К обзору</button>
        : <span className="mapcaption"><span className="ring" />Площадь пропорциональна доле</span>}
      {area && <strong>{area.title}</strong>}
    </div>
    <div className="field" ref={ref} key={area?.id || "all"}>
      {row.total === 0 && <div className="nodata" role="status"><strong>Нет данных</strong>
        <span>За этот месяц нет доступных сообщений. Выберите другой период или площадку.</span></div>}
      {row.total > 0 && visible.map((t, i) => {
        const color = palette[roots.findIndex(p => p.id === (area || t).id) % palette.length]
        const n = count(row, t, topics)
        const active = selected.id === t.id
        const radius = Math.sqrt(n / row.total) * factor * (area ? 1.32 : 1)
        const compact = size.w < 525
        const x = compact ? .07 + .86*t.x : .045 + .91*t.x
        // Keep headroom for the question without moving any topic when filters change.
        const y = area && top !== bottom ? .35 + .47 * (t.y - top) / (bottom - top) : .04 + .92*t.y
        const intensity = Math.min(1, Math.sqrt(n / row.total) * 1.8)
        const ink = `color-mix(in srgb, ${color} ${60 + intensity * 40}%, #e1ece9)`
        return <button key={t.id} data-topic={t.id} className={"island" + (active ? " active" : "")}
          aria-pressed={active} onClick={e => {
            onOpen(t)
            if (!t.parent && e.detail === 0) requestAnimationFrame(() => {
              ref.current?.querySelector<HTMLButtonElement>(".island")?.focus({ preventScroll: true })
            })
          }}
          style={{left: (100*x) + "%", top: (100*y) + "%", color}}>
          {n > 0 && <span className="hit" style={{width: 1.65*radius, height: 1.65*radius}}/>}
          {n > 0 && <Terrain radius={radius} seed={i * 1.6} color={ink} active={active}/>}
          <span className="island-label"><b>{t.title}</b><span>{share(n, row)}</span></span>
          {t.parent && t.example && active && <span className="tip"><span>Пример вопроса</span>{t.example}</span>}
        </button>
      })}
    </div>
    <div className="mapbottom">
      <span><ArrowUpRight size={16}/>{overviewOnly ? "Выберите тему, чтобы увидеть динамику" :
        area ? "Откройте подтему" : "Выберите область, чтобы увидеть подтемы"}</span>
      {!overviewOnly && <div className="zoom">
        <button aria-label="Приблизить выбранную область" disabled={!!area || !row.total} onClick={() => onOpen(selected)}><Plus size={17}/></button>
        <button aria-label="Вернуться к общему виду" disabled={!area} onClick={onBack}><Minus size={17}/></button>
      </div>}
    </div>
  </section>
}
