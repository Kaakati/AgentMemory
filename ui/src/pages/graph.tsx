import { ArrowRight } from "lucide-react"
import { useMemo, useState } from "react"
import { toast } from "sonner"
import { type Fact, type Thing, tool, useGet, useLoad } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Choose, Empty, Failed, Page, Waiting, date, many, sentence } from "@/parts"
import { TurnLink } from "@/pages/search"
import { go, link, useRoute } from "@/route"

const words = (relation: string) => relation.replaceAll("_", " ")

export function Graph() {
  const { id, query } = useRoute()
  const { data: things, error, reload } = useGet<Thing[]>("/things")
  const [filter, setFilter] = useState("")
  const [from, to] = [query.get("from") ?? "", query.get("to") ?? ""]
  const now = Number(id) || things?.[0]?.id
  if (error)
    return (
      <Page title="Graph">
        <Failed error={error} retry={reload} />
      </Page>
    )
  if (things && !things.length)
    return (
      <Page title="Graph">
        <Empty title="No facts yet">
          <p>
            Facts link people, services and projects, each with its dates and the words that prove it. They are found when finished chats are read, or when you ask an agent to “use
            memory_review to build the graph”.
          </p>
        </Empty>
      </Page>
    )
  const names = things?.map((t) => t.name) ?? []
  return (
    <Page
      title="Graph"
      about="What is connected to what, since when, and who said so. Pick a name, then follow its links."
      actions={
        <form className="flex flex-wrap items-center gap-2 text-sm" onSubmit={(e) => e.preventDefault()}>
          <span className="text-muted-foreground">How is</span>
          <Choose label="From" all="one name" value={from} options={names} onChange={(from) => go(link("/graph", { from, to }))} />
          <span className="text-muted-foreground">connected to</span>
          <Choose label="To" all="another" value={to} options={names} onChange={(to) => go(link("/graph", { from, to }))} />
        </form>
      }
    >
      {from && to ? (
        <Path from={from} to={to} />
      ) : (
        <div className="grid gap-8 md:grid-cols-[13rem_minmax(0,1fr)]">
          <div className="min-w-0">
            <Input aria-label="Filter names" placeholder="Filter names" value={filter} onChange={(e) => setFilter(e.target.value)} />
            <ul className="mt-2 max-h-56 overflow-y-auto md:max-h-[calc(100svh-16rem)]">
              {things
                ?.filter((t) => t.name.toLowerCase().includes(filter.toLowerCase()))
                .map((t) => (
                  <li key={t.id}>
                    <a
                      href={`#/graph/${t.id}`}
                      aria-current={t.id === now ? "true" : undefined}
                      className="flex items-baseline justify-between gap-2 rounded-md px-2 py-1.5 text-sm outline-none hover:bg-muted focus-visible:ring-[3px] focus-visible:ring-ring/50 aria-[current]:bg-accent aria-[current]:font-medium"
                    >
                      <span className="truncate">{t.name}</span>
                      <span className="text-muted-foreground tabular-nums">{t.facts}</span>
                    </a>
                  </li>
                ))}
            </ul>
          </div>
          {now ? <One key={now} id={now} changed={reload} /> : <Waiting />}
        </div>
      )}
    </Page>
  )
}

function One({ id, changed }: { id: number; changed: () => void }) {
  const { data, error, reload } = useGet<Thing & { facts: Fact[] }>(`/things/${id}`)
  if (error) return <Failed error={error} retry={reload} />
  if (!data) return <Waiting />
  const facts = data.facts as Fact[]
  const holds = facts.filter((f) => !f.to)
  const past = facts.filter((f) => f.to)
  const refresh = () => {
    reload()
    changed()
  }
  return (
    <div className="min-w-0">
      <h2 className="text-lg">
        {data.name} <span className="text-sm font-normal text-muted-foreground">{data.kind}</span>
      </h2>
      <Wheel centre={data} facts={holds} />
      <h2 className="mt-8">True now</h2>
      {holds.length ? <Facts facts={holds} refresh={refresh} /> : <p className="mt-1 text-sm text-muted-foreground">Nothing recorded holds today.</p>}
      {past.length > 0 && (
        <>
          <h2 className="mt-8">No longer true</h2>
          <Facts facts={past} refresh={refresh} />
        </>
      )}
    </div>
  )
}

const says = (f: Fact) => `${f.subject.name} ${words(f.relation)} ${f.object.name ?? f.value}`

function Facts({ facts, refresh }: { facts: Fact[]; refresh: () => void }) {
  return (
    <ul className="mt-2 divide-y">
      {facts.map((f) => (
        <li key={f.id} className="py-3">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4">
            <p className="text-[0.9375rem] font-medium">{says(f)}</p>
            <p className="text-sm text-muted-foreground">{f.to ? `${date(f.from)} to ${date(f.to)}` : `since ${date(f.from)}`}</p>
          </div>
          {f.evidence.slice(0, 2).map((e) => (
            <p key={e.turn} className="mt-1 max-w-[75ch] text-sm text-muted-foreground">
              “{e.quote}”{" "}
              <TurnLink id={e.turn} className="text-primary hover:underline">
                See the chat
              </TurnLink>
            </p>
          ))}
          <Button
            variant="link"
            size="sm"
            className="h-auto px-0 pt-1 font-normal text-muted-foreground hover:text-destructive"
            onClick={async () => {
              try {
                await tool("correct", { action: "retract", fact: f.id })
                toast("Taken out. The graph no longer says this.")
                refresh()
              } catch (e) {
                toast.error((e as Error).message)
              }
            }}
          >
            This was never true
          </Button>
        </li>
      ))}
    </ul>
  )
}

/** One name in the middle, what it is linked to around it. The list below has everything; this shows the shape. */
function Wheel({ centre, facts }: { centre: Thing; facts: Fact[] }) {
  const spokes = useMemo(() => {
    const by = new Map<number, { id: number; name: string; says: string[]; out: boolean }>()
    for (const f of facts) {
      const out = f.subject.id === centre.id
      const other = out ? f.object : f.subject
      if (other.id === null || other.name === null) continue
      const spoke = by.get(other.id) ?? { id: other.id, name: other.name, says: [], out }
      if (!spoke.says.includes(words(f.relation))) spoke.says.push(words(f.relation))
      by.set(other.id, spoke)
    }
    return [...by.values()].slice(0, 14)
  }, [centre.id, facts])
  if (!spokes.length) return null
  const [w, h] = [640, spokes.length > 6 ? 400 : 280]
  const [cx, cy, rx, ry] = [w / 2, h / 2, w / 2 - 110, h / 2 - 34]
  const short = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s)
  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      role="group"
      aria-label={`${centre.name} and ${many(spokes.length, "linked name")}`}
      className="mt-3 hidden w-full rounded-lg border bg-card sm:block"
    >
      <defs>
        <marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L8 4L0 8z" className="fill-muted-foreground" />
        </marker>
      </defs>
      {spokes.map((s, i) => {
        const a = (i / spokes.length) * 2 * Math.PI - Math.PI / 2 + (spokes.length % 2 ? 0 : Math.PI / spokes.length)
        const [x, y] = [cx + rx * Math.cos(a), cy + ry * Math.sin(a)]
        const d = Math.hypot(x - cx, y - cy)
        const [ux, uy] = [(x - cx) / d, (y - cy) / d]
        const [x1, y1, x2, y2] = [cx + ux * 14, cy + uy * 14, x - ux * 12, y - uy * 12]
        return (
          <g key={s.id}>
            <line
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              className="stroke-muted-foreground/60"
              strokeWidth="1.25"
              markerEnd={s.out ? "url(#tip)" : undefined}
              markerStart={s.out ? undefined : "url(#tip)"}
            />
            <text
              x={cx + (x - cx) * 0.55}
              y={cy + (y - cy) * 0.55}
              dy="0.32em"
              textAnchor="middle"
              className="fill-muted-foreground stroke-card text-[11px]"
              strokeWidth="5"
              paintOrder="stroke"
            >
              {short(s.says.join(", "), 24)}
            </text>
            <a href={`#/graph/${s.id}`} className="group outline-none" aria-label={`${s.name}: ${s.says.join(", ")}`}>
              <circle cx={x} cy={y} r="7" className="fill-primary transition-[r] duration-150 group-hover:[r:9px] group-focus-visible:stroke-foreground" strokeWidth="2" />
              <text
                x={x}
                y={y + (Math.sin(a) < -0.2 ? -14 : 22)}
                textAnchor="middle"
                className="fill-foreground stroke-card text-[13px] group-hover:underline"
                strokeWidth="4"
                paintOrder="stroke"
              >
                {short(s.name, 26)}
              </text>
            </a>
          </g>
        )
      })}
      <circle cx={cx} cy={cy} r="10" className="fill-good" />
      <text x={cx} y={cy - 17} textAnchor="middle" className="fill-foreground stroke-card text-[14px] font-semibold" strokeWidth="5" paintOrder="stroke">
        {short(centre.name, 30)}
      </text>
    </svg>
  )
}

type Step = { fact: number; says: string; from: string; to?: string; evidence: { id: number; quote: string }[] }

function Path({ from, to }: { from: string; to: string }) {
  const { data, error, loading } = useLoad<{ paths: Step[][] }>(`${from}\n${to}`, (signal) => tool("path", { from, to }, signal))
  return (
    <section aria-live="polite">
      <p className="mb-5 text-sm">
        <a href="#/graph" className="text-primary hover:underline">
          Back to the names
        </a>
      </p>
      {error ? (
        <Failed error={error} />
      ) : loading || !data ? (
        <Waiting rows={2} />
      ) : !data.paths?.length ? (
        <Empty title="No connection found">
          <p>
            Nothing recorded links {from} and {to}.
          </p>
        </Empty>
      ) : (
        <ol className="space-y-8">
          {data.paths.map((steps, i) => (
            <li key={i}>
              <h2 className="flex items-center gap-2">
                {from} <ArrowRight className="size-4 text-muted-foreground" /> {to}
                <span className="text-sm font-normal text-muted-foreground">in {many(steps.length, "step")}</span>
              </h2>
              <ol className="mt-2 divide-y">
                {steps.map((s) => (
                  <li key={s.fact} className="py-3">
                    <p className="text-[0.9375rem] font-medium">{sentence(s.says)}</p>
                    <p className="mt-0.5 max-w-[75ch] text-sm text-muted-foreground">
                      “{s.evidence[0]?.quote}”{" "}
                      <TurnLink id={s.evidence[0]?.id} className="text-primary hover:underline">
                        See the chat
                      </TurnLink>
                    </p>
                  </li>
                ))}
              </ol>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
