import { Search as Glass } from "lucide-react"
import { Fragment, useEffect, useRef, useState } from "react"
import { type Found, get, type Hit, tool, useLoad } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Choose, Empty, Failed, Project, Waiting, agentName, date, projectName, speaker, sentence } from "@/parts"
import { go, link, useRoute } from "@/route"

const sources = ["claude", "codex", "pi", "opencode", "antigravity", "notes", "learned"]
const sourceName = (s: string) => (s === "notes" ? "Your notes" : s === "learned" ? "Learned notes" : agentName(s))

export function SearchPage() {
  const { query } = useRoute()
  const [q, project, agent, who, sort, age] = ["q", "project", "agent", "who", "sort", "age"].map((k) => query.get(k) ?? "")
  const [text, setText] = useState(q)
  const field = useRef<HTMLInputElement>(null)
  useEffect(() => setText(q), [q])
  useEffect(() => {
    const slash = (e: KeyboardEvent) => {
      if (e.key !== "/" || (e.target as HTMLElement).closest("input,textarea,[contenteditable]")) return
      e.preventDefault()
      field.current?.focus()
    }
    addEventListener("keydown", slash)
    return () => removeEventListener("keydown", slash)
  }, [])

  const change = (next: object) => go(link("/search", { q: text.trim(), project, agent, who, sort, age, ...next }))
  const found = useLoad<Found>(q ? [q, project, agent, who, sort, age].join("\n") : null, (signal) =>
    tool(
      "search",
      {
        query: q,
        k: 25,
        project: project || undefined,
        agent: agent || undefined,
        who: who || undefined,
        sort: sort || undefined,
        since: age ? new Date(Date.now() - Number(age) * 864e5).toISOString() : undefined,
      },
      signal,
    ),
  )

  return (
    <div className="mx-auto w-full max-w-4xl px-4 pt-6 pb-16 md:px-8">
      <h1 className="sr-only">Search</h1>
      <form
        role="search"
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          change({})
        }}
      >
        <div className="relative flex-1">
          <Glass className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            ref={field}
            autoFocus
            type="search"
            aria-label="Search every chat"
            placeholder="Why did we choose SQLite?"
            className="h-11 pl-9 text-base md:text-base"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
        </div>
        <Button type="submit" className="h-11 px-5" disabled={!text.trim()}>
          Search
        </Button>
      </form>
      <div className="mt-3 flex flex-wrap gap-2">
        <Project value={project} onChange={(project) => change({ project })} />
        <Choose label="Source" all="All sources" value={agent} options={sources} name={sourceName} onChange={(agent) => change({ agent })} />
        <Select value={who || "anyone"} onValueChange={(v) => change({ who: v === "anyone" ? "" : v })}>
          <SelectTrigger aria-label="Written by">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="anyone">You and agents</SelectItem>
            <SelectItem value="user">Only what you wrote</SelectItem>
          </SelectContent>
        </Select>
        <Select value={age || "any"} onValueChange={(v) => change({ age: v === "any" ? "" : v })}>
          <SelectTrigger aria-label="Date">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="any">Any time</SelectItem>
            <SelectItem value="7">Last 7 days</SelectItem>
            <SelectItem value="31">Last month</SelectItem>
            <SelectItem value="183">Last six months</SelectItem>
            <SelectItem value="365">Last year</SelectItem>
          </SelectContent>
        </Select>
        <Select value={sort || "relevance"} onValueChange={(v) => change({ sort: v === "relevance" ? "" : v })}>
          <SelectTrigger aria-label="Order">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="relevance">Best match first</SelectItem>
            <SelectItem value="recent">Newest first</SelectItem>
            <SelectItem value="oldest">Oldest first</SelectItem>
          </SelectContent>
        </Select>
      </div>

      <div className="mt-8" aria-live="polite" aria-busy={found.loading}>
        {!q ? (
          <Empty title="Ask in your own words">
            <p>
              Every chat with your coding agents is searched by meaning and by keyword. A question works as well as an error message. Press{" "}
              <kbd className="rounded border bg-muted px-1.5 font-mono text-xs">/</kbd> to come back to the search box.
            </p>
          </Empty>
        ) : found.error ? (
          <Failed error={found.error} retry={found.reload} />
        ) : found.loading || !found.data ? (
          <Waiting say="Searching. The first search takes a few seconds longer, because it loads the models." />
        ) : (
          <Results found={found.data} query={q} />
        )}
      </div>
    </div>
  )
}

function Results({ found, query }: { found: Found; query: string }) {
  if (!found.hits.length)
    return (
      <Empty title="Nothing found">
        <p>Try other words, or fewer filters.</p>
      </Empty>
    )
  return (
    <>
      {found.warning && <p className="mb-4 text-sm text-wait">{found.warning}</p>}
      {!!found.facts?.length && (
        <section className="mb-8">
          <h2>Known facts</h2>
          <ul className="mt-2 space-y-1 text-sm">
            {found.facts.map((f, i) => (
              <li key={i}>
                <TurnLink id={f.evidence[0]?.id} className="text-good hover:underline">
                  {sentence(f.says)}
                </TurnLink>{" "}
                <span className="text-muted-foreground">since {date(f.from)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
      <ol className="divide-y">
        {found.hits.map((h) => (
          <HitRow key={h.id} hit={h} query={query} />
        ))}
      </ol>
    </>
  )
}

function HitRow({ hit, query }: { hit: Hit; query: string }) {
  const [whole, setWhole] = useState<string>()
  const note = hit.who === "note"
  return (
    <li className="py-5 first:pt-0">
      <p className="flex flex-wrap gap-x-2 text-sm text-muted-foreground">
        <span className="font-medium text-foreground">{note ? "Note" : speaker(hit.who)}</span>
        <span>{projectName(hit.project)}</span>
        <time dateTime={hit.ts ?? undefined}>{date(hit.ts)}</time>
      </p>
      <p className="mt-1.5 max-w-[75ch] text-[0.9375rem] leading-relaxed break-words whitespace-pre-wrap">
        <Marked text={whole ?? hit.text} words={query} />
      </p>
      <div className="mt-2 flex gap-4 text-sm">
        {hit.path === "learned" ? (
          <a className="text-primary hover:underline" href={link("/notes", { id: hit.id })}>
            Open the note
          </a>
        ) : (
          !hit.path && (
            <TurnLink id={hit.id} className="text-primary hover:underline">
              Open in its chat
            </TurnLink>
          )
        )}
        {hit.text.includes("…") && (
          <button
            className="text-muted-foreground hover:text-foreground hover:underline"
            onClick={async () => setWhole(whole ? undefined : (await get<{ text: string }>(`/turns/${hit.id}`)).text.slice(0, 20_000))}
          >
            {whole ? "Show less" : "Show all of it"}
          </button>
        )}
      </div>
    </li>
  )
}

function Marked({ text, words }: { text: string; words: string }) {
  const list = (words.match(/[\p{L}\p{N}_-]{4,}/gu) ?? []).map((w) => w.replace(/[-\\^$*+?.()|[\]{}]/g, "\\$&"))
  if (!list.length) return text
  return text.split(new RegExp(`(${list.join("|")})`, "gi")).map((s, i) =>
    i % 2 ? (
      <mark key={i} className="rounded-sm bg-mark text-inherit">
        {s}
      </mark>
    ) : (
      <Fragment key={i}>{s}</Fragment>
    ),
  )
}

/** Goes to a turn inside its chat; which chat that is, is looked up on the way. */
export function TurnLink({ id, className, children }: { id?: number | null; className?: string; children: React.ReactNode }) {
  if (!id) return <span>{children}</span>
  return (
    <button
      className={`text-left ${className ?? ""}`}
      onClick={async () => {
        const turn = await get<{ session: string | null }>(`/turns/${id}`)
        if (turn.session) go(link(`/chats/${encodeURIComponent(turn.session)}`, { at: id }))
      }}
    >
      {children}
    </button>
  )
}
