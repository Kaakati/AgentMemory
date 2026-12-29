import { ArrowLeft, ChevronLeft, ChevronRight, EyeOff, Trash2 } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { type Chat, type ChatPage, get, post, tool, type Turn, useGet } from "@/api"
import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { Choose, Confirm, Empty, Failed, Page, Project, Waiting, Words, agentName, attempt, count, date, many, projectName, speaker, time } from "@/parts"
import { go, link, useRoute } from "@/route"

export function Chats() {
  const { id } = useRoute()
  return id ? <One key={id} id={id} /> : <All />
}

function All() {
  const { query } = useRoute()
  const [project, agent] = ["project", "agent"].map((k) => query.get(k) ?? "")
  const skip = Number(query.get("skip") ?? 0)
  const hidden = query.get("hidden") === "1"
  const { data, error, loading, reload } = useGet<{ list: Chat[]; more: boolean }>(
    hidden ? "/hidden-chats" : `/chats?${new URLSearchParams({ project, agent, skip: String(skip) })}`,
  )
  const change = (next: object) => go(link("/chats", { project, agent, ...next }))
  return (
    <Page
      title="Chats"
      about="Every conversation, newest first."
      actions={
        <>
          <Label className="mr-2 flex items-center gap-2 font-normal">
            <Switch checked={hidden} onCheckedChange={(on) => go(link("/chats", { hidden: on ? "1" : "" }))} />
            Hidden
          </Label>
          <Project value={project} onChange={(project) => change({ project })} />
          <Choose
            label="Agent"
            all="All agents"
            value={agent}
            options={["claude", "codex", "pi", "opencode", "antigravity"]}
            name={agentName}
            onChange={(agent) => change({ agent })}
          />
        </>
      }
    >
      {error ? (
        <Failed error={error} retry={reload} />
      ) : !data ? (
        <Waiting rows={8} />
      ) : !data.list.length ? (
        <Empty title={hidden ? "No chat is hidden" : "No chats here"}>
          <p>
            {hidden
              ? "Open a chat and choose Hide to keep it out of every answer. It is then listed here."
              : "Choose another project or agent. New chats appear after the next indexing run."}
          </p>
        </Empty>
      ) : (
        <div aria-busy={loading} className={loading ? "opacity-60" : ""}>
          <ul className="-mx-3 divide-y">
            {data.list.map((c) => (
              <li key={c.session}>
                {hidden ? (
                  <div className="flex flex-wrap items-center justify-between gap-3 px-3 py-3.5">
                    <p className="line-clamp-2 max-w-[65ch] min-w-0 text-[0.9375rem] break-words">{c.first.trim()}</p>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => attempt(post(`/chats/${encodeURIComponent(c.session)}/hide`, { on: false }), "Agents can find this chat again").then(reload)}
                    >
                      Bring back
                    </Button>
                  </div>
                ) : (
                  <a
                    href={link(`/chats/${encodeURIComponent(c.session)}`)}
                    className="block rounded-md px-3 py-3.5 outline-none hover:bg-muted focus-visible:ring-[3px] focus-visible:ring-ring/50"
                  >
                    <p className="line-clamp-2 max-w-[80ch] text-[0.9375rem] break-words">{c.first.trim() || "(no text)"}</p>
                    <p className="mt-1 flex flex-wrap gap-x-3 text-sm text-muted-foreground">
                      <span>{agentName(c.agent)}</span>
                      <span>{projectName(c.project)}</span>
                      <span>{date(c.to)}</span>
                      <span className="tabular-nums">{many(c.asked, "message")} from you</span>
                    </p>
                  </a>
                )}
              </li>
            ))}
          </ul>
          {(skip > 0 || data.more) && (
            <Pages
              back={skip > 0 ? () => change({ skip: Math.max(0, skip - 50) || "" }) : undefined}
              next={data.more ? () => change({ skip: skip + 50 }) : undefined}
              label={`Page ${count(skip / 50 + 1)}`}
            />
          )}
        </div>
      )}
    </Page>
  )
}

function Pages({ back, next, label }: { back?: () => void; next?: () => void; label: string }) {
  return (
    <nav aria-label="Pages" className="mt-6 flex items-center gap-3">
      <Button variant="outline" size="sm" disabled={!back} onClick={back}>
        <ChevronLeft /> Back
      </Button>
      <span className="text-sm text-muted-foreground tabular-nums">{label}</span>
      <Button variant="outline" size="sm" disabled={!next} onClick={next}>
        Next <ChevronRight />
      </Button>
    </nav>
  )
}

function One({ id }: { id: string }) {
  const { query } = useRoute()
  const at = query.get("at")
  const skip = query.get("skip")
  const { data, error, loading, reload } = useGet<ChatPage>(`/chats/${encodeURIComponent(id)}?${new URLSearchParams(at ? { at } : { skip: skip ?? "0" })}`)
  const [going, remove] = useState(false)
  const here = useRef<HTMLLIElement>(null)
  useEffect(() => {
    if (!data || loading) return
    if (at) here.current?.scrollIntoView({ block: "center" })
    else scrollTo(0, 0)
  }, [data, loading, at])
  const to = (skip: number) => go(link(`/chats/${encodeURIComponent(id)}`, { skip: Math.max(0, skip) }))
  return (
    <Page
      title={data ? projectName(data.project) : "Chat"}
      about={data && `${agentName(data.agent)}, ${many(data.total, "message")}, from ${date(data.turns[0]?.ts)}`}
      actions={
        <>
          <Button variant="outline" size="sm" onClick={() => (history.length > 1 ? history.back() : go("#/chats"))}>
            <ArrowLeft /> Back
          </Button>
          <Button
            variant="ghost"
            size="sm"
            onClick={async () => (await attempt(post(`/chats/${encodeURIComponent(id)}/hide`, { on: true }), "Hidden. No agent finds this chat any more.")) && go("#/chats")}
          >
            <EyeOff /> Hide
          </Button>
          <Button variant="ghost" size="sm" className="hover:text-destructive" onClick={() => remove(true)}>
            <Trash2 /> Delete
          </Button>
        </>
      }
    >
      {error ? (
        <Failed error={error} retry={reload} />
      ) : !data ? (
        <Waiting rows={6} />
      ) : (
        <div aria-busy={loading} className={loading ? "opacity-60" : ""}>
          <ol className="space-y-7">
            {data.turns.map((t) => (
              <Said key={t.id} turn={t} agent={data.agent} mark={String(t.id) === at} ref={String(t.id) === at ? here : undefined} />
            ))}
          </ol>
          {data.total > data.turns.length && (
            <Pages
              back={data.skip > 0 ? () => to(data.skip - 50) : undefined}
              next={data.skip + data.turns.length < data.total ? () => to(data.skip + 50) : undefined}
              label={`${count(data.skip + 1)} to ${count(data.skip + data.turns.length)} of ${count(data.total)}`}
            />
          )}
        </div>
      )}
      <Confirm
        open={going}
        close={() => remove(false)}
        title="Delete this chat from memory for good?"
        about="Its messages go, and so do the notes and facts that only it supports. The agent's own copy of the chat stays, but is not read again. Hide it instead if you may want it back."
        yes="Delete chat"
        act={async () => (await attempt(tool("unlearn", { chat: data!.turns[0].id, confirm: true }), "Deleted")) && go("#/chats")}
      />
    </Page>
  )
}

function Said({ turn, agent, mark, ref }: { turn: Turn; agent: string; mark: boolean; ref?: React.Ref<HTMLLIElement> }) {
  const [text, setText] = useState(turn.text)
  const you = turn.role === "user"
  return (
    <li ref={ref} className={`rounded-lg ${you ? "bg-secondary/60 px-4 py-3" : "px-4"} ${mark ? "ring-2 ring-primary ring-offset-4 ring-offset-background" : ""}`}>
      <p className="mb-1.5 flex items-baseline gap-2 text-sm">
        <span className="font-semibold">{speaker(turn.role, agent)}</span>
        <time dateTime={turn.ts ?? undefined} className="text-muted-foreground">
          {time(turn.ts)}
        </time>
      </p>
      <Words text={text} />
      {turn.cut && text === turn.text && (
        <Button variant="link" className="h-auto p-0 pt-2" onClick={async () => setText((await get<{ text: string }>(`/turns/${turn.id}`)).text)}>
          Show the rest of this message
        </Button>
      )}
    </li>
  )
}
