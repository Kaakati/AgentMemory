import { type ReactNode, useEffect, useState } from "react"
import { toast } from "sonner"
import { type Status, tool, useGet } from "@/api"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Failed, Page, Waiting, agentName, count, many, projectName, time } from "@/parts"
import { link } from "@/route"

type Settings = { file: string; settings: { setting: string; saved: unknown; doc: string }[] }

const STEPS = [
  ["learnModel", "Model that reads chats"],
  ["compareModel", "Model that compares notes"],
  ["decideModel", "Model that decides about rules"],
]

const MODELS = [
  ["haiku", "Haiku"],
  ["sonnet", "Sonnet"],
  ["opus", "Opus"],
  ["fable", "Fable"],
]

export function System() {
  const { data: s, error, reload } = useGet<Status>("/status")
  const { data: config, reload: again } = useSettings()
  useEffect(() => {
    const timer = setInterval(() => document.hidden || reload(), 15_000)
    return () => clearInterval(timer)
  }, [reload])
  const save = async (setting: string, value: string) => {
    try {
      await tool("config", { setting, value })
      toast("Saved")
    } catch (e) {
      toast.error((e as Error).message)
    }
    again()
    reload()
  }
  if (error)
    return (
      <Page title="System">
        <Failed error={error} retry={reload} />
      </Page>
    )
  if (!s)
    return (
      <Page title="System">
        <Waiting rows={6} />
      </Page>
    )
  const saved = config?.settings.find((x) => x.setting === "gpu")?.saved ?? "auto"
  const gpu = saved === true ? "on" : saved === false ? "off" : String(saved)
  const top = Object.entries(s.projects).slice(0, 12)
  const most = Math.max(...top.map(([, n]) => n), 1)
  return (
    <Page title="System" about={`Version ${s.version}. This page refreshes by itself.`}>
      <div className="space-y-10">
        <Part title="Index">
          <Line name="Messages">{count(s.turns.conversation ?? 0)}</Line>
          <Line name="Searchable passages">{count(s.passages)}</Line>
          <Line name="Waiting to be read by meaning">
            {s.passages_waiting_for_embedding ? <span className="text-wait">{count(s.passages_waiting_for_embedding)}, being worked on in the background</span> : "None"}
          </Line>
          <Line name="Last run">{time(s.last_sweep)}</Line>
          <Line name="By agent">
            {Object.entries(s.agents)
              .map(([a, n]) => `${a === "learned" ? "Learned notes" : agentName(a)} ${count(n)}`)
              .join(", ")}
          </Line>
          <Line name="Database">
            {s.database.megabytes < 1024 ? `${Math.ceil(s.database.megabytes)} MB` : `${(s.database.megabytes / 1024).toFixed(1)} GB`} in{" "}
            <code className="font-mono text-[0.8125rem] break-all">{s.database.path}</code>
          </Line>
          <Line name="Use the graphics card">
            <Select value={gpu} onValueChange={(v) => save("gpu", v)}>
              <SelectTrigger size="sm" aria-label="Use the graphics card" className="w-48">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">For larger jobs</SelectItem>
                <SelectItem value="on">Always</SelectItem>
                <SelectItem value="off">Never</SelectItem>
              </SelectContent>
            </Select>
          </Line>
        </Part>

        <Part title="Reading finished chats" about="The agent a chat was held with reads it again for lessons, decisions and facts. This uses your plan with that agent. The models below are for Claude chats; Codex uses its default model.">
          <Line name="Read chats">
            <Switch aria-label="Read chats" checked={s.distill.on} onCheckedChange={(on) => save("distill", on ? "on" : "off")} />
          </Line>
          <Line name="At most a day">
            <Limit value={s.distill.calls_a_day} save={(n) => save("distillDaily", n)} />
          </Line>
          <Line name="Let the agent decide about rules">
            <Switch aria-label="Let the agent decide about rules" checked={s.distill.approve_auto} onCheckedChange={(on) => save("approveRules", on ? "auto" : "ask")} />
          </Line>
          {STEPS.map(([setting, name]) => (
            <Line key={setting} name={name}>
              <Select value={s.distill.models[setting]} onValueChange={(v) => save(setting, v)}>
                <SelectTrigger size="sm" aria-label={name} className="w-48">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {MODELS.map(([id, label]) => (
                    <SelectItem key={id} value={id}>
                      {label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Line>
          ))}
          <Line name="Done today">{many(s.distill.calls_today, "reading")}</Line>
          <Line name="Still to read">{many(s.distill.chats_waiting, "chat")}</Line>
          {s.distill.last_error && (
            <Line name="Last problem">
              <span className="break-words text-destructive">
                {time(s.distill.last_error.slice(0, 24))}: {s.distill.last_error.slice(25)}
              </span>
            </Line>
          )}
        </Part>

        <Part title="Graph">
          <Line name="Facts">{count(s.graph.facts)}</Line>
          <Line name="Names">{count(s.graph.named_things)}</Line>
          <Line name="Files, tickets and pull requests">{count(s.graph.files_tickets_prs)}</Line>
        </Part>

        <section>
          <h2>Largest projects</h2>
          <ul className="mt-3 space-y-1">
            {top.map(([p, n]) => (
              <li key={p}>
                <a
                  href={link("/chats", { project: p })}
                  className="grid grid-cols-[minmax(0,14rem)_1fr_4.5rem] items-center gap-3 rounded-md px-2 py-1 text-sm outline-none hover:bg-muted focus-visible:ring-[3px] focus-visible:ring-ring/50"
                >
                  <span className="truncate" title={projectName(p)}>
                    {projectName(p)}
                  </span>
                  <span aria-hidden className="h-2 rounded-sm bg-primary/70" style={{ width: `${(n / most) * 100}%` }} />
                  <span className="text-right text-muted-foreground tabular-nums">{count(n)}</span>
                </a>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </Page>
  )
}

const useSettings = () => {
  const [round, again] = useState(0)
  const [data, set] = useState<Settings>()
  useEffect(() => {
    tool<Settings>("config", {}).then(set, () => {})
  }, [round])
  return { data, reload: () => again((n) => n + 1) }
}

function Part({ title, about, children }: { title: string; about?: string; children: ReactNode }) {
  return (
    <section>
      <h2>{title}</h2>
      {about && <p className="mt-1 max-w-[70ch] text-sm text-muted-foreground">{about}</p>}
      <dl className="mt-3 divide-y border-y text-sm">{children}</dl>
    </section>
  )
}

function Line({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="grid gap-x-6 gap-y-1 py-2.5 sm:grid-cols-[16rem_1fr] sm:items-center">
      <dt className="text-muted-foreground">{name}</dt>
      <dd className="min-w-0 tabular-nums">{children}</dd>
    </div>
  )
}

function Limit({ value, save }: { value: number; save: (n: string) => void }) {
  const [text, setText] = useState(String(value))
  useEffect(() => setText(String(value)), [value])
  const changed = text !== String(value) && /^\d{1,4}$/.test(text)
  return (
    <form
      className="flex items-center gap-2"
      onSubmit={(e) => {
        e.preventDefault()
        if (changed) save(text)
      }}
    >
      <Input aria-label="Readings a day" inputMode="numeric" className="h-8 w-20 tabular-nums" value={text} onChange={(e) => setText(e.target.value)} />
      <span>readings</span>
      {changed && (
        <Button size="sm" type="submit">
          Save
        </Button>
      )}
    </form>
  )
}
