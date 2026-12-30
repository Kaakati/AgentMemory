import { Eye, EyeOff, Pencil, Plus, ShieldCheck, Trash2 } from "lucide-react"
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react"
import { toast } from "sonner"
import { type Guard, type Note, get, post, tool, useGet } from "@/api"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { Textarea } from "@/components/ui/textarea"
import { Choose, Confirm, Empty, Failed, Page, Project, Waiting, attempt, date, many, projectName } from "@/parts"
import { TurnLink } from "@/pages/search"
import { link, swap, useRoute } from "@/route"

const kinds = ["rule", "preference", "decision", "lesson", "howto", "fact"]
const kindName = (k: string) => (k === "howto" ? "How-to" : k[0].toUpperCase() + k.slice(1))

export function Notes() {
  const { query } = useRoute()
  const [q, kind, project, away, open] = ["q", "kind", "project", "away", "id"].map((k) => query.get(k) ?? "")
  const change = (next: object) => swap(link("/notes", { q, kind, project, away, ...next }))
  const { data, error, reload } = useGet<Note[]>("/notes")
  const [editing, edit] = useState<Note | "new">()
  const [going, remove] = useState<Note>()

  const shown = useMemo(() => {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean)
    return (data ?? []).filter(
      (n) =>
        (open ? String(n.id) === open : n.hidden === (away === "1")) &&
        (!kind || n.kind === kind) &&
        (!project || n.project === project) &&
        words.every((w) => n.text.toLowerCase().includes(w)),
    )
  }, [data, q, kind, project, away, open])
  const projects = useMemo(() => [...new Set((data ?? []).map((n) => n.project))].sort(), [data])

  return (
    <Page
      title="Notes"
      about="What your agents learned, from you or from finished chats. Rules and preferences are shown in every session; the rest comes up when a request touches it."
      actions={
        <Button onClick={() => edit("new")}>
          <Plus /> New note
        </Button>
      }
    >
      <div className="mb-6 flex flex-wrap items-center gap-2">
        <Input aria-label="Filter notes" placeholder="Filter by word" className="w-full sm:w-56" value={q} onChange={(e) => change({ q: e.target.value })} />
        <Choose label="Kind" all="All kinds" value={kind} options={kinds} name={kindName} onChange={(kind) => change({ kind })} />
        <Choose label="Project" all="All projects" value={project} options={projects} name={projectName} onChange={(project) => change({ project })} />
        <Label className="ml-1 flex items-center gap-2 font-normal">
          <Switch checked={away === "1"} onCheckedChange={(on) => change({ away: on ? "1" : "" })} />
          Put away
        </Label>
        {data && <span className="ml-auto text-sm text-muted-foreground tabular-nums">{many(shown.length, "note")}</span>}
      </div>
      {open && (
        <p className="mb-4 text-sm">
          Showing one note.{" "}
          <a href="#/notes" className="text-primary hover:underline">
            Show all
          </a>
        </p>
      )}
      {error ? (
        <Failed error={error} retry={reload} />
      ) : !data ? (
        <Waiting rows={8} />
      ) : !shown.length ? (
        data.length ? (
          <Empty title={away === "1" ? "Nothing is put away" : "No note fits these filters"}>
            <p>{away === "1" ? "Notes you hide, and repeats that tidying found, are kept here. You can bring them back." : "Try fewer words, or another kind or project."}</p>
          </Empty>
        ) : (
          <Empty title="No notes yet">
            <p>Tell an agent “remember that…”, write one here, or wait: finished chats are read for lessons by themselves.</p>
          </Empty>
        )
      ) : (
        <ul className="divide-y">
          {shown.map((n) => (
            <Row key={n.id} note={n} reload={reload} edit={() => edit(n)} remove={() => remove(n)} />
          ))}
        </ul>
      )}
      {editing && <Editor note={editing === "new" ? undefined : editing} close={() => edit(undefined)} saved={reload} />}
      <Confirm
        open={!!going}
        close={() => remove(undefined)}
        title="Delete this note for good?"
        about="Its history and the facts only it proves go too. To only take it out of use, put it away instead."
        quote={going?.text}
        yes="Delete note"
        act={() => attempt(tool("unlearn", { ids: [going!.id], confirm: true }), "Deleted").then(reload)}
      />
    </Page>
  )
}

function Row({ note, reload, edit, remove }: { note: Note; reload: () => void; edit: () => void; remove: () => void }) {
  const { guard, learned_from: from } = note
  const enforced = guard?.level === "block"
  const [old, setOld] = useState<{ text: string; until: string }[]>()
  const act = (work: Promise<unknown>, done: string) => attempt(work, done).then(reload)
  return (
    <li className="group py-5 first:pt-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-muted-foreground">
        <span className="font-medium text-foreground">{kindName(note.kind)}</span>
        <span>{projectName(note.project)}</span>
        {note.edits > 0 ? (
          <button className="text-primary hover:underline" aria-expanded={!!old} onClick={async () => setOld(old ? undefined : await get(`/notes/${note.id}/earlier`))}>
            edited {date(note.edited)}
          </button>
        ) : (
          <span>{date(note.ts)}</span>
        )}
        {note.every_session && <span>shown every session</span>}
        {from?.said_by === "agent" && <Badge variant="outline">an agent's own finding</Badge>}
        {from?.approved_by_agent && <Badge variant="outline">approved by an agent</Badge>}
      </div>
      <p className="mt-1.5 max-w-[75ch] text-[0.9375rem] leading-relaxed break-words whitespace-pre-wrap">{note.text}</p>
      {old && (
        <ul aria-label="Earlier wordings" className="mt-2 max-w-[75ch] space-y-2 rounded-md bg-muted px-3 py-2 text-sm">
          {old.map((o, i) => (
            <li key={i}>
              <span className="text-muted-foreground">Until {date(o.until)}: </span>
              {o.text}
            </li>
          ))}
        </ul>
      )}
      {from?.quote && (
        <p className="mt-2 max-w-[75ch] text-sm text-muted-foreground">
          From{" "}
          <TurnLink id={from.turn} className="text-primary hover:underline">
            a chat
          </TurnLink>
          : “{from.quote}”
        </p>
      )}
      {guard && <Watch guard={guard} />}
      <div className="mt-3 flex flex-wrap items-center gap-1">
        {note.hidden ? (
          <Button size="sm" variant="outline" onClick={() => act(tool("unlearn", { ids: [note.id], how: "restore" }), "Back in use")}>
            <Eye /> Bring back
          </Button>
        ) : (
          <>
            {guard && (
              <Label className="mr-2 flex items-center gap-2 text-sm font-normal">
                <Switch
                  checked={enforced}
                  onCheckedChange={(on) => act(post(`/notes/${note.id}/enforce`, { on }), on ? "Agents are now stopped every time" : "Agents are now warned once a session")}
                />
                Stop agents every time
              </Label>
            )}
            <Button size="sm" variant="ghost" disabled={enforced} onClick={edit}>
              <Pencil /> Edit
            </Button>
            <Button size="sm" variant="ghost" disabled={enforced} onClick={() => act(tool("unlearn", { ids: [note.id], how: "hide" }), "Put away. You find it under “Put away”.")}>
              <EyeOff /> Put away
            </Button>
          </>
        )}
        <Button size="sm" variant="ghost" className="hover:text-destructive" disabled={enforced} onClick={remove}>
          <Trash2 /> Delete
        </Button>
        {enforced && <span className="text-sm text-muted-foreground">Switch it off to change this note.</span>}
      </div>
    </li>
  )
}

function Watch({ guard }: { guard: Guard }) {
  const code = (s: string) => <code className="rounded bg-muted px-1 py-0.5 font-mono text-[0.8125rem] break-all">{s}</code>
  const what = guard.on === "command" ? "a command matches" : "an edit adds"
  return (
    <p className="mt-2 flex max-w-[75ch] gap-2 text-sm">
      <ShieldCheck className="mt-0.5 size-4 shrink-0 text-wait" />
      <span className="leading-6">
        {guard.level === "block" ? "Stops agents every time" : guard.level === "warn" ? "Stops agents once a session" : "Tells agents"} when{" "}
        {guard.match ? (
          <>
            {what} {code(guard.match)}
          </>
        ) : (
          "an edit touches"
        )}
        {guard.files && (
          <>
            {" "}
            {guard.match && "in "}files like {code(guard.files)}
          </>
        )}
        {guard.unless && <>, unless it has {code(guard.unless)}</>}.
      </span>
    </p>
  )
}

function Field({ id, label, hint, children }: { id: string; label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {hint && <p className="text-sm text-muted-foreground">{hint}</p>}
    </div>
  )
}

function Editor({ note, close, saved }: { note?: Note; close: () => void; saved: () => void }) {
  const [text, setText] = useState(note?.text ?? "")
  const [kind, setKind] = useState(note?.kind ?? "rule")
  const [project, setProject] = useState(note && note.project !== "everywhere" ? note.project : "")
  const [always, setAlways] = useState(note?.every_session ?? true)
  const [guard, setGuard] = useState<Guard | null>(note?.guard ?? null)
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const alert = useRef<HTMLParagraphElement>(null)
  useEffect(() => {
    if (error) alert.current?.scrollIntoView({ block: "nearest" })
  }, [error])

  const save = async () => {
    const where = project || "everywhere"
    const watch = guard && {
      on: guard.on,
      level: guard.level,
      match: guard.match || undefined,
      unless: guard.unless || undefined,
      files: guard.on === "edit" ? guard.files || undefined : undefined,
      evidence: guard.evidence,
    }
    setBusy(true)
    setError("")
    try {
      if (!note) await tool("learn", { text, kind, project: where, every_session: always, guard: watch ?? undefined })
      else {
        const next: Record<string, unknown> = { id: note.id }
        if (text.trim() !== note.text) next.text = text
        if (kind !== note.kind) next.kind = kind
        if (where !== note.project) next.project = where
        if (always !== note.every_session) next.every_session = always
        if (JSON.stringify(watch) !== JSON.stringify(note.guard)) next.guard = watch ?? false
        if (Object.keys(next).length > 1) await tool("edit", next)
      }
      toast(note ? "Saved. The earlier wording is kept." : "Learned")
      saved()
      close()
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }
  const patch = (g: Partial<Guard>) => setGuard({ on: "command", level: "warn", ...guard, ...g })
  return (
    <Dialog open onOpenChange={(o) => o || close()}>
      <DialogContent className="max-h-[90svh] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{note ? "Edit note" : "New note"}</DialogTitle>
          <DialogDescription>One topic, with the reason, so it still makes sense in a few months.</DialogDescription>
        </DialogHeader>
        <form
          className="space-y-5"
          onSubmit={(e) => {
            e.preventDefault()
            save()
          }}
        >
          <Field id="text" label="Note">
            <Textarea id="text" autoFocus required rows={4} value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
          <div className="grid gap-5 sm:grid-cols-2">
            <Field id="kind" label="Kind">
              <Select
                value={kind}
                onValueChange={(k) => {
                  setKind(k)
                  if (!note) setAlways(k === "rule" || k === "preference")
                }}
              >
                <SelectTrigger id="kind" className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {kinds.map((k) => (
                    <SelectItem key={k} value={k}>
                      {kindName(k)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </Field>
            <Field id="project" label="Applies to">
              <Project value={project} onChange={setProject} all="Every project" />
            </Field>
          </div>
          <Label className="flex items-center gap-3 font-normal">
            <Switch checked={always} onCheckedChange={setAlways} />
            Show it at the start of every session
          </Label>
          <div className="space-y-4 border-t pt-5">
            <Label className="flex items-center gap-3 font-normal">
              <Switch checked={!!guard} onCheckedChange={(on) => setGuard(on ? { on: "command", level: "warn" } : null)} />
              Check commands or edits against it
            </Label>
            {guard && (
              <>
                <div className="grid gap-5 sm:grid-cols-2">
                  <Field id="on" label="Look at">
                    <Select value={guard.on} onValueChange={(on) => patch({ on: on as Guard["on"] })}>
                      <SelectTrigger id="on" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="command">Commands</SelectItem>
                        <SelectItem value="edit">File edits</SelectItem>
                      </SelectContent>
                    </Select>
                  </Field>
                  <Field id="level" label="When it matches">
                    <Select value={guard.level} onValueChange={(level) => patch({ level: level as Guard["level"] })}>
                      <SelectTrigger id="level" className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="warn">Stop once a session</SelectItem>
                        <SelectItem value="inform">Only show the note</SelectItem>
                      </SelectContent>
                    </Select>
                  </Field>
                </div>
                <Field
                  id="match"
                  label="Pattern"
                  hint={
                    guard.on === "command" ? "A regular expression for the command." : "A regular expression for the text an edit adds. Empty means any edit to the files below."
                  }
                >
                  <Input
                    id="match"
                    className="font-mono"
                    placeholder={guard.on === "command" ? "git push\\b.*--force" : "\\.unwrap\\(\\)"}
                    value={guard.match ?? ""}
                    onChange={(e) => patch({ match: e.target.value })}
                  />
                </Field>
                {guard.on === "edit" && (
                  <Field id="files" label="Files" hint="A regular expression for the path, written with /.">
                    <Input id="files" className="font-mono" placeholder="/generated/" value={guard.files ?? ""} onChange={(e) => patch({ files: e.target.value })} />
                  </Field>
                )}
                <Field id="unless" label="Except when it has">
                  <Input id="unless" className="font-mono" placeholder="--force-with-lease" value={guard.unless ?? ""} onChange={(e) => patch({ unless: e.target.value })} />
                </Field>
              </>
            )}
          </div>
          {error && (
            <p ref={alert} role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={close}>
              Cancel
            </Button>
            <Button type="submit" disabled={busy || !text.trim()}>
              {busy ? "Saving…" : "Save note"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
