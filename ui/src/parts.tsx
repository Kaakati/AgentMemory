import { Check, ChevronsUpDown } from "lucide-react"
import { Fragment, type ReactNode, useState } from "react"
import { toast } from "sonner"
import { useGet } from "@/api"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { Command, CommandEmpty, CommandInput, CommandItem, CommandList } from "@/components/ui/command"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Skeleton } from "@/components/ui/skeleton"

/** `H--Rust-Projects-AgentMemory` is the folder with its separators lost; the drive says nothing. */
export const projectName = (key: string) => (key === "everywhere" ? "Every project" : key.replace(/^[A-Z]--(Users-[^-]+-+)?/i, "") || key)

/** A fact as a sentence: `works_on` reads "works on", and names with underscores stay as they are. */
export const sentence = (says: string) => says.replace(/ (works_on|works_for|reports_to|member_of|depends_on|part_of|hosted_on|located_in|due_on) /, (r) => r.replaceAll("_", " "))

const agents: Record<string, string> = { claude: "Claude Code", codex: "Codex", pi: "pi", opencode: "opencode", antigravity: "Antigravity" }
export const agentName = (id: string) => agents[id] ?? id
export const speaker = (role: string, agent?: string) =>
  role === "user" ? "You" : role === "assistant" ? agentName(agent ?? "Agent") : role === "agent-prompt" ? "Scripted prompt" : agentName(role)

const day = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", year: "numeric" })
const minute = new Intl.DateTimeFormat(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })
export const date = (ts: string | null | undefined) => (ts ? day.format(new Date(ts)) : "no date")
export const time = (ts: string | null | undefined) => (ts ? minute.format(new Date(ts)) : "no date")
export const count = (n: number) => n.toLocaleString()
export const many = (n: number, one: string, more = `${one}s`) => `${count(n)} ${n === 1 ? one : more}`

export function Page({ title, about, actions, children }: { title: string; about?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <div className="mx-auto w-full max-w-5xl px-4 pt-6 pb-16 md:px-8">
      <header className="mb-6 flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
        <div className="min-w-0">
          <h1>{title}</h1>
          {about && <p className="mt-1 max-w-[70ch] text-sm text-muted-foreground">{about}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  )
}

export function Waiting({ rows = 5, say }: { rows?: number; say?: string }) {
  return (
    <div role="status" aria-label={say ?? "Loading"} className="space-y-5">
      {say && <p className="text-sm text-muted-foreground">{say}</p>}
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="space-y-2">
          <Skeleton className="h-3 w-48" />
          <Skeleton className="h-4 w-full" />
          <Skeleton className="h-4 w-3/4" />
        </div>
      ))}
    </div>
  )
}

export function Failed({ error, retry }: { error: string; retry?: () => void }) {
  return (
    <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/5 p-4 text-sm">
      <p className="font-medium text-destructive">That did not work</p>
      <p className="mt-1 break-words">{error}</p>
      {retry && (
        <Button size="sm" variant="outline" className="mt-3" onClick={retry}>
          Try again
        </Button>
      )}
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed px-6 py-10">
      <h2>{title}</h2>
      <div className="mt-1 max-w-[65ch] text-sm text-muted-foreground">{children}</div>
    </div>
  )
}

export function Choose({
  value,
  onChange,
  options,
  all,
  label,
  name = (v) => v,
}: {
  value: string
  onChange: (v: string) => void
  options: string[]
  all: string
  label: string
  name?: (v: string) => string
}) {
  const [open, setOpen] = useState(false)
  const pick = (v: string) => {
    onChange(v)
    setOpen(false)
  }
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" role="combobox" aria-expanded={open} aria-label={label} className="max-w-64 justify-between font-normal">
          <span className="truncate">{value ? name(value) : all}</span>
          <ChevronsUpDown className="opacity-60" />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="w-80 p-0" align="start">
        <Command>
          <CommandInput placeholder="Type to narrow down" />
          <CommandList>
            <CommandEmpty>Nothing with that name.</CommandEmpty>
            {["", ...options].map((o) => (
              <CommandItem key={o} value={o || all} onSelect={() => pick(o)}>
                <Check className={o === value ? "" : "invisible"} />
                <span className="truncate">{o ? name(o) : all}</span>
              </CommandItem>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  )
}

export function Project({ value, onChange, all = "All projects" }: { value: string; onChange: (v: string) => void; all?: string }) {
  const { data = [] } = useGet<string[]>("/projects")
  return <Choose value={value} onChange={onChange} options={data} all={all} label="Project" name={projectName} />
}

/** Runs a change and says how it went. */
export async function attempt(work: Promise<unknown>, done: string) {
  try {
    await work
    toast(done)
    return true
  } catch (e) {
    toast.error((e as Error).message)
    return false
  }
}

export function Confirm({
  title,
  about,
  quote,
  yes,
  open,
  close,
  act,
}: {
  title: string
  about: string
  quote?: string
  yes: string
  open: boolean
  close: () => void
  act: () => void
}) {
  return (
    <AlertDialog open={open} onOpenChange={(o) => o || close()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{about}</AlertDialogDescription>
        </AlertDialogHeader>
        {quote && <p className="line-clamp-4 rounded-md bg-muted p-3 text-sm">{quote}</p>}
        <AlertDialogFooter>
          <AlertDialogCancel>Keep it</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={act}>
            {yes}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

const inline = (text: string) =>
  text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/g).map((s, i) =>
    s.startsWith("**") && s.length > 4 ? (
      <strong key={i}>{s.slice(2, -2)}</strong>
    ) : s.startsWith("`") && s.length > 2 ? (
      <code key={i} className="rounded bg-muted px-1 py-0.5 font-mono text-[0.875em]">
        {s.slice(1, -1)}
      </code>
    ) : (
      <Fragment key={i}>{s}</Fragment>
    ),
  )

/** Chat text as written, with code blocks, code and bold set apart. Everything else stays literal. */
export function Words({ text }: { text: string }) {
  return (
    <div className="space-y-3 text-[0.9375rem] leading-relaxed">
      {text.split(/^(```[^\n]*\n[\s\S]*?(?:^```[^\S\n]*$|$(?![\s\S])))/m).map((part, i) =>
        part.startsWith("```") ? (
          <pre key={i} className="max-h-96 overflow-auto rounded-md border bg-muted/60 p-3 font-mono text-[0.8125rem] leading-normal">
            {part.replace(/^```[^\n]*\n/, "").replace(/\n?```\s*$/, "")}
          </pre>
        ) : (
          part.trim() && (
            <div key={i} className="max-w-[75ch] break-words whitespace-pre-wrap">
              {inline(part.trim())}
            </div>
          )
        ),
      )}
    </div>
  )
}
