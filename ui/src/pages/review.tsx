import { Check, X } from "lucide-react"
import { useState } from "react"
import { toast } from "sonner"
import { post, type Proposal, useGet } from "@/api"
import { Button } from "@/components/ui/button"
import { Empty, Failed, Page, Waiting, projectName } from "@/parts"
import { TurnLink } from "@/pages/search"

export function Review({ settled }: { settled: () => void }) {
  const { data, error, reload } = useGet<Proposal[]>("/proposals")
  return (
    <Page
      title="To approve"
      about="Rules and preferences found in your chats. Approved ones are shown to every agent at the start of each session, so nothing here counts until you say so."
    >
      {error ? (
        <Failed error={error} retry={reload} />
      ) : !data ? (
        <Waiting rows={4} />
      ) : !data.length ? (
        <Empty title="Nothing is waiting">
          <p>When a finished chat holds something that sounds like a standing rule, it appears here for you to judge. If you let the agent decide, under System, it settles them for you the next time it reads chats.</p>
        </Empty>
      ) : (
        <ul className="divide-y">
          {data.map((p) => (
            <Row
              key={p.id}
              item={p}
              done={() => {
                reload()
                settled()
              }}
            />
          ))}
        </ul>
      )}
    </Page>
  )
}

function Row({ item, done }: { item: Proposal; done: () => void }) {
  const [busy, setBusy] = useState(false)
  const answer = async (approve: boolean) => {
    setBusy(true)
    try {
      await post(`/proposals/${item.id}`, { approve })
      toast(approve ? "Approved. New sessions will follow it." : "Rejected. It will not be suggested again.")
      done()
    } catch (e) {
      toast.error((e as Error).message)
      setBusy(false)
    }
  }
  return (
    <li className="grid gap-x-8 gap-y-4 py-6 first:pt-0 md:grid-cols-[1fr_auto]">
      <div className="min-w-0">
        <p className="max-w-[70ch] text-[0.9375rem] leading-relaxed font-medium">{item.text}</p>
        <p className="mt-1.5 text-sm text-muted-foreground">
          {item.kind === "rule" ? "Rule" : "Preference"} for {item.project === "everywhere" ? "every project" : projectName(item.project)}
        </p>
        <p className="mt-3 max-w-[70ch] text-sm">
          <span className="text-muted-foreground">You said: </span>“{item.quote}”{" "}
          <TurnLink id={item.turn} className="text-primary hover:underline">
            See the chat
          </TurnLink>
        </p>
      </div>
      <div className="flex gap-2 self-start">
        <Button disabled={busy} onClick={() => answer(true)}>
          <Check /> Approve
        </Button>
        <Button disabled={busy} variant="outline" onClick={() => answer(false)}>
          <X /> Reject
        </Button>
      </div>
    </li>
  )
}
