import { useCallback, useEffect, useState } from "react"

export type Guard = { on: "command" | "edit"; match?: string; unless?: string; files?: string; level: "inform" | "warn" | "block"; evidence?: number }
export type Note = {
  id: number
  kind: string
  project: string
  every_session: boolean
  text: string
  ts: string | null
  edited: string | null
  edits: number
  hidden: boolean
  guard: Guard | null
  learned_from: { turn: number | null; quote: string; said_by: "user" | "agent"; approved_by_agent: boolean } | null
}
export type Proposal = { id: number; kind: string; project: string; text: string; quote: string; turn: number }
export type Chat = { session: string; agent: string; project: string; turns: number; asked: number; from: string | null; to: string | null; first: string }
export type Turn = { id: number; ts: string | null; role: string; text: string; cut: boolean }
export type ChatPage = { session: string; agent: string; project: string; total: number; skip: number; turns: Turn[] }
export type Hit = { id: number; ts: string | null; who: string; project: string; path?: string; text: string }
export type Found = { hits: Hit[]; facts?: { says: string; from: string; evidence: { id: number }[] }[]; warning?: string }
export type Thing = { id: number; name: string; kind: string; facts?: number }
export type Fact = {
  id: number
  subject: Thing
  relation: string
  object: { id: number | null; name: string | null; kind: string | null }
  value: string | null
  from: string
  to: string | null
  evidence: { turn: number; quote: string; ts: string | null; session: string | null }[]
}
export type Status = {
  version: string
  turns: Record<string, number>
  agents: Record<string, number>
  projects: Record<string, number>
  passages: number
  passages_waiting_for_embedding: number
  graph: { facts: number; named_things: number; files_tickets_prs: number; mentions: number }
  distill: { on: boolean; approve_auto: boolean; models: Record<string, string>; calls_today: number; calls_a_day: number; chats_waiting: number; rules_waiting_for_the_user: number; last_error: string | null }
  last_sweep: string | null
  database: { path: string; megabytes: number }
}

/** Set once the server says this browser has no key, or is gone. */
export const lost = new EventTarget()

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, { ...init, headers: { "x-agentmemory": "1", "content-type": "application/json" } })
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    lost.dispatchEvent(new CustomEvent("lost", { detail: "stopped" }))
    throw new Error("AgentMemory is not running")
  }
  if (res.status === 401) lost.dispatchEvent(new CustomEvent("lost", { detail: "key" }))
  const body = await res.json().catch(() => ({ error: `the server answered ${res.status}` }))
  if (!res.ok) throw new Error(body.error)
  return body as T
}

export const get = <T>(path: string, signal?: AbortSignal) => request<T>(path, { signal })
export const post = <T>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) })
export const tool = <T>(name: string, args: object, signal?: AbortSignal) => request<T>("/call", { method: "POST", body: JSON.stringify({ tool: `memory_${name}`, args }), signal })

type Loaded<T> = { data?: T; error?: string; loading: boolean; reload: () => void }

/** Loads again whenever `key` changes; null loads nothing. Old data stays until new data is there. */
export function useLoad<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>): Loaded<T> {
  const [state, set] = useState<{ key?: string | null; data?: T; error?: string }>({})
  const [round, again] = useState(0)
  useEffect(() => {
    if (key === null) return
    const stop = new AbortController()
    load(stop.signal).then(
      (data) => set({ key, data }),
      (e: Error) => stop.signal.aborted || set({ key, error: e.message }),
    )
    return () => stop.abort()
    // `key` stands for everything `load` depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, round])
  const current = state.key === key
  return {
    data: key === null ? undefined : state.data,
    error: current ? state.error : undefined,
    loading: key !== null && !current,
    reload: useCallback(() => again((n) => n + 1), []),
  }
}

export const useGet = <T>(path: string | null) => useLoad<T>(path, (signal) => get<T>(path!, signal))
