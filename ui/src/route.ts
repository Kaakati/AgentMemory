import { useSyncExternalStore } from "react"

/** The address after `#`: `/chats/<id>?at=5`. A plain hash, so the server knows one page only. */
const read = () => location.hash.slice(1) || "/search"
const watch = (changed: () => void) => {
  addEventListener("hashchange", changed)
  return () => removeEventListener("hashchange", changed)
}

export function useRoute() {
  const at = useSyncExternalStore(watch, read)
  const [path, query] = at.split("?")
  const [, area = "search", id] = path.split("/")
  return { area, id: id && decodeURIComponent(id), query: new URLSearchParams(query) }
}

export function link(path: string, query: Record<string, string | number | undefined | null> = {}) {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null && v !== "") q.set(k, String(v))
  return `#${path}${q.size ? `?${q}` : ""}`
}

export const go = (href: string) => {
  location.hash = href
}

/** Changes the address without a new step in the history. */
export const swap = (href: string) => {
  history.replaceState(null, "", href)
  dispatchEvent(new HashChangeEvent("hashchange"))
}
