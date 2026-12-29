import { StrictMode, useEffect, useState } from "react"
import { createRoot } from "react-dom/client"
import { ThemeProvider } from "next-themes"
import { lost } from "@/api"
import { Shell } from "@/shell"
import "@/index.css"

function Lost({ why }: { why: string }) {
  return (
    <main className="grid min-h-svh place-items-center p-6">
      <div className="max-w-md">
        <h1>{why === "key" ? "This tab has no access" : "AgentMemory has stopped"}</h1>
        <p className="mt-2 text-muted-foreground">
          {why === "key"
            ? "Your memory opens only from a link made for this run. Start it again in a terminal and it opens a new tab."
            : "The program behind this page was closed. Start it again in a terminal and it opens a new tab."}
        </p>
        <pre className="mt-4 rounded-md border bg-muted px-3 py-2 font-mono text-sm">agentmemory ui</pre>
      </div>
    </main>
  )
}

function App() {
  const [why, setWhy] = useState("")
  useEffect(() => {
    const on = (e: Event) => setWhy((e as CustomEvent).detail)
    lost.addEventListener("lost", on)
    return () => lost.removeEventListener("lost", on)
  }, [])
  return why ? <Lost why={why} /> : <Shell />
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ThemeProvider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange scriptProps={{ type: "text/plain" }}>
      <App />
    </ThemeProvider>
  </StrictMode>,
)
