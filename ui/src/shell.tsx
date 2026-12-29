import { Activity, ClipboardCheck, MessagesSquare, Monitor, Moon, NotebookPen, Search, Sun, Waypoints } from "lucide-react"
import { useTheme } from "next-themes"
import { type ComponentType, useEffect } from "react"
import { type Proposal, useGet } from "@/api"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarTrigger,
  useSidebar,
} from "@/components/ui/sidebar"
import { Toaster } from "@/components/ui/sonner"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Chats } from "@/pages/chats"
import { Graph } from "@/pages/graph"
import { Notes } from "@/pages/notes"
import { Review } from "@/pages/review"
import { SearchPage } from "@/pages/search"
import { System } from "@/pages/system"
import { useRoute } from "@/route"

const areas = [
  { id: "search", name: "Search", icon: Search, page: SearchPage },
  { id: "chats", name: "Chats", icon: MessagesSquare, page: Chats },
  { id: "review", name: "To approve", icon: ClipboardCheck, page: Review },
  { id: "notes", name: "Notes", icon: NotebookPen, page: Notes },
  { id: "graph", name: "Graph", icon: Waypoints, page: Graph },
  { id: "system", name: "System", icon: Activity, page: System },
] as const

export function Shell() {
  const { area } = useRoute()
  const { data: waiting = [], reload } = useGet<Proposal[]>("/proposals")
  const now = areas.find((a) => a.id === area) ?? areas[0]
  const Content = now.page as ComponentType<{ settled: () => void }>
  useEffect(() => {
    document.title = `${now.name} · AgentMemory`
  }, [now])
  return (
    <TooltipProvider>
      <SidebarProvider>
        <Areas now={now.id} waiting={waiting.length} />
        <SidebarInset className="min-w-0">
          <div className="flex items-center gap-2 border-b px-3 py-2 md:hidden">
            <SidebarTrigger />
            <span className="text-sm font-medium">{now.name}</span>
          </div>
          <Content key={now.id} settled={reload} />
        </SidebarInset>
        <Toaster position="bottom-right" />
      </SidebarProvider>
    </TooltipProvider>
  )
}

function Areas({ now, waiting }: { now: string; waiting: number }) {
  const { setOpenMobile } = useSidebar()
  const { theme = "system", setTheme } = useTheme()
  return (
    <Sidebar>
      <SidebarHeader className="px-4 pt-4 pb-2">
        <a href="#/search" className="flex items-center gap-2.5 font-semibold text-sidebar-accent-foreground">
          <img src="/icon.svg" alt="" className="size-7" />
          AgentMemory
        </a>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <nav aria-label="Areas">
            <SidebarMenu>
              {areas.map(({ id, name, icon: Icon }) => (
                <SidebarMenuItem key={id}>
                  <SidebarMenuButton asChild isActive={id === now}>
                    <a href={`#/${id}`} aria-current={id === now ? "page" : undefined} onClick={() => setOpenMobile(false)}>
                      <Icon />
                      <span>{name}</span>
                    </a>
                  </SidebarMenuButton>
                  {id === "review" && waiting > 0 && (
                    <SidebarMenuBadge className="bg-wait/15 text-wait tabular-nums" aria-label={`${waiting} waiting`}>
                      {waiting}
                    </SidebarMenuBadge>
                  )}
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </nav>
        </SidebarGroup>
      </SidebarContent>
      <SidebarFooter className="p-3">
        <ToggleGroup type="single" size="sm" value={theme} onValueChange={(v) => v && setTheme(v)} aria-label="Colours">
          <ToggleGroupItem value="system" aria-label="Same as the system">
            <Monitor />
          </ToggleGroupItem>
          <ToggleGroupItem value="light" aria-label="Light">
            <Sun />
          </ToggleGroupItem>
          <ToggleGroupItem value="dark" aria-label="Dark">
            <Moon />
          </ToggleGroupItem>
        </ToggleGroup>
      </SidebarFooter>
    </Sidebar>
  )
}
