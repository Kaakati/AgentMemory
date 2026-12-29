![AgentMemory](docs/banner.png)

# AgentMemory

Long-term memory for coding agents, in one Rust program and one SQLite file. It reads the chats Claude Code, Codex and
others already keep on your disk, stores them word for word, and works out what is worth remembering. Your agents get it
back through MCP and hooks, at the moment it matters.

![How it fits together](docs/architecture.svg)

## What it solves

| Problem | What AgentMemory does |
|---|---|
| Every session starts from zero, and you explain the project again | Shows your rules and a recap of the last chat in that folder when a session starts |
| An agent repeats a mistake that was solved last month | Finished chats are read for lessons. A lesson on your prompt's subject comes up before work starts, and a [guard](#guards) stops the command itself |
| "Why did we choose this?" has no answer | Decisions are kept with the reason and your exact words, linked to the chat |
| Claude Code does not know what you told Codex | One memory for all of them |
| Subagents do not know your rules | They get them when they start |
| Notes go out of date, and nobody notices | Facts have a period. A new one ends the old one, and both stay readable |
| An agent "remembers" something that never happened | Every fact and distilled note must quote a stored turn. The quote is checked before anything is saved |

## Install

Needs [Rust](https://rustup.rs) 1.94 or newer, and Claude Code or Codex.

```
git clone https://github.com/Kaakati/AgentMemory
cd AgentMemory
powershell -ExecutionPolicy Bypass -File install.ps1     # Windows
./install.sh                                             # Linux, macOS
```

That builds it and runs `agentmemory install`, which:

1. **Looks at the graphics card**, and decides from its kind:

   | Card | Uses | Fetches |
   |---|---|---|
   | NVIDIA with the CUDA 13 toolkit | CUDA | cuDNN on Windows (400 MB, NVIDIA's licence) |
   | NVIDIA without it, AMD or Intel on Windows | DirectML | nothing |
   | Apple silicon | Core ML | nothing |
   | None, or not supported | CPU | nothing |

   With several cards, a real one wins over built-in graphics. If the first choice fails, the next one is tried, then the CPU.
2. **Downloads the models** (340 MB, and 1.2 GB more for a GPU) and measures the speed.
3. **Copies the program** to `~/.agentmemory/bin` and makes `agentmemory` a command: on Windows by adding that folder to
   your user PATH, elsewhere by a link in `~/.local/bin`.
4. **Installs the plugin** in Claude Code and Codex, whichever is there. `--agent claude` or `--agent codex` picks one.
5. **Indexes your chats** in the background.
6. **Distills them**: has your own agents read finished chats for what is worth keeping, up to 40 readings a day. This uses your
   Claude or Codex plan. [What is sent, and how to turn it off](#distilling).

Run it again to update or repair. `agentmemory uninstall` disconnects both agents, undoes the PATH change and keeps the memory.

**Codex runs a plugin's hooks only after you trust them:** open Codex, type `/hooks`, and approve the five from
agentmemory. The memory tools work without that.

## Guards

A note can act instead of only being read. Give it a pattern, and it is checked before every command or edit:

![A guard refusing a command](docs/guard.svg)

```
agentmemory learn "Force-pushing lost work in May. Use --force-with-lease." --kind rule \
    --match "git push\b.*(--force|-f)\b" --unless "--force-with-lease"
agentmemory learn "Never edit generated files; change the schema." --on edit --files "/generated/"
agentmemory enforce 1234      # stop agents every time; --off undoes it
```

| Level | What happens |
|---|---|
| `inform` | The call runs, and the agent sees the note with the result |
| `warn` (default) | The call is refused once a session with the note as the reason; repeating it goes through |
| `block` | Refused every time. The memory tools cannot set, change or delete these: you do, with `enforce` |

Patterns are regular expressions. An edit counts only if it adds the match. Guards catch an agent that forgets. They are
not a security barrier: one that words the command differently gets past.

## Distilling

Storing chats is not the same as learning from them. Once a chat has been quiet for 30 minutes, AgentMemory asks the agent
it was held with to pick out what a later session would need.

```mermaid
flowchart LR
  A[Finished chat] --> B[Your messages and the<br>reply before each,<br>secrets blanked]
  B --> C{Same agent as<br>the chat}
  C -->|Claude chat| D[claude -p]
  C -->|Codex chat| E[codex exec]
  D --> F[Proposed entries]
  E --> F
  F --> G{Quote found in<br>the cited turn?}
  G -->|no| H[Refused]
  G -->|yes| I{Compared with<br>similar notes}
  I -->|nothing new| H
  I -->|replaces one| L[Old wording kept<br>as history]
  I -->|new| J[Lessons, decisions,<br>how-tos, facts: saved]
  I -->|new| K[Rules, preferences:<br>wait for you]
```

- **Only proposals.** The reading agent has no shell and no memory tools, so text planted in an old chat cannot make it act.
- **Your words weigh more.** A decision or rule needs a quote from you. A lesson that rests on an agent's own report is
  labelled as such wherever it is shown.
- **You approve rules**, because they steer every later session: `agentmemory pending`, then `approve` or `reject`.
- **No repeats.** Similar notes are found by embedding, then the agent compares them: does the new one add nothing, say
  more, or contradict? A similarity limit alone cannot tell: among real notes, some that differ scored 0.81 and some that
  agree 0.71. On 104 real and 16 made-up pairs Claude Sonnet found all 16 repeats and conflicts, with one false alarm. The later
  chat wins a conflict, whichever was read first. `agentmemory tidy` looks through all stored notes the same way.
- **What is sent:** text of Claude chats goes to Claude and of Codex chats to Codex, never across. Notes, names and facts
  drawn from them are shared memory, so either agent may see those. Private and hidden turns are not sent. Chats of other
  agents are not distilled.
- **What it costs:** at most 40 readings a day, some with a short second question to compare notes, on Claude Haiku, with Sonnet for the comparisons, or Codex's default model. The newest chats go first.
  `agentmemory config distillDaily 10` lowers it, and `agentmemory config distill off` stops it.
- **Deleting a chat** also deletes the notes and facts drawn from it. Rules you approved stay, without the quote.

`agentmemory distill --k 5` does five readings now and prints every entry, kept or refused.

## The graph

![A fact changes over time](docs/timeline.svg)

Two layers, because they deserve different trust:

- **Mentions** are made by rule while indexing: files, tickets, pull requests, and any name already in the graph.
- **Facts** are written by an agent, through `memory_remember` or by distilling, with a fixed set of 23 relations such as
  `owns`, `depends_on`, `hosted_on` and `replaces`. The server refuses a fact whose quote is not in the cited turn, whose
  quote names neither side, or whose name is suspiciously close to an existing one.

A newer fact ends the older one where only one can be true at a time, whichever was recorded first. Deleting a turn
deletes the facts only it proved.

```
agentmemory follow Ahmed owns required_by     # which projects depend on the service Ahmed owns?
agentmemory path Ahmed Payroll                # how are these two connected, and which turns say so?
agentmemory entity Billing --at 2026-03       # what was true in March?
```

## How search works

```mermaid
flowchart LR
  Q[Question] --> K[Keywords<br>SQLite FTS5]
  Q --> M[Meaning<br>768 numbers]
  M --> P[1-bit scan of<br>every passage]
  P --> V[Exact int8 score of<br>the best ones]
  K --> F[Join by rank]
  V --> F
  F --> R[Reranker reads<br>question and passage<br>together]
  R --> A[Hits with date,<br>exact words and id]
```

- **Passages** of up to 1,800 characters, overlapping by 200, so a sentence on the border is found.
- **Two searches.** Keywords find names and error codes. Embeddings (embeddinggemma-300m) find the same thought in other
  words. Reciprocal rank fusion joins the lists without having to compare their scores.
- **A two-step vector search instead of a vector database.** Each embedding is kept twice: one bit per dimension in memory,
  96 bytes a passage, and int8 on disk. Counting differing bits over everything is fast enough to need no index, and the
  int8 vectors then settle the order.
- **A cross-encoder** (jina-reranker-v1-tiny) reads the question with each of the top 32 and sets the final order.

## The hooks

| Hook | Does | Time |
|---|---|---|
| SessionStart | Shows learned rules and a recap of the last chat in this folder | 0.3 s |
| UserPromptSubmit | Adds facts about names in the prompt, and up to three notes on its subject | 25 to 40 ms |
| SubagentStart | Gives subagents the learned rules | 15 ms |
| PreToolUse | Checks commands and edits against guards | 15 ms |
| Stop, SessionEnd | Start indexing in the background | does not wait |

A hook that fails lets the session carry on. SessionEnd is used in Claude Code only.

Times were measured on Windows with 380,000 passages. The prompt check compares words, weighted by how rare they are in
your chats, because loading a model would take seconds. On 1,800 real prompts and up to 30 test notes it spoke up in about 1 of
500, and it found the right note for all 30 requests written to touch one. Those requests were made up for the test, so
expect it to miss some that use quite different words.

## The web interface

```sh
agentmemory ui
```

opens your memory in the browser. The page is part of the program, and it runs until you press Ctrl+C.

![Search: a question typed as asked, with known facts above the matching messages](docs/ui-search.png)

| | |
|---|---|
| Search | Every chat by meaning and keyword, by project, agent and date. A hit opens in its chat, at that message |
| Chats | Read any conversation, hide it from every agent, or delete it |
| To approve | Rules found in your chats, with the words they came from. Approve or reject |
| Notes | Write, edit, put away or delete notes, see earlier wordings, and set their guards |
| Graph | What a name is linked to, since when and who said so, and how two names are connected |
| System | How far indexing and distilling are, and their settings |

<p><img src="docs/ui-notes.png" width="49%" alt="Notes, with a guard on one of the rules"> <img src="docs/ui-graph.png" width="49%" alt="Graph: one project and what it is linked to"></p>

It listens on `127.0.0.1` only. The link carries a new random key for every run, which moves into a cookie that scripts
cannot read and then leaves the address bar. Requests that another website caused are refused, and the page loads nothing
from the internet. Any program running under your account can read the database file itself, with or without this page.

The server is Rust with [Actix](https://actix.rs), the page is React with [shadcn/ui](https://ui.shadcn.com). The built page
is in the repository, so installing needs no Node. After a change in `ui/src`, run `npm ci && npm run build` in `ui/`.

## Teaching it yourself

Everything is a tool over MCP, so any client has full control:

| | |
|---|---|
| Learn | `memory_learn` (rules, preferences, decisions, lessons, how-tos), `memory_remember` (graph facts), `memory_review` (facts from old chats) |
| Edit | `memory_edit` (with history and undo), `memory_correct` (end, redate, retract, alias, rename, merge) |
| Unlearn | `memory_unlearn`: turns, notes, whole chats, facts or entities; delete for good, or hide and restore |
| Recall | `memory_search`, `memory_timeline`, `memory_zoom`, `memory_rerank`, `memory_about`, `memory_entity`, `memory_path`, `memory_learned` |
| Control | `memory_private`, `memory_refresh`, `memory_stats`, `memory_config` |

Or just say it: "remember that we deploy from `release`, never from `main`". Rules and preferences reach every new session
through the MCP handshake, so clients without hooks get them too.

Chat turns are records and stay word for word. To fix one, teach a note with `corrects`: the old turn then carries the
correction wherever it appears. Deleting asks for a confirmation first, but it is the agent that sends it: the tool
tells it to ask you, and cannot check that it did.

## Under the hood

- **No server to keep running.** Agents start `agentmemory mcp` themselves. It speaks JSON-RPC over standard input and
  output. The command line runs the same functions.
- **One file.** Turns, full-text index, vectors, graph and notes share `~/.agentmemory/memory.db`, so a delete is one
  transaction across all of them. SQLite runs in WAL mode, so agents read while the indexer writes. `secure_delete`
  overwrites removed text.
- **Indexing picks up where it stopped.** Only changed files are read, each in one transaction. New text is searchable by
  keyword at once and by meaning after embedding, newest chats first.
- **GPU when it pays off.** Jobs of 64 passages or more go to the graphics card, which is looked up anew each time.
  Questions run on the CPU. On one NVIDIA card it embedded about 450 long passages a second. `agentmemory gpu` measures
  yours, and `agentmemory config gpu off` keeps everything on the CPU.
- **Memory is given back.** An agent session holds about 10 MB until its first search. Searching takes about 0.6 GB for the
  models, which is released after two idle minutes; the next search then takes about two seconds longer. The index of
  meanings stays, about 80 MB for 380,000 passages. Indexing runs in a process of its own that ends when it is done: 0.6 GB
  on the CPU, and up to 2.2 GB for a large job on the graphics card.
- **Pinned models.** Every download is checked against a SHA-256 in the source.
- **Size.** 380,000 passages take 2.4 GB.
- **What is not Rust:** SQLite (C), and ONNX Runtime (C++) for the GPU. `cargo build --no-default-features` leaves out ONNX
  Runtime; the CPU path uses [rten](https://github.com/robertknight/rten), which is Rust.

| File | Holds |
|---|---|
| `readers.rs`, `ingest.rs` | Reading each agent's transcripts, and one indexing run |
| `encoder.rs`, `lean.rs`, `gpu.rs`, `search.rs` | Models, graphics cards, hybrid search |
| `store.rs`, `graph.rs` | The database, facts and paths |
| `learned.rs`, `guard.rs`, `distill.rs` | Notes, guards, distilling |
| `web.rs`, `ui/` | The web interface: server and page |
| `tools.rs`, `mcp.rs`, `main.rs`, `install.rs` | MCP tools and protocol, command line, installer |

## Privacy

- Chats are stored, searched and embedded on your machine. Distilling sends parts of a chat back to the company it was held
  with, and is the only thing that sends any. Notes drawn from it can reach any agent you use. Turn it off with `agentmemory config distill off`.
- `agentmemory private <folder>` and the `memory_private` tool keep chats out of normal searches and out of distilling.
- `agentmemory rm` deletes from this index only. The agent's own transcript file keeps its copy.
- Secrets in known formats are blanked in stored tool output and in what distilling sends. They stay in stored chat text.
- Tool output is not stored unless you set `tools` to `apps` or `all`.

## Limits

- Tested on Windows with an NVIDIA card. Linux, macOS, and AMD and Intel cards are supported in the code but untested.
- Reads Claude Code, Codex, pi, opencode and Antigravity, plus folders of Markdown notes
  (`agentmemory config folders '["~/notes"]'`).
- Of a message longer than 32 passages (about 50,000 characters), the first 24 and last 8 are searchable. All of it is stored.
- No sync between machines, and no PDF indexing.
- Search quality has not been benchmarked.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
