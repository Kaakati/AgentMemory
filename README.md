![AgentMemory](docs/banner.png)

# AgentMemory

**Stop explaining your project to every new session.**

AgentMemory gives Claude Code and Codex one long-term memory, built from the chats already on your disk. It brings back
your rules, past lessons and the reasons behind decisions when an agent needs them. It can also stop a command that has
caused trouble before.

It is one Rust program and one SQLite file on your own machine, with no extra account to create and no server to look after.

**[Install](#install)** · [First five minutes](#your-first-five-minutes) · [Guards](#guards-stop-a-repeated-mistake) ·
[Privacy](#privacy) · [Test results](#test-results) · [How it works](#how-it-works) · [Limits](#limits)

![Asking why SQLite was chosen, and getting the known facts and the original messages](docs/ui-search.png)

## What changes

| Without it | With AgentMemory |
|---|---|
| Every session starts from zero | It starts with your rules and a recap of the last chat in that folder |
| An agent repeats a mistake you fixed last month | The lesson can come up before work starts, and a [guard](#guards-stop-a-repeated-mistake) can stop the command itself |
| Nobody remembers why you chose this | You can find the decision with its reason, your exact words and the chat it came from |
| Claude Code doesn't know what you told Codex | Both use the same memory |
| Subagents don't know your rules | They get them when they start |
| Old facts quietly go wrong | A new fact ends the one it replaces, and both stay readable with their dates |
| An agent "remembers" something you never said | Whatever is learned from a chat must quote a stored message, and the quote is checked before anything is saved |

**Already have a `CLAUDE.md` or `AGENTS.md`? Keep it.** It is the right place for what you know every session needs.
AgentMemory covers the rest: what came up in a chat and never got written down.

## Install

You need [Rust](https://rustup.rs) 1.94 or newer, and at least one of the [agents below](#set-up-your-agent). AgentMemory has only
been tested on Windows with an NVIDIA card. The code supports Linux, macOS, and AMD and Intel cards, but nobody has tested
them yet.

```sh
git clone https://github.com/Kaakati/AgentMemory
cd AgentMemory
```

> [!IMPORTANT]
> Once installed, AgentMemory has Claude or Codex read your finished chats for lessons, up to 40 readings a day. This uses
> your plan, and sends parts of each chat back to the company it was held with. [What exactly is sent](#privacy).
>
> To start with this turned off, run `cargo run --release -- config distill off` before the installer.

Then run the installer. On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

On Linux or macOS:

```sh
./install.sh
```

The installer builds the program and then:

1. **Checks your graphics card**, and uses the CPU if there is none it can use.
2. **Downloads the search models**: 340 MB, plus 1.2 GB for a graphics card.
3. **Adds the `agentmemory` command** for your user.
4. **Connects Claude Code and Codex**, whichever you have. [Other agents](#set-up-your-agent) take one command.
5. **Indexes your existing chats** in the background, then starts on the readings described above.

Run the installer again to update or repair. To leave, run `agentmemory uninstall`. It disconnects Claude Code and
Codex and keeps your memory in `~/.agentmemory`; delete that folder to remove the memory too.

<details>
<summary>What each graphics card uses</summary>

| Card | Uses | Extra download |
|---|---|---|
| NVIDIA with the CUDA 13 toolkit | CUDA | cuDNN on Windows (400 MB, NVIDIA's licence) |
| NVIDIA without it, AMD or Intel on Windows | DirectML | none |
| Apple silicon | Core ML | none |
| None, or not supported | CPU | none |

With several cards, a separate card wins over built-in graphics. If the first choice fails, the next one is tried, then the
CPU.

The command is added on Windows by putting `~/.agentmemory/bin` on your user PATH, and elsewhere by a link in
`~/.local/bin`.

</details>

### Set up your agent

Every agent searches the same memory, whichever one a chat was held with.

| | Reads its chats | Memory tools | Reminders and guards | Learns from finished chats |
|---|:-:|:-:|:-:|:-:|
| Claude Code | ✓ | ✓ | ✓ | ✓ |
| Codex | ✓ | ✓ | ✓ | ✓ |
| Antigravity CLI | ✓ | ✓ | – | – |
| opencode | ✓ | ✓ | – | – |
| pi | ✓ | ✓ | – | – |
| Other MCP clients | – | ✓ | – | – |

Run the installer first, then open your agent below.

<details>
<summary><b>Claude Code</b></summary>

The installer connects it. To connect only Claude Code:

```sh
agentmemory install --agent claude
```

Start a new session afterwards. `/mcp` should list agentmemory as connected.

- **Chats read from:** `~/.claude/projects`, or `CLAUDE_CONFIG_DIR` if you set it
- **Remove:** `agentmemory uninstall` (also disconnects Codex)

</details>

<details>
<summary><b>Codex</b></summary>

The installer connects it. To connect only Codex:

```sh
agentmemory install --agent codex
```

Then open Codex, type `/hooks` and approve the five from agentmemory. Codex won't run them until you do. The memory tools
work either way.

- **Chats read from:** `~/.codex/sessions` and `~/.codex/archived_sessions`, or the same folders in `CODEX_HOME`
- **Remove:** `agentmemory uninstall` (also disconnects Claude Code)

</details>

<details>
<summary><b>Antigravity</b></summary>

For the command line version, `agy`:

```sh
agy mcp add agentmemory agentmemory mcp
```

`agy mcp list` should then show it as enabled. The command writes this to `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "agentmemory": { "command": "agentmemory", "args": ["mcp"] }
  }
}
```

- **Chats read from:** `~/.gemini/antigravity-cli/brain`. Chats in the Antigravity desktop app are not read, and connecting
  the app has not been tested.
- **Remove:** `agy mcp remove agentmemory`

</details>

<details>
<summary><b>opencode</b></summary>

```sh
opencode mcp add agentmemory -- agentmemory mcp
```

`opencode mcp list` should then show it as connected. Tested with opencode 1.19.

- **Chats read from:** `~/.local/share/opencode/opencode.db`
- **Remove:** delete the `agentmemory` entry from the file that the command names, in `~/.config/opencode`

</details>

<details>
<summary><b>pi</b></summary>

```sh
pi mcp add agentmemory -- agentmemory mcp
```

`pi mcp list` should then show it as connected, with 18 tools.

- **Chats read from:** `~/.pi/agent/sessions`
- **Remove:** `pi mcp remove agentmemory`

</details>

<details>
<summary><b>Another MCP client</b></summary>

Any client that can start a local MCP server can use the memory. Many take this form:

```json
{
  "mcpServers": {
    "agentmemory": { "command": "agentmemory", "args": ["mcp"] }
  }
}
```

If the client can't find `agentmemory`, use the full path that the installer prints. Its own chats are not read.

</details>

**No reminders in your agent?** Add a line to its instructions, such as `AGENTS.md`: "Before asking me something I may have
told you before, search agentmemory."

## Your first five minutes

Start a new session in a project you have worked on before, and ask in your own words:

> Why did we choose SQLite here?

> What did we decide about the release process last month?

> Remember that we deploy from `release`, never from `main`.

The first two search your past chats. The third saves a rule for future sessions. To look around yourself, open your memory
in the browser:

```sh
agentmemory ui
```

Chats can be found by keyword as soon as they are indexed, and by meaning a little later. `agentmemory stats` shows how far
it is.

## Guards: stop a repeated mistake

An agent can overlook a note in its context. A guard is checked before every command or edit, and speaks up when one
matches:

![A guard refuses a force push, and the agent uses the safe form instead](docs/guard.svg)

Ask your agent to set one up, or do it yourself:

```sh
agentmemory learn "Force-pushing lost work in May. Use --force-with-lease." --kind rule \
    --match "git push\b.*(--force|-f)\b" --unless "--force-with-lease"
agentmemory learn "Never edit generated files; change the schema." --on edit --files "/generated/"
agentmemory enforce 1234      # refuse it every time; --off undoes it
```

| Level | What happens |
|---|---|
| `inform` | The call runs, and the agent sees the note with the result |
| `warn` (default) | The call is refused once per session, with the note as the reason. Repeating it goes through |
| `block` | The call is refused every time. The memory tools cannot set, change or delete this level: you do, with `enforce` |

Patterns are regular expressions, and an edit counts only if it adds the match. Guards catch an agent that forgets. They
are not a security barrier: an agent that words the command differently gets past.

## See and control what it knows

`agentmemory ui` opens a page on your machine that runs until you press Ctrl+C.

<p><img src="docs/ui-notes.png" width="49%" alt="The notes page, with a guard on one of the rules"> <img src="docs/ui-graph.png" width="49%" alt="The graph page, showing one project and what it is linked to"></p>

| Page | What you can do |
|---|---|
| Search | Search every chat by meaning and keyword, filter by project, agent, author and date, and open a result in its chat |
| Chats | Read any conversation, hide it from every agent, or delete it |
| To approve | Approve or reject rules found in your chats, next to the words they came from |
| Notes | Write, edit, put away or delete notes, see earlier wordings, and set guards |
| Graph | See what a name is linked to, since when and who said so, and how two names are connected |
| System | Follow indexing and learning, and change their settings |

Your agents can search, teach, correct and delete through MCP tools. Enforcing guards is left to you. So is approving the
rules found in your chats, unless you [hand that over](#learning-from-finished-chats).

<details>
<summary>All 18 MCP tools</summary>

| | |
|---|---|
| Learn | `memory_learn` (rules, preferences, decisions, lessons, how-tos), `memory_remember` (graph facts), `memory_review` (facts from old chats) |
| Edit | `memory_edit` (with history and undo), `memory_correct` (end, redate, retract, alias, rename, merge) |
| Unlearn | `memory_unlearn`: messages, notes, whole chats, facts or entities; delete for good, or hide and restore |
| Recall | `memory_search`, `memory_timeline`, `memory_zoom`, `memory_rerank`, `memory_about`, `memory_entity`, `memory_path`, `memory_learned` |
| Control | `memory_private`, `memory_refresh`, `memory_stats`, `memory_config` |

Rules and preferences are also sent when an agent connects over MCP, so clients without hooks can show them too.

Chat messages are records and stay word for word. To fix one, teach a note with `corrects`: the old message then carries the
correction wherever it appears.

Deleting asks for a confirmation first, but it is the agent that sends it. The tool tells the agent to ask you, and cannot
check that it did.

</details>

## Privacy

Your chats are stored, indexed and searched on your machine. Text from them leaves it in two ways:

- **When an agent looks something up**, the result becomes part of that session and goes to the company behind the agent,
  like any file it reads. The memory is shared, so Codex can be shown what you told Claude, and the other way round.
- **When finished chats are read for lessons**, parts of a Claude chat go to Claude, and parts of a Codex chat to Codex,
  never across. Notes, names and facts drawn from them are shared, so either agent may see those. Chats of other agents are
  not read. Private and hidden messages are left out, and secrets in known formats are blanked.

What you can do about it:

- **Stop the reading:** `agentmemory config distill off`. Search, guards and the notes you teach keep working.
- **Keep a project out:** `agentmemory private <folder>` keeps its chats out of normal searches and out of the reading.
- **Delete:** `agentmemory rm` deletes messages from this memory and overwrites their text. Deleting a chat also deletes the
  notes and facts drawn from it; rules you approved yourself stay, without the quote. The agent's own transcript file keeps its copy.

What to know:

- **Secrets you typed into a chat** are stored as you typed them.
- **Tool output** is not stored unless you set `tools` to `apps` or `all`. Secrets in known formats are blanked in it.
- **Chats that Codex imported from Claude Code** are kept once. If the original is gone, the copy stays, without its tool output.
- **Messages between agents** are not credited to you, even when an app types them into the chat for you.
- **The web page** listens on `127.0.0.1` only, needs a random key that is new for every run, refuses requests caused by
  other websites, and loads nothing from the internet.
- **The database is a normal file.** Any program running under your account can read it.

## Test results

[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) is a public test of long-term memory: 500 questions, each with
its own history of about 48 past chats. An agent has to answer from what the memory finds.

**AgentMemory gets 97.4% right, and 96.8% on the half nothing was tuned on.** Read the second figure as the fair one.

| Measure | First run | Now |
|---|---:|---:|
| Right answers, all 500 questions | 92.4% | **97.4%** |
| Right answers, the 251 questions nothing was tuned on | 92.8% | **96.8%** |
| A right chat among the first five found | 98.8% | **100%** |

| Kind of question | Right now |
|---|---:|
| Facts about the user | 70 of 70 |
| Facts that changed later | 78 of 78 |
| Dates and elapsed time | 132 of 133 |
| Preferences | 29 of 30 |
| What the assistant said earlier | 54 of 56 |
| Combining several chats | 124 of 133 |

Of the 500, 30 cannot be answered from the chats. It said so for 28 of them.

Between the two runs, the agent began choosing several searches at once, and results began showing more of the text that
matters. In all 13 answers still wrong, the messages marked as needed had reached the agent.

**Before comparing:** Claude Sonnet 5.6 chose the searches, answered and graded. The benchmark itself grades with GPT-4o, and
other projects use other models and limits, so their scores are not like for like. The test is public, so Claude may also
know some of it from training.

[Method, every question's result, and how to repeat it](bench/longmemeval/README.md)

## How it works

![Chats are read into one SQLite file; agents get them back through MCP tools, hooks and the command line](docs/architecture.svg)

### Learning from finished chats

Storing chats is not the same as learning from them. Once a chat has been quiet for 30 minutes, AgentMemory asks the agent
it was held with to pick out what a later session would need. The commands and settings call this distilling.

```mermaid
flowchart LR
  A[Finished chat] --> B[Your messages and the<br>reply before each,<br>secrets blanked]
  B --> C{Same agent as<br>the chat}
  C -->|Claude chat| D[claude -p]
  C -->|Codex chat| E[codex exec]
  D --> F[Proposed entries]
  E --> F
  F --> G{Quote found in the<br>cited message?}
  G -->|no| H[Refused]
  G -->|yes| I{Compared with<br>similar notes}
  I -->|nothing new| H
  I -->|replaces one| L[Old wording kept<br>as history]
  I -->|new| J[Lessons, decisions,<br>how-tos, facts: saved]
  I -->|new| K[Rules, preferences:<br>wait for you, or for an<br>agent if you allow it]
```

- **It can only propose.** The reading agent has no shell and no memory tools, so text planted in an old chat cannot make
  it act.
- **You approve the rules it finds**, because rules steer every later session. `agentmemory pending` lists them; answer
  with `approve` or `reject`.
- **Or let an agent decide.** `agentmemory decide` has the agent a chat was held with judge the waiting rules and say why;
  `--yes` applies its answers. `agentmemory config approveRules auto` does that for all of them, so
  none wait for you.
  - It is told to drop what was meant for one task or came from another agent. It keeps a rule that lets agents skip a
    check, gain access, publish, spend money or delete something only if you plainly meant it as a standing rule.
  - Rules it keeps are marked "approved by an agent", and go when their chat is deleted.
  - `agentmemory pending` also shows the last five that were dropped. `agentmemory approve <id>` brings one back.
  - An agent that tries to turn this on is refused.
- **Your words weigh more.** A decision or rule needs a quote from you. A lesson that rests on an agent's own report is
  labelled that way wherever it is shown.
- **Repeats are caught.** Embeddings find similar notes, then a model decides whether the new one adds nothing, says more
  or contradicts. A similarity score alone cannot tell: some real notes that differed scored 0.81, and some that agreed
  0.71. On 104 real and 16 made-up pairs, Claude Sonnet found all 16 repeats and conflicts, with one false alarm. When two
  notes conflict, the later chat wins.
- **The cost has a ceiling.** At most 40 readings a day, newest chats first, some with a short second question to compare
  notes, or to judge rules if you allow it. `agentmemory config distillDaily 10` lowers the limit.
- **You choose the models.** For Claude chats, Haiku reads, and Sonnet compares notes and judges rules. Change each one on
  the System page of the web UI, or with `agentmemory config learnModel opus`, `compareModel` and `decideModel`: haiku,
  sonnet, opus or fable. Stronger models use more of your plan. Codex chats use Codex's default model.

`agentmemory distill --k 5` does five readings now and prints every entry, kept or refused. `agentmemory tidy` looks for
repeats among all stored notes.

### Facts that change over time

![Billing moved from AWS to GCP: the newer fact ends the older one, and both stay](docs/timeline.svg)

The graph has two layers, because they deserve different trust:

- **Mentions** are found by fixed rules while indexing: files, tickets, pull requests, and any name already in the graph.
- **Facts** are written by an agent, with a fixed set of 23 relations such as `owns`, `depends_on`, `hosted_on` and
  `replaces`. A fact is refused if its quote is not in the cited message, if the quote names neither side, or if a name is
  suspiciously close to an existing one.

Where only one fact can be true at a time, the newer one ends the older, whichever was recorded first. Deleting a message
deletes the facts that only it proved.

```sh
agentmemory follow Ahmed owns required_by     # which projects depend on the service Ahmed owns?
agentmemory path Ahmed Payroll                # how are these two connected, and which messages say so?
agentmemory entity Billing --at 2026-03       # what was true in March?
```

### Search by words and by meaning

```mermaid
flowchart LR
  Q[Question] --> K[Keywords<br>SQLite FTS5]
  Q --> M[Meaning<br>768 numbers]
  M --> P[1-bit scan of<br>every passage]
  P --> V[Exact int8 score of<br>the best ones]
  K --> F[Join by rank]
  V --> F
  F --> R[Reranker reads<br>question and passage<br>together]
  R --> A[Results with date,<br>exact words and id]
```

- **Two searches.** Keywords find names and error codes. Embeddings (embeddinggemma-300m) find the same thought in other
  words. Reciprocal rank fusion joins the two lists without having to compare their scores.
- **Only your words.** `who: user`, or `--who user` on the command line, leaves out what agents wrote. They write far more
  than you do, so this helps when the question is what you wanted or decided.
- **Several angles at once.** An agent can put up to seven more queries in one search, each with its own dates. The lists are
  merged, and the main question counts double.
- **No vector database.** Each embedding is kept twice: one bit per dimension in memory, 96 bytes a passage, and int8 on
  disk. Counting differing bits is fast enough to scan every passage, and the int8 vectors then settle the order.
- **A final check.** A cross-encoder (jina-reranker-v1-tiny) reads the question together with each of the top 32 passages
  and sets the final order.
- **Overlapping passages.** Each holds up to 1,800 characters and shares 200 with the next, so a sentence on the border is
  found.

### Hooks: the right note at the right time

| Hook | What it does | Time |
|---|---|---|
| SessionStart | Shows your rules and a recap of the last chat in this folder | 0.3 s |
| UserPromptSubmit | Adds facts about names in the prompt, and up to three notes on its subject | 25 to 40 ms |
| SubagentStart | Gives subagents your rules | 15 ms |
| PreToolUse | Checks commands and edits against your guards | 15 ms |
| Stop, SessionEnd | Start indexing in the background | does not wait |

Times were measured on Windows with 380,000 passages. If a hook fails, the session carries on. SessionEnd is used in Claude
Code only.

The prompt check compares words, weighted by how rare they are in your chats, because loading a model would take seconds. On
1,800 real prompts and up to 30 test notes, it spoke up in about 1 of 500. It found the right note for all 30 requests
written to touch one. Those requests were made up for the test, so expect it to miss some that use quite different words.

### Memory, disk and speed

| | |
|---|---|
| Agent session before its first search | about 10 MB of RAM |
| While searching | about 0.65 GB, and up to 1 GB for a moment while results are ranked. Released after two idle minutes; the next search then takes about a second longer |
| A search for one question | 0.6 to 0.9 seconds |
| A search with six angles | 1.4 to 2.1 seconds |
| Search index, once loaded | about 80 MB for 380,000 passages |
| Indexing | 0.6 GB on the CPU, up to 2.2 GB for a large job on the graphics card, in a process that ends when it is done |
| Disk | 2.4 GB for 380,000 passages, plus the models |

Jobs of 64 passages or more go to the graphics card, and questions run on the CPU. One NVIDIA card embedded about 450 long
passages a second. `agentmemory gpu` measures yours, and `agentmemory config gpu off` keeps everything on the CPU.

<details>
<summary>Under the hood, for contributors</summary>

- **No server to keep running.** Agents start `agentmemory mcp` themselves, and it speaks JSON-RPC over standard input and
  output. The command line runs the same functions.
- **One file.** Messages, full-text index, vectors, graph and notes share `~/.agentmemory/memory.db`, so a delete is one
  transaction across all of them. SQLite runs in WAL mode, so agents read while the indexer writes, and `secure_delete`
  overwrites removed text.
- **Indexing picks up where it stopped.** Only changed files are read, each in one transaction.
- **Pinned models.** Every download is checked against a SHA-256 in the source.
- **What is not Rust:** SQLite (C), and ONNX Runtime (C++) for the graphics card. `cargo build --no-default-features` leaves
  out ONNX Runtime; the CPU path uses [rten](https://github.com/robertknight/rten), which is Rust.
- **The web interface** is served by [Actix](https://actix.rs), and the page is React with
  [shadcn/ui](https://ui.shadcn.com). The built page is in the repository, so installing needs no Node. After a change in
  `ui/src`, run `npm ci && npm run build` in `ui/`.

| File | Holds |
|---|---|
| `readers.rs`, `ingest.rs` | Reading each agent's transcripts, and one indexing run |
| `encoder.rs`, `lean.rs`, `gpu.rs`, `search.rs` | Models, graphics cards, hybrid search |
| `store.rs`, `graph.rs` | The database, facts and paths |
| `learned.rs`, `guard.rs`, `distill.rs` | Notes, guards, distilling |
| `web.rs`, `ui/` | The web interface: server and page |
| `tools.rs`, `mcp.rs`, `main.rs`, `install.rs` | MCP tools and protocol, command line, installer |

</details>

## Limits

- Tested on Windows with an NVIDIA card only. If you try Linux, macOS, or an AMD or Intel card, please
  [open an issue](https://github.com/Kaakati/AgentMemory/issues) and say how it went.
- It reads chats from Claude Code, Codex, pi, opencode and Antigravity, plus folders of Markdown and text notes
  (`agentmemory config folders '["~/notes"]'`). The installer connects only Claude Code
  and Codex; the others take [one command](#set-up-your-agent).
- In a message longer than 32 passages (about 50,000 characters), the first 24 and last 8 are searchable. All of it is
  stored.
- It does not sync between machines or index PDFs.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
