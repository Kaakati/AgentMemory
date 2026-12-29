# AgentMemory

Long-term memory for coding agents, in one Rust binary and one SQLite file. It reads the chats your agents already
keep on disk, stores them word for word, and answers over MCP or the command line:

- **Search** by meaning and by keyword, with the date and the exact words.
- **Learn, edit, unlearn**: an agent can be taught rules, preferences and lessons, reword them, and drop them again.
- **A graph of dated facts** next to it: who owns what, what depends on what, what was true when. Every fact quotes
  the turn that proves it.

Everything runs locally; the only network use is downloading the models.

## Install

Needs [Rust](https://rustup.rs) 1.94 or newer.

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
3. **Copies the program** to `~/.agentmemory/bin`.
4. **Installs the plugin** in Claude Code and Codex, whichever is there. `--agent claude` or `--agent codex` picks one.
5. **Starts indexing** your chats in the background.

Run it again to update or repair. `agentmemory uninstall` disconnects both agents and keeps the memory.

**Codex runs a plugin's hooks only after you trust them:** open Codex, type `/hooks`, and approve the four from
agentmemory. The memory tools work without that.

## What the plugin adds

| Hook | Claude Code | Codex | Does |
|---|---|---|---|
| SessionStart | yes | yes | Shows learned rules and a recap of the last chat in this folder |
| UserPromptSubmit | yes | yes | Adds recorded facts about names in the prompt |
| PreToolUse | yes | yes | Checks commands and edits against notes that have a guard |
| Stop | yes | yes | Indexes what is new, in the background |
| SessionEnd | yes | | The same, for the last words of a chat |

Plus the MCP server and a `memory` skill. A hook that fails lets the session carry on. Only a guard you or an agent set can
stop a command. The files are in [plugin](plugin);
`install` fills in the program's path and writes them to `~/.agentmemory/plugin`.

Reads Claude Code, Codex, pi, opencode and Antigravity, plus folders of Markdown notes
(`agentmemory config folders '["~/notes"]'`). Data lives in `~/.agentmemory`, or `AGENTMEMORY_HOME`.

## Teaching it

Everything is a tool over MCP, so any client has full control:

| | |
|---|---|
| Learn | `memory_learn` (rules, preferences, decisions, lessons, how-tos), `memory_remember` (graph facts), `memory_review` (facts from old chats) |
| Edit | `memory_edit` (with history and undo), `memory_correct` (end, redate, retract, alias, rename, merge) |
| Unlearn | `memory_unlearn`: turns, notes, whole chats, facts or entities; delete for good, or hide and restore |
| Recall | `memory_search`, `memory_timeline`, `memory_zoom`, `memory_rerank`, `memory_about`, `memory_entity`, `memory_path`, `memory_learned` |
| Control | `memory_private`, `memory_refresh`, `memory_stats`, `memory_config` |

Rules and preferences reach every new session through the MCP handshake, so clients without hooks get them too. In
Claude Code, hooks also add a recap of the last chat, and recorded facts about names in your prompt.

Chat turns are records and stay word for word. To fix one, teach a note with `corrects`: the old turn then carries the
correction wherever it appears. Deleting asks for a confirmation first, but it is the agent that sends it: the tool
tells it to ask you, and cannot check that it did.

### Guards

A note can act instead of only being read. Give it a pattern, and it is checked before every command or edit:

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
| `block` | Refused every time. Agents cannot set, change or delete these: you do, with `enforce` |

Patterns are regular expressions. An edit counts only if it adds the match. Guards catch an agent that forgets. They are
not a security barrier: one that words the command differently gets past.

## The graph

Two layers, because they deserve different trust:

- **Mentions** are made by rule while indexing: files, tickets, pull requests, and any name already in the graph.
- **Facts** are written by an agent through `memory_remember`, with a fixed set of relations. The server refuses a
  fact whose quote is not in the cited turn, whose quote names neither side, or whose name is suspiciously close to
  an existing one. Nothing is extracted automatically.

A fact has a period. "Billing hosted_on GCP" from June ends "Billing hosted_on AWS", whichever was recorded first, and
`agentmemory entity Billing --at 2026-03` still answers AWS. Deleting a turn deletes the facts only it proved.

```
agentmemory follow Ahmed owns required_by     # which projects depend on the service Ahmed owns?
agentmemory path Ahmed Payroll                # how are these two connected?
```

To fill the graph from old chats, ask an agent: "use memory_review to build the graph". It goes one chat at a time.

## GPU

Jobs of 64 passages or more go to the graphics card, which is looked up anew each time. Questions always run on the CPU.
`agentmemory gpu` shows what is used and how fast. `agentmemory config gpu off` keeps everything on the CPU.

## What is not Rust

SQLite (C), and ONNX Runtime (C++) for the GPU. `cargo build --no-default-features` leaves out ONNX Runtime; the CPU
path uses [rten](https://github.com/robertknight/rten), which is Rust.

## Good to know

- `agentmemory private <folder>` and the `memory_private` tool keep chats out of normal searches.
- `agentmemory rm` deletes from this index only. The agent's own transcript file keeps its copy.
- Of a message longer than 32 passages (about 50,000 characters), the first 24 and last 8 are searchable. All of it is stored.
- Secrets are blanked in stored tool output only, not in chat text.
- Tool output is not stored unless you set `tools` to `apps` or `all`.

## Limits

- Tested on Windows with an NVIDIA card. Linux, macOS, and AMD and Intel cards are supported in the code but untested.
- No sync between machines, and no PDF indexing.
- Search quality has not been benchmarked.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
