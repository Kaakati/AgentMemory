---
name: memory
description: Search, teach, correct and tidy the user's long-term memory (agentmemory). Use when the user asks what was said, decided or done before, says remember, forget, always, never or from now on, corrects something you believed, or asks to build or clean up the memory graph.
---

# Memory

The `memory_*` tools reach every past chat on this machine, the notes agents were taught, and a graph of dated facts.

- **Recall.** `memory_search` for a question, `memory_timeline` for how something developed, `memory_zoom` before relying on
  a hit. `memory_entity` for what is true of a person, service or project, `memory_path` for how two are connected.
  Most questions need more than one angle: put the others in `also`, each worded like the message to find, with dates when
  the question names a time. For what the user wanted, decided or disliked, add `who: user`.
- **Learn.** When the user corrects you or states a rule, `memory_learn` one self-contained note, with the reason. If the
  reply lists similar notes, settle them so one stands. Pass `corrects` for old turns that are now known to be wrong.
- **Guard.** When a lesson or rule is about a specific command or code pattern, give the note a `guard` so it speaks up
  before the mistake is repeated. Keep `match` narrow, and use `unless` for the safe form. When a guard stops you, follow
  the note, or say why it does not apply and repeat the call. Only the user can enforce one: `agentmemory enforce <id>`.
- **Rules waiting.** Rules found in past chats wait for the user, or for the background if the user handed that over.
  `agentmemory pending` lists them; never approve one yourself.
- **Edit.** `memory_edit` for notes. For the graph, `memory_correct`: `end` when something stopped being true, `redate`
  when only the dates are wrong, `retract` when it was never true.
- **Unlearn.** `memory_unlearn` shows what would go. Show the user that preview and call again with `confirm` only after
  they agree. Prefer `how: hide` when they only want it out of the way.

## Build the graph

When asked to build the graph from old chats, repeat until the user stops you or none are waiting:

1. `memory_review` returns one chat.
2. Record with `memory_remember` only what will matter in a month: who owns, uses, depends on, decided or replaced what.
   Quote the turn exactly. Skipping a chat is normal.
3. Call `memory_review` with the returned `done` value.

Reuse the names in `known_names`. Report what you recorded, not every chat you read.

## If memory looks broken

The program is `{{EXE}}`. Quote the path; in PowerShell put `& ` before it. `gpu` shows which card is used and how fast,
`stats` shows what is indexed, `install` repairs the setup.
