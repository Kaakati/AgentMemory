//! Pure text rules: chunking, what counts as conversation, secrets, identifiers and dates.

use anyhow::{Result, bail};
use chrono::{DateTime, Days, NaiveDate, SecondsFormat, Utc};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

pub fn sha(text: &str) -> String {
    Sha256::digest(text.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Claude Code's folder name for a working directory; every agent's chats are filed under it.
pub fn project_key(cwd: &str) -> String {
    cwd.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect()
}

pub fn iso(time: std::time::SystemTime) -> String {
    DateTime::<Utc>::from(time).to_rfc3339_opts(SecondsFormat::Millis, true)
}

pub fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

/// A user's date as a comparable UTC timestamp. `end` moves a bare day or month to the moment it is over.
pub fn parse_time(input: &str, end: bool) -> Result<String> {
    let s = &input.trim().replace('/', "-");
    if let Ok(t) = DateTime::parse_from_rfc3339(s) {
        return Ok(t.with_timezone(&Utc).to_rfc3339_opts(SecondsFormat::Millis, true));
    }
    let (day, after) = if let Ok(d) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        (d, d.checked_add_days(Days::new(1)))
    } else if let Ok(d) = NaiveDate::parse_from_str(&format!("{s}-01"), "%Y-%m-%d") {
        (d, d.checked_add_months(chrono::Months::new(1)))
    } else if let (4, Ok(y)) = (s.len(), s.parse::<i32>()) {
        (
            NaiveDate::from_ymd_opt(y, 1, 1).unwrap_or_default(),
            NaiveDate::from_ymd_opt(y + 1, 1, 1),
        )
    } else {
        bail!("{input:?} is not a date; use 2026-09-01, 2026-09, 2026 or a full time such as 2026-09-01T12:00:00Z");
    };
    Ok(format!(
        "{}T00:00:00.000Z",
        if end { after.unwrap_or(day) } else { day }
    ))
}

const CHUNK: usize = 1800;
const OVERLAP: usize = 200;

/// Splits a message into overlapping passages that end on a paragraph, sentence or word.
pub fn chunks(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = text.floor_char_boundary(start + CHUNK);
        if end < text.len() {
            let floor = text.ceil_char_boundary(start + CHUNK * 6 / 10);
            let window = &text[floor..end];
            let cut = window.rfind("\n\n").map(|i| i + 2).or_else(|| {
                [". ", "! ", "? ", ".\n"]
                    .iter()
                    .filter_map(|p| window.rfind(p))
                    .max()
                    .map(|i| i + 1)
            });
            if let Some(i) = cut.or_else(|| window.rfind(' ').map(|i| i + 1)) {
                end = floor + i;
            }
        }
        let piece = text[start..end].trim();
        if !piece.is_empty() {
            out.push(piece);
        }
        if end >= text.len() {
            break;
        }
        start = text
            .floor_char_boundary(end - OVERLAP)
            .max(text.ceil_char_boundary(start + 1));
    }
    out
}

const INDEXED: usize = 32;

/// The passages worth indexing: all of a normal message, the start and the end of a giant paste. One pasted log can
/// otherwise outweigh a month of conversation. The full text is stored either way.
pub fn passages(text: &str) -> Vec<&str> {
    let mut all = chunks(text);
    if all.len() > INDEXED {
        all.drain(INDEXED * 3 / 4..all.len() - INDEXED / 4);
    }
    all
}

/// Openings of messages that the harness wrote, not a person. Stored, never searched.
const INJECTED: [&str; 24] = [
    "Base directory for this skill:",
    "<command-message>",
    "<command-name>",
    "<local-command-caveat>",
    "<local-command-stdout>",
    "<bash-stdout>",
    "<system-reminder>",
    "<task-notification>",
    "<subagent_notification>",
    "This session is being continued from a previous conversation",
    "<artifact-content-authored-by-others/>",
    "# AGENTS.md instructions",
    "<environment_context>",
    "<user_shell_command>",
    "<turn_aborted>",
    "<recommended_plugins>",
    "<external_",
    "<codex_internal_context",
    "<goal_context>",
    "<hook_prompt",
    "<skill>",
    "<skills_instructions>",
    "Warning: apply_patch was requested via ",
    "Warning: The maximum number of unified exec processes you can keep open is",
];

pub fn is_injected(text: &str) -> bool {
    INJECTED.iter().any(|m| text.starts_with(m))
}

/// Whether a message typed into a chat came from another agent. Apps that run a team of agents pass on what they tell
/// each other as if the user had typed it, under a heading such as `[Message from Principal Engineer]`.
pub fn by_an_agent(text: &str) -> bool {
    static HEADING: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"^\[(?:(?:Message|Escalation|(?:Task|Request|Goal) #\d+) from |(?:Report|Unclaimed|Reminder|App restarted|Updates since your last turn)\]|\d+ messages arrived while you were working|Goal check-in |Request #\d+ was passed up by |[^\]\n]{1,80}'s answers to your request #\d+\])",
        )
        .expect("valid pattern")
    });
    // The owner's words can be passed on the same way, alone or among others.
    let owner = |line: &str| line.starts_with('[') && line.to_lowercase().contains("the owner]");
    const OPENINGS: [&str; 4] = [
        "<project_claude_message ",
        "<teammate-message ",
        "Another Claude session sent a message",
        "Here is a note offered by a side agent:",
    ];
    if OPENINGS.iter().any(|o| text.starts_with(o)) {
        return true;
    }
    HEADING.is_match(text) && !text.starts_with("[Owner's ") && !text.lines().any(owner)
}

static SECRETS: LazyLock<Vec<(&str, Regex)>> = LazyLock::new(|| {
    [
        ("anthropic-key", r"\bsk-ant-(?:api03|admin01)-[a-zA-Z0-9_\-]{93}AA"),
        (
            "aws-access-token",
            r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z2-7]{16}\b",
        ),
        ("github-token", r"\bgh[opusr]_[0-9a-zA-Z]{36}"),
        ("github-fine-grained-pat", r"github_pat_\w{82}"),
        ("linear-api-key", r"lin_api_[a-zA-Z0-9]{40}"),
        ("npm-access-token", r"(?i)\bnpm_[a-z0-9]{36}\b"),
        (
            "openai-api-key",
            r"\bsk-(?:(?:proj|svcacct|admin)-[A-Za-z0-9_-]{58,74}|[a-zA-Z0-9]{20})T3BlbkFJ[A-Za-z0-9_-]{20,74}",
        ),
        (
            "private-key",
            r"(?i)-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----[\s\S]{64,}?KEY(?: BLOCK)?-----",
        ),
        ("slack-token", r"\b(?:xox[bpe]|xapp)-[0-9]+-[A-Za-z0-9-]{20,}"),
        (
            "slack-webhook-url",
            r"hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9+/]{43,56}",
        ),
    ]
    .into_iter()
    .map(|(id, re)| (id, Regex::new(re).expect("secret pattern")))
    .collect()
});

pub fn redact(text: &str) -> String {
    let mut out = std::borrow::Cow::Borrowed(text);
    for (id, re) in SECRETS.iter() {
        if re.is_match(&out) {
            out = re.replace_all(&out, format!("[REDACTED:{id}]")).into_owned().into();
        }
    }
    out.into_owned()
}

static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://[^\s)>\]]+").expect("url"));
static FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?:[A-Za-z]:)?[\w.@\-/\\]*[\w\-]\.(?:tsx|jsx|jsonl|json|yaml|yml|toml|mjs|cjs|mts|sql|cmd|ps1|sh|ts|js|md|rs|py|go|rb|java|kt|swift",
        r"|cpp|hpp|cc|cs|php|vue|svelte|html|scss|css|proto|tf|gradle)\b(?::\d{1,6}(?:-\d{1,6})?)?"
    ))
    .expect("file")
});
static PR: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?:^|[\s(])#(\d{1,6})\b").expect("pr"));
static TICKET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([A-Z]{2,6})-\d{1,6}\b").expect("ticket"));

/// A file, ticket or pull request named in a message.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Identifier {
    pub kind: &'static str,
    pub name: String,
}

/// Names of project things in a message, at most `limit`. Files lose their line number and the checkout folder.
pub fn identifiers(text: &str, cwd: Option<&str>, ticket_prefixes: &[String], limit: usize) -> Vec<Identifier> {
    let text = URL.replace_all(text, " ");
    let mut out: Vec<Identifier> = Vec::new();
    let mut add = |kind, name: String| {
        let id = Identifier { kind, name };
        if out.len() < limit && !out.contains(&id) {
            out.push(id);
        }
    };
    for m in TICKET.captures_iter(&text) {
        if ticket_prefixes.iter().any(|p| *p == m[1]) {
            add("ticket", m[0].to_owned());
        }
    }
    for m in PR.captures_iter(&text) {
        add("pr", format!("#{}", &m[1]));
    }
    for m in FILE.find_iter(&text) {
        if let Some(name) = file_name(m.as_str(), cwd) {
            add("file", name);
        }
    }
    out
}

/// One spelling per file: forward slashes, relative to the checkout, no line number.
pub fn file_name(raw: &str, cwd: Option<&str>) -> Option<String> {
    let path = raw.replace('\\', "/");
    let path = match path.rsplit_once(':') {
        Some((head, line)) if head.len() > 1 && line.starts_with(|c: char| c.is_ascii_digit()) => head.to_owned(),
        _ => path,
    };
    if let Some(cwd) = cwd {
        let root = format!("{}/", cwd.replace('\\', "/").trim_end_matches('/'));
        if path.is_char_boundary(root.len())
            && path.len() > root.len()
            && path[..root.len()].eq_ignore_ascii_case(&root)
        {
            return Some(path[root.len()..].to_owned());
        }
    }
    let path = path.trim_start_matches("./");
    (!path.is_empty() && path.len() <= 200 && !path.starts_with('.')).then(|| path.to_owned())
}

/// The message around `passage`, at most `width` bytes, on one line.
pub fn excerpt(message: &str, passage: Option<&str>, width: usize) -> String {
    let at = passage.and_then(|p| message.find(p)).unwrap_or(0);
    let from = message.floor_char_boundary(at.min(message.len().saturating_sub(width)));
    let to = message.floor_char_boundary(from + width);
    let body = message[from..to].split_whitespace().collect::<Vec<_>>().join(" ");
    format!(
        "{}{body}{}",
        if from > 0 { "…" } else { "" },
        if to < message.len() { "…" } else { "" }
    )
}

/// How two spellings of one name compare: lower case, punctuation as spaces, no leading article.
pub fn norm(name: &str) -> String {
    let words = name_words(name);
    let start = usize::from(words.len() > 1 && words[0] == "the");
    words[start..].join(" ")
}

pub fn name_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_long_text_and_respect_char_boundaries() {
        assert_eq!(chunks("  hi  "), ["hi"]);
        assert!(chunks(" \n ").is_empty());
        let text = "Þetta er setning með íslenskum stöfum. ".repeat(200);
        let parts = chunks(&text);
        assert!(parts.len() > 3 && parts.iter().all(|p| p.len() <= CHUNK));
        let paste = passages(&"line of a log. ".repeat(20_000)).len();
        assert_eq!(paste, INDEXED);
        let solid = "é".repeat(5000);
        assert!(chunks(&solid).iter().map(|p| p.len()).sum::<usize>() >= solid.len());
    }

    #[test]
    fn identifiers_are_normalised() {
        let ids = identifiers(
            r"See H:\app\src\main.rs:12 and src/main.rs, SHA-41, UTF-8, #164, https://x.dev/a.js",
            Some(r"H:\app"),
            &["SHA".into()],
            24,
        );
        let names: Vec<_> = ids.iter().map(|i| (i.kind, i.name.as_str())).collect();
        assert_eq!(names, [("ticket", "SHA-41"), ("pr", "#164"), ("file", "src/main.rs")]);
    }

    #[test]
    fn agents_messages_are_told_from_the_users() {
        for text in [
            "[Message from Principal QA Engineer] Heads-up",
            "[Task #2806 from QA] Gate",
            "[Report] Task #7 done",
            "Another Claude session sent a message:\n<teammate-message teammate_id=\"qa\">",
            "[2 messages arrived while you were working. Read them all]\n\n[Message from QA] Hi",
            "[Chief Executive Officer's answers to your request #254]\n1. Yes",
        ] {
            assert!(by_an_agent(text), "{text}");
        }
        for text in [
            "[Image #3] fix this",
            "<wake reason=\"mention\"><message from=\"human\">This one is floating</message></wake>",
            "Message from QA",
            "[Request interrupted by user]",
            "[Owner's answers to your request #217]\nFull overhaul",
            "[6 messages arrived while you were working.]\n\n[From the owner] start now",
        ] {
            assert!(!by_an_agent(text), "{text}");
        }
    }

    #[test]
    fn dates_and_secrets() {
        assert_eq!(parse_time("2026-09-30", true).unwrap(), "2026-10-01T00:00:00.000Z");
        assert_eq!(parse_time("2026-02", false).unwrap(), "2026-02-01T00:00:00.000Z");
        assert_eq!(
            parse_time("2026-09-01T12:00:00+02:00", false).unwrap(),
            "2026-09-01T10:00:00.000Z"
        );
        assert_eq!(parse_time("2026/09/30", false).unwrap(), "2026-09-30T00:00:00.000Z");
        assert!(parse_time("last week", false).is_err());
        assert_eq!(
            redact(&format!("t=ghp_{} ok", "a".repeat(36))),
            "t=[REDACTED:github-token] ok"
        );
    }
}
