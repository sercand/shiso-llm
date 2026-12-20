//! Streaming reasoning and tool-call parser for `[THINK]`/`[/THINK]` and
//! `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` output streams.
//!
//! Unlike bracketed XML/JSON tool formats that end every call with an explicit
//! closing tag, each tool call here begins with `[TOOL_CALLS]`, carries its
//! function name, an optional `[CALL_ID]<id>` segment, an `[ARGS]` separator,
//! and a balanced JSON object `{...}` (or directly `{...}` when `[ARGS]` is
//! omitted). The call ends as soon as that top-level JSON object closes, and
//! another `[TOOL_CALLS]` may follow immediately for parallel calls.

use crate::schemes::StreamParser;
use crate::segment::Segment;

/// Opening tag of a reasoning trace.
pub(crate) const THINK_OPEN: &str = "[THINK]";
/// Closing tag of a reasoning trace.
pub(crate) const THINK_CLOSE: &str = "[/THINK]";
/// Opening marker of a tool call.
pub(crate) const TOOL_CALLS: &str = "[TOOL_CALLS]";
/// Optional separator between tool name and call identifier.
pub(crate) const CALL_ID: &str = "[CALL_ID]";
/// Separator between tool name (or call ID) and JSON arguments.
pub(crate) const ARGS: &str = "[ARGS]";

/// Stateful streaming parser for `[THINK]`/`[/THINK]` reasoning and
/// `[TOOL_CALLS]name[ARGS]{...}` tool calls.
#[derive(Debug)]
pub struct MistralStreamParser {
    enable_reasoning: bool,
    enable_tools: bool,
    state: State,
    buffer: String,
    json_scan: JsonObjectScan,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Text,
    Thinking,
    /// Reading tool name until `[CALL_ID]`, `[ARGS]`, or `{`.
    ToolName,
    /// Reading call id after `name[CALL_ID]` until `[ARGS]`.
    ToolCallId {
        name: String,
    },
    /// Reading balanced JSON object arguments for `name`.
    ToolArgs {
        name: String,
        raw: String,
    },
}

/// Incremental scanner for one balanced JSON object `{ ... }`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
enum JsonObjectScan {
    #[default]
    BeforeOpen,
    Scanning {
        depth: usize,
        in_string: bool,
        escaped: bool,
    },
    Complete,
}

impl JsonObjectScan {
    fn reset(&mut self) {
        *self = Self::BeforeOpen;
    }

    const fn in_string(&self) -> bool {
        matches!(
            self,
            Self::Scanning {
                in_string: true,
                ..
            }
        )
    }

    /// Scans `input`, returning `Some(consumed_bytes)` once the top-level JSON
    /// object closes, or `None` if more bytes are needed.
    ///
    /// Leading ASCII whitespace before the opening `{` is skipped; if a
    /// non-whitespace byte other than `{` appears before the object starts,
    /// `Err(())` signals malformed arguments.
    fn advance(&mut self, input: &str) -> Result<Option<usize>, ()> {
        for (idx, ch) in input.char_indices() {
            match self {
                Self::BeforeOpen => {
                    if ch.is_ascii_whitespace() {
                        continue;
                    }
                    if ch == '{' {
                        *self = Self::Scanning {
                            depth: 1,
                            in_string: false,
                            escaped: false,
                        };
                        continue;
                    }
                    return Err(());
                }
                Self::Scanning {
                    depth,
                    in_string,
                    escaped,
                } => {
                    if *in_string {
                        if *escaped {
                            *escaped = false;
                        } else if ch == '\\' {
                            *escaped = true;
                        } else if ch == '"' {
                            *in_string = false;
                        }
                    } else {
                        match ch {
                            '"' => *in_string = true,
                            '{' => *depth += 1,
                            '}' => {
                                *depth -= 1;
                                if *depth == 0 {
                                    *self = Self::Complete;
                                    return Ok(Some(idx + ch.len_utf8()));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Self::Complete => return Ok(Some(idx)),
            }
        }
        Ok(None)
    }
}

impl MistralStreamParser {
    /// Builds a parser with independent toggles for reasoning and tool-call
    /// extraction.
    #[must_use]
    pub fn new(enable_reasoning: bool, enable_tools: bool, in_thinking: bool) -> Self {
        Self {
            enable_reasoning,
            enable_tools,
            state: if enable_reasoning && in_thinking {
                State::Thinking
            } else {
                State::Text
            },
            buffer: String::new(),
            json_scan: JsonObjectScan::default(),
        }
    }

    fn step(&mut self, out: &mut Vec<Segment>) -> bool {
        match self.state {
            State::Text => self.step_text(out),
            State::Thinking => self.step_thinking(out),
            State::ToolName => self.step_tool_name(),
            State::ToolCallId { .. } => self.step_tool_call_id(),
            State::ToolArgs { .. } => self.step_tool_args(out),
        }
    }

    fn step_text(&mut self, out: &mut Vec<Segment>) -> bool {
        let mut best: Option<(usize, &str)> = None;
        let mut check = |tag: &'static str| {
            if let Some(pos) = self.buffer.find(tag)
                && best.is_none_or(|(b, _)| pos < b)
            {
                best = Some((pos, tag));
            }
        };
        if self.enable_reasoning {
            check(THINK_OPEN);
            // Stray closing tag outside thinking is absorbed cleanly.
            check(THINK_CLOSE);
        }
        if self.enable_tools {
            check(TOOL_CALLS);
        }

        if let Some((pos, tag)) = best {
            if pos > 0 {
                out.push(Segment::Text(self.buffer[..pos].to_string()));
            }
            self.buffer.drain(..pos + tag.len());
            match tag {
                THINK_OPEN => {
                    out.push(Segment::ThinkingStart);
                    self.state = State::Thinking;
                }
                TOOL_CALLS => {
                    self.state = State::ToolName;
                }
                // Stray `[/THINK]` outside reasoning is absorbed.
                _ => {}
            }
            return true;
        }

        let mut tags: [&str; 3] = ["", "", ""];
        let mut n = 0;
        if self.enable_reasoning {
            tags[n] = THINK_OPEN;
            n += 1;
            tags[n] = THINK_CLOSE;
            n += 1;
        }
        if self.enable_tools {
            tags[n] = TOOL_CALLS;
            n += 1;
        }
        let hold = hold_back_len(&self.buffer, &tags[..n]);
        let emit = self.buffer.len() - hold;
        if emit > 0 {
            out.push(Segment::Text(self.buffer[..emit].to_string()));
            self.buffer.drain(..emit);
        }
        false
    }

    fn step_thinking(&mut self, out: &mut Vec<Segment>) -> bool {
        let mut best: Option<(usize, &str)> = None;
        let mut check = |tag: &'static str| {
            if let Some(pos) = self.buffer.find(tag)
                && best.is_none_or(|(b, _)| pos < b)
            {
                best = Some((pos, tag));
            }
        };
        check(THINK_CLOSE);
        check(THINK_OPEN);
        if self.enable_tools {
            check(TOOL_CALLS);
        }

        if let Some((pos, tag)) = best {
            if pos > 0 {
                out.push(Segment::Thinking(self.buffer[..pos].to_string()));
            }
            self.buffer.drain(..pos + tag.len());
            match tag {
                THINK_CLOSE => {
                    out.push(Segment::ThinkingEnd);
                    self.state = State::Text;
                }
                TOOL_CALLS => {
                    // A tool call directly from reasoning implicitly closes it.
                    out.push(Segment::ThinkingEnd);
                    self.state = State::ToolName;
                }
                // Re-emitted `[THINK]` inside reasoning is absorbed.
                _ => {}
            }
            return true;
        }

        let mut tags: [&str; 3] = [THINK_CLOSE, THINK_OPEN, ""];
        let n = if self.enable_tools {
            tags[2] = TOOL_CALLS;
            3
        } else {
            2
        };
        let hold = hold_back_len(&self.buffer, &tags[..n]);
        let emit = self.buffer.len() - hold;
        if emit > 0 {
            out.push(Segment::Thinking(self.buffer[..emit].to_string()));
            self.buffer.drain(..emit);
        }
        false
    }

    fn step_tool_name(&mut self) -> bool {
        let mut best: Option<(usize, &str)> = None;
        for tag in [CALL_ID, ARGS, "{"] {
            if let Some(pos) = self.buffer.find(tag)
                && best.is_none_or(|(b, _)| pos < b)
            {
                best = Some((pos, tag));
            }
        }
        let Some((pos, sep)) = best else {
            return false;
        };
        let name = self.buffer[..pos].trim().to_string();
        match sep {
            CALL_ID => {
                self.buffer.drain(..pos + CALL_ID.len());
                self.state = State::ToolCallId { name };
            }
            ARGS => {
                self.buffer.drain(..pos + ARGS.len());
                self.json_scan.reset();
                self.state = State::ToolArgs {
                    name,
                    raw: String::new(),
                };
            }
            "{" => {
                // Leave `{` in the buffer so ToolArgs consumes the full object.
                self.buffer.drain(..pos);
                self.json_scan.reset();
                self.state = State::ToolArgs {
                    name,
                    raw: String::new(),
                };
            }
            _ => return false,
        }
        true
    }

    fn step_tool_call_id(&mut self) -> bool {
        let Some(pos) = self.buffer.find(ARGS) else {
            return false;
        };
        self.buffer.drain(..pos + ARGS.len());
        let name = match std::mem::replace(&mut self.state, State::Text) {
            State::ToolCallId { name } => name,
            _ => String::new(),
        };
        self.json_scan.reset();
        self.state = State::ToolArgs {
            name,
            raw: String::new(),
        };
        true
    }

    fn step_tool_args(&mut self, out: &mut Vec<Segment>) -> bool {
        if self.buffer.is_empty() {
            return false;
        }
        match self.json_scan.advance(&self.buffer) {
            Ok(Some(consumed)) => {
                let tail = self.buffer[..consumed].to_string();
                self.buffer.drain(..consumed);
                let (name, mut raw) = match std::mem::replace(&mut self.state, State::Text) {
                    State::ToolArgs { name, raw } => (name, raw),
                    _ => (String::new(), String::new()),
                };
                raw.push_str(&tail);
                let trimmed = raw.trim();
                let arguments = serde_json::from_str::<serde_json::Value>(trimmed)
                    .map_or_else(|_| trimmed.to_string(), |v| v.to_string());
                out.push(Segment::ToolCall { name, arguments });
                self.json_scan.reset();
                true
            }
            Ok(None) => {
                if let State::ToolArgs { raw, .. } = &mut self.state {
                    raw.push_str(&self.buffer);
                }
                self.buffer.clear();
                false
            }
            Err(()) => {
                // Malformed arguments: release buffered bytes as prose so the
                // stream never stalls.
                let (name, raw) = match std::mem::replace(&mut self.state, State::Text) {
                    State::ToolArgs { name, raw } => (name, raw),
                    _ => (String::new(), String::new()),
                };
                let rest = std::mem::take(&mut self.buffer);
                out.push(Segment::Text(format!(
                    "{TOOL_CALLS}{name}{ARGS}{raw}{rest}"
                )));
                self.json_scan.reset();
                false
            }
        }
    }
}

impl StreamParser for MistralStreamParser {
    fn push(&mut self, text: &str) -> Vec<Segment> {
        if text.is_empty() {
            return Vec::new();
        }
        self.buffer.push_str(text);
        let mut out = Vec::new();
        while self.step(&mut out) {}
        out
    }

    fn finish(&mut self) -> Vec<Segment> {
        let mut out = Vec::new();
        while self.step(&mut out) {}
        let tail = std::mem::take(&mut self.buffer);
        let prev = std::mem::replace(&mut self.state, State::Text);
        self.json_scan.reset();
        match prev {
            State::Text => {
                if !tail.is_empty() {
                    out.push(Segment::Text(tail));
                }
            }
            State::Thinking => {
                if !tail.is_empty() {
                    out.push(Segment::Thinking(tail));
                }
                out.push(Segment::ThinkingEnd);
            }
            State::ToolName => {
                out.push(Segment::Text(format!("{TOOL_CALLS}{tail}")));
            }
            State::ToolCallId { name } => {
                out.push(Segment::Text(format!("{TOOL_CALLS}{name}{CALL_ID}{tail}")));
            }
            State::ToolArgs { name, raw } => {
                out.push(Segment::Text(format!(
                    "{TOOL_CALLS}{name}{ARGS}{raw}{tail}"
                )));
            }
        }
        out
    }

    fn wants_greedy(&self) -> bool {
        match self.state {
            State::ToolName | State::ToolCallId { .. } => true,
            State::ToolArgs { .. } => !self.json_scan.in_string(),
            State::Text => {
                let mut tags: [&str; 2] = ["", ""];
                let mut n = 0;
                if self.enable_reasoning {
                    tags[n] = THINK_OPEN;
                    n += 1;
                }
                if self.enable_tools {
                    tags[n] = TOOL_CALLS;
                    n += 1;
                }
                hold_back_len(&self.buffer, &tags[..n]) > 0
            }
            State::Thinking => hold_back_len(&self.buffer, &[THINK_CLOSE]) > 0,
        }
    }

    fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Thinking)
    }
}

/// Length of the longest suffix of `buf` that is a proper prefix of any
/// non-empty tag in `tags`.
fn hold_back_len(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    let buf_bytes = buf.as_bytes();
    for tag in tags {
        let tag_bytes = tag.as_bytes();
        if tag_bytes.is_empty() {
            continue;
        }
        let max_len = buf_bytes.len().min(tag_bytes.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= best {
                break;
            }
            let start = buf_bytes.len() - len;
            if buf.is_char_boundary(start) && buf_bytes[start..] == tag_bytes[..len] {
                best = len;
                break;
            }
        }
    }
    best
}
