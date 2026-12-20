//! Reasoning and tool-calling schemes supported by shiso.
//!
//! Different model families structure their thinking traces and tool-call payloads
//! using different tag conventions. This module configures and constructs
//! [`StreamParser`] implementations matching each scheme.

use std::sync::Arc;

use crate::mistral::{self, MistralStreamParser};
use crate::prose::TrimmedProse;
use crate::segment::Segment;
use crate::string_params::StringParams;
use crate::tags::{TagParser, TagParserDesc, ToolBody};

/// Which reasoning tags a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningScheme {
    /// No reasoning tags; all tokens are emitted as prose.
    None,
    /// Gemma 4 reasoning channel: `<|channel>thought\n` … `<channel|>`.
    Gemma4,
    /// Qwen 3 reasoning tags: `<think>` … `</think>`.
    Qwen3,
    /// Inkling-2 reasoning block: `<|content_thinking|>` … `<|end_message|>`.
    Inkling2,
    /// Mistral reasoning delimiters: `[THINK]` … `[/THINK]`.
    Mistral,
}

/// Which tool-call tags a stream carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallScheme {
    /// No tool call tags; all tokens are emitted as prose.
    None,
    /// Gemma 4 tool calling: `<|tool_call>call:NAME{...}<tool_call|>`.
    Gemma4,
    /// Qwen 3 tool calling: `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
    Qwen3,
    /// Qwen 3.5 tool calling: the same brackets around an XML body,
    /// `<function=NAME>` wrapping one `<parameter=KEY>` block per argument.
    Qwen35,
    /// Inkling-2 tool calling: `<|content_invoke_tool_json|>{"name": ..., "args": ...}<|end_message|>`.
    Inkling2,
    /// Mistral tool calling: `[TOOL_CALLS]NAME([CALL_ID]ID)?[ARGS]{...}`.
    Mistral,
}

/// A stateful parser over decoded text.
pub trait StreamParser: Send + std::fmt::Debug {
    /// Consumes `text` (any chunking) and returns the segments it completes.
    fn push(&mut self, text: &str) -> Vec<Segment>;

    /// The end of the turn: releases held-back text; an unterminated thinking or
    /// tool block is closed (thinking as `ThinkingEnd`, a tool call as `Text` of
    /// its raw bytes, since a half call is not a call).
    fn finish(&mut self) -> Vec<Segment>;

    /// Whether the next token should be picked greedily because a sampled one
    /// could only break the format here: inside a tool call's tags, or at a
    /// possible closing tag. Prose, reasoning and argument values sample as the
    /// request asked. Parsers with no such structure never ask.
    fn wants_greedy(&self) -> bool {
        false
    }

    /// Whether the text pushed so far leaves the stream inside a reasoning
    /// trace, a half-seen closer included. The caller counts reasoning tokens
    /// with it: a token pushed while this was true, or that made it true, was
    /// spent on the trace. Parsers with no reasoning tags never are.
    fn in_reasoning(&self) -> bool {
        false
    }
}

/// A pass-through parser that emits all text as [`Segment::Text`] without inspecting tags.
#[derive(Debug, Default)]
pub struct PassthroughParser;

impl StreamParser for PassthroughParser {
    fn push(&mut self, text: &str) -> Vec<Segment> {
        if text.is_empty() {
            Vec::new()
        } else {
            vec![Segment::Text(text.to_string())]
        }
    }

    fn finish(&mut self) -> Vec<Segment> {
        Vec::new()
    }
}

/// The reasoning tags a scheme brackets its trace with, `("", "")` for a scheme
/// that has none.
const fn reasoning_tags(reasoning: ReasoningScheme) -> (&'static str, &'static str) {
    match reasoning {
        ReasoningScheme::None => ("", ""),
        ReasoningScheme::Gemma4 => ("<|channel>thought\n", "<channel|>"),
        ReasoningScheme::Qwen3 => ("<think>", "</think>"),
        ReasoningScheme::Inkling2 => ("<|content_thinking|>", "<|end_message|>"),
        ReasoningScheme::Mistral => (mistral::THINK_OPEN, mistral::THINK_CLOSE),
    }
}

/// The tags a scheme brackets a tool call with, and how its body is read.
const fn tool_tags(tools: ToolCallScheme) -> (&'static str, &'static str, ToolBody) {
    match tools {
        ToolCallScheme::None => ("", "", ToolBody::None),
        ToolCallScheme::Gemma4 => ("<|tool_call>", "<tool_call|>", ToolBody::GemmaCall),
        ToolCallScheme::Qwen3 => ("<tool_call>", "</tool_call>", ToolBody::Json),
        ToolCallScheme::Qwen35 => ("<tool_call>", "</tool_call>", ToolBody::QwenXml),
        ToolCallScheme::Inkling2 => (
            "<|content_invoke_tool_json|>",
            "<|end_message|>",
            ToolBody::Json,
        ),
        ToolCallScheme::Mistral => (mistral::TOOL_CALLS, "", ToolBody::None),
    }
}

/// Every tag a model is expected to generate under these schemes: the
/// reasoning brackets, the tool-call brackets, and the string quote a Gemma
/// call body spells its values with.
///
/// What a server must leave pickable. A token whose text is one of these, or
/// part of one, is how the model writes the structure the parser reads; a
/// sampler that kept the model off it would leave it no way to think or to
/// call a tool. Empty spellings are left out.
#[must_use]
pub fn generated_tags(reasoning: ReasoningScheme, tools: ToolCallScheme) -> Vec<&'static str> {
    let (think_open, think_close) = reasoning_tags(reasoning);
    let (tool_open, tool_close, body) = tool_tags(tools);
    let quote = match body {
        ToolBody::GemmaCall => crate::gemma_dict::STRING_QUOTE,
        _ => "",
    };
    let mut tags: Vec<&'static str> = [think_open, think_close, tool_open, tool_close, quote]
        .into_iter()
        .filter(|tag| !tag.is_empty())
        .collect();
    if reasoning == ReasoningScheme::Inkling2 {
        tags.push("<|message_model|>");
        tags.push("<|content_text|>");
    }
    if tools == ToolCallScheme::Mistral {
        tags.push(mistral::ARGS);
        tags.push(mistral::CALL_ID);
    }
    tags
}

/// Whether `prompt` leaves a reasoning block open, so that the turn continuing
/// it starts inside the trace rather than in prose.
///
/// This is a question about the rendered prompt and not about the family,
/// because it is the chat template that decides it and the same template
/// decides it both ways. Qwen 3.5's closes the generation prompt with
/// `<think>\n` when thinking is on - the model then emits the trace and a bare
/// `</think>`, never an opener - and with `<think>\n\n</think>\n\n` when it is
/// off, which is a trace that is already over. Qwen 3's closes it with neither
/// and leaves the opener to the model. One rule reads all three: the trace is
/// open when the last opener in the prompt has no closer after it.
#[must_use]
pub fn resumes_thinking(reasoning: ReasoningScheme, prompt: &str) -> bool {
    let (open, close) = reasoning_tags(reasoning);
    if open.is_empty() {
        return false;
    }
    let Some(last_open) = prompt.rfind(open) else {
        return false;
    };
    match prompt.rfind(close) {
        Some(last_close) => last_close < last_open,
        None => true,
    }
}

/// Builds the parser for a scheme pair. `(None, None)` is a pass-through that emits `Text` only.
///
/// The turn is taken to start in prose, and its prose is passed on verbatim. A
/// caller that has the rendered prompt should use [`parser_for_prompt`] instead,
/// because a template can spend the reasoning opener itself and leave the model
/// nothing to emit but the trace.
#[must_use]
pub fn parser(reasoning: ReasoningScheme, tools: ToolCallScheme) -> Box<dyn StreamParser> {
    build(reasoning, tools, false, Arc::default(), false)
}

/// Builds the parser for a scheme pair, for a turn that continues `prompt`.
///
/// An empty `prompt` is a turn with no rendered text behind it - the raw
/// completions surface, which was never run through a template - and starts in
/// prose with its text verbatim, which is what [`parser`] does. A rendered chat
/// turn has its prose trimmed where the template's structure frames it: the
/// newlines around a trace or a call are not content.
#[must_use]
pub fn parser_for_prompt(
    reasoning: ReasoningScheme,
    tools: ToolCallScheme,
    prompt: &str,
) -> Box<dyn StreamParser> {
    build(
        reasoning,
        tools,
        resumes_thinking(reasoning, prompt),
        Arc::default(),
        !prompt.is_empty(),
    )
}

/// [`parser_for_prompt`], with the request's declared string parameters, so a
/// call body is decoded with the types the caller declared rather than guessed.
#[must_use]
pub fn parser_for_prompt_with(
    reasoning: ReasoningScheme,
    tools: ToolCallScheme,
    prompt: &str,
    strings: Arc<StringParams>,
) -> Box<dyn StreamParser> {
    build(
        reasoning,
        tools,
        resumes_thinking(reasoning, prompt),
        strings,
        !prompt.is_empty(),
    )
}

/// The half every entry shares. `trim_prose` is whether the turn is a rendered
/// chat turn, whose prose is trimmed at the edges its structure gives it.
fn build(
    reasoning: ReasoningScheme,
    tools: ToolCallScheme,
    in_thinking: bool,
    strings: Arc<StringParams>,
    trim_prose: bool,
) -> Box<dyn StreamParser> {
    if reasoning == ReasoningScheme::None && tools == ToolCallScheme::None {
        return Box::new(PassthroughParser);
    }

    if reasoning == ReasoningScheme::Mistral || tools == ToolCallScheme::Mistral {
        let inner = MistralStreamParser::new(
            reasoning == ReasoningScheme::Mistral,
            tools == ToolCallScheme::Mistral,
            in_thinking,
        );
        return if trim_prose {
            Box::new(TrimmedProse::new(inner))
        } else {
            Box::new(inner)
        };
    }

    let (think_open, think_close) = reasoning_tags(reasoning);

    let (tool_open, tool_close, tool_body) = tool_tags(tools);

    let tags = TagParser::new(TagParserDesc {
        think_open,
        think_close,
        tool_open,
        tool_close,
        tool_body,
        in_thinking,
        strings,
    });
    let inner: Box<dyn StreamParser> = if trim_prose {
        Box::new(TrimmedProse::new(tags))
    } else {
        Box::new(tags)
    };
    if reasoning == ReasoningScheme::Inkling2 {
        Box::new(StripEnvelope::new(inner))
    } else {
        inner
    }
}

/// Strips Inkling-2 message envelope control tokens (`<|message_model|>`,
/// `<|content_text|>`, `<|end_message|>`) from emitted prose text segments.
#[derive(Debug)]
struct StripEnvelope {
    inner: Box<dyn StreamParser>,
    pending: String,
}

impl StripEnvelope {
    const TAGS: &'static [&'static str] =
        &["<|message_model|>", "<|content_text|>", "<|end_message|>"];

    const fn new(inner: Box<dyn StreamParser>) -> Self {
        Self {
            inner,
            pending: String::new(),
        }
    }

    fn drain_text(&mut self, incoming: &str, flush: bool) -> String {
        self.pending.push_str(incoming);
        for tag in Self::TAGS {
            if self.pending.contains(tag) {
                self.pending = self.pending.replace(tag, "");
            }
        }
        if flush {
            return std::mem::take(&mut self.pending);
        }
        // Hold back any trailing prefix that could start one of Self::TAGS.
        let mut hold = 0usize;
        let bytes = self.pending.as_bytes();
        let max_len = Self::TAGS.iter().map(|t| t.len()).max().unwrap_or(0);
        let check_from = bytes.len().saturating_sub(max_len);
        for (i, &b) in bytes.iter().enumerate().skip(check_from) {
            if b == b'<' {
                let tail = &self.pending[i..];
                if Self::TAGS.iter().any(|t| t.starts_with(tail)) {
                    hold = tail.len();
                    break;
                }
            }
        }
        let emit_len = self.pending.len() - hold;
        let out = self.pending[..emit_len].to_owned();
        self.pending.drain(..emit_len);
        out
    }

    fn filter_segments(&mut self, segs: Vec<Segment>, flush: bool) -> Vec<Segment> {
        let mut out = Vec::with_capacity(segs.len());
        for seg in segs {
            match seg {
                Segment::Text(t) => {
                    let cleaned = self.drain_text(&t, false);
                    if !cleaned.is_empty() {
                        out.push(Segment::Text(cleaned));
                    }
                }
                other => {
                    let tail = self.drain_text("", true);
                    if !tail.is_empty() {
                        out.push(Segment::Text(tail));
                    }
                    out.push(other);
                }
            }
        }
        if flush {
            let tail = self.drain_text("", true);
            if !tail.is_empty() {
                out.push(Segment::Text(tail));
            }
        }
        out
    }
}

impl StreamParser for StripEnvelope {
    fn push(&mut self, piece: &str) -> Vec<Segment> {
        let segs = self.inner.push(piece);
        self.filter_segments(segs, false)
    }

    fn finish(&mut self) -> Vec<Segment> {
        let segs = self.inner.finish();
        self.filter_segments(segs, true)
    }
}

/// Builds a parser configured for Gemma 4 reasoning and tool calls.
#[must_use]
pub fn gemma4() -> Box<dyn StreamParser> {
    parser(ReasoningScheme::Gemma4, ToolCallScheme::Gemma4)
}

/// Builds a parser configured for Qwen 3 reasoning and tool calls.
#[must_use]
pub fn qwen3() -> Box<dyn StreamParser> {
    parser(ReasoningScheme::Qwen3, ToolCallScheme::Qwen3)
}

/// Builds a parser configured for Qwen 3.5: the same reasoning tags as Qwen 3
/// around an XML tool-call body, for a turn that continues `prompt`.
#[must_use]
pub fn qwen35(prompt: &str) -> Box<dyn StreamParser> {
    parser_for_prompt(ReasoningScheme::Qwen3, ToolCallScheme::Qwen35, prompt)
}

/// Builds a pass-through parser that emits all tokens as prose.
#[must_use]
pub fn passthrough() -> Box<dyn StreamParser> {
    parser(ReasoningScheme::None, ToolCallScheme::None)
}
