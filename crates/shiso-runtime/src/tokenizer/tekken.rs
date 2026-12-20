//! Loader for Mistral Tekken (`tekken.json`) vocabularies and the built-in
//! Tekken v15 chat template.
//!
//! A `tekken.json` document stores:
//! - `config`: regex pre-tokenization `pattern`, `default_vocab_size`,
//!   `default_num_special_tokens`, and `version` (e.g. `"v15"`).
//! - `special_tokens`: control and marker tokens occupying IDs
//!   `0..default_num_special_tokens`.
//! - `vocab`: base64-encoded byte sequences in BPE merge-rank order occupying
//!   IDs `default_num_special_tokens..default_vocab_size`, starting with the
//!   256 raw single bytes (`0x00..=0xFF`).
//!
//! Because every multi-byte entry in the vocabulary is formed by merging two
//! strictly lower-rank entries, reconstructing the merge table in ascending
//! rank order yields an equivalent byte-level BPE model backed directly by
//! `tokenizers::Tokenizer` with zero extra runtime dependencies.

use std::collections::HashMap;
use std::path::Path;

use base64::Engine as _;
use serde::Deserialize;
use shiso_core::TokenId;

use super::TokenizerError;

/// Built-in chat template matching the Tekken v15 instruct format
/// (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[INST]`,
/// `[THINK]`, `[TOOL_CALLS]`/`[ARGS]`, `[TOOL_RESULTS]`, `</s>`).
pub const TEKKEN_V15_CHAT_TEMPLATE: &str = concat!(
    "<s>",
    "{%- if messages and messages[0].role == 'system' -%}",
    "[SYSTEM_PROMPT]",
    "{%- if messages[0].content is string -%}{{ messages[0].content }}",
    "{%- else -%}{%- for p in messages[0].content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}",
    "[/SYSTEM_PROMPT]",
    "{%- endif -%}",
    "{%- if tools is defined and tools -%}",
    "[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]",
    "{%- endif -%}",
    "{%- if reasoning_effort is defined and reasoning_effort in ['low', 'high', 'max'] -%}",
    "{%- set eff = reasoning_effort -%}",
    "{%- elif reasoning_effort is defined and reasoning_effort == 'none' -%}",
    "{%- set eff = 'low' -%}",
    "{%- else -%}",
    "{%- set eff = 'high' -%}",
    "{%- endif -%}",
    "[MODEL_SETTINGS]{\"reasoning_effort\": \"{{ eff }}\"}[/MODEL_SETTINGS]",
    "{%- for m in messages -%}",
    "{%- if m.role == 'system' and loop.first -%}",
    "{%- elif m.role == 'system' -%}",
    "[SYSTEM_PROMPT]",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for p in m.content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}",
    "[/SYSTEM_PROMPT]",
    "{%- elif m.role == 'user' -%}",
    "[INST]",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for p in m.content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- elif p.type == 'image' -%}[IMG]{%- endif -%}{%- endfor -%}{%- endif -%}",
    "[/INST]",
    "{%- elif m.role == 'assistant' -%}",
    "{%- if m.reasoning_content is defined and m.reasoning_content -%}",
    "[THINK]{{ m.reasoning_content }}[/THINK]",
    "{%- endif -%}",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for p in m.content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- endif -%}{%- endfor -%}{%- endif -%}",
    "{%- if m.tool_calls is defined and m.tool_calls -%}",
    "{%- for tc in m.tool_calls -%}",
    "[TOOL_CALLS]{{ tc.function.name }}[ARGS]",
    "{%- if tc.function.arguments is string -%}{{ tc.function.arguments }}{%- else -%}{{ tc.function.arguments | tojson }}{%- endif -%}",
    "{%- endfor -%}",
    "{%- endif -%}",
    "{%- if not (loop.last and not add_generation_prompt) -%}</s>{%- endif -%}",
    "{%- elif m.role == 'tool' -%}",
    "[TOOL_RESULTS]",
    "{%- if m.content is string -%}{{ m.content }}",
    "{%- else -%}{%- for p in m.content -%}{%- if p.type == 'text' -%}{{ p.text }}{%- elif p.type == 'image' -%}[IMG]{%- endif -%}{%- endfor -%}{%- endif -%}",
    "[/TOOL_RESULTS]",
    "{%- endif -%}",
    "{%- endfor -%}",
);

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialToken>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: usize,
    token_str: String,
}

/// Returns `true` when `path` looks like a Tekken vocabulary file.
#[must_use]
pub fn is_tekken_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("tekken.json"))
}

/// Loads a `tekken.json` file into a `tokenizers::Tokenizer` and its BOS id.
///
/// # Errors
///
/// [`TokenizerError::Load`] if the file cannot be read, does not parse as a
/// Tekken vocabulary, or contains malformed base64/rank data.
pub fn load_tekken_file(
    path: &Path,
) -> Result<(tokenizers::Tokenizer, Option<TokenId>), TokenizerError> {
    let raw = std::fs::read_to_string(path).map_err(|error| TokenizerError::Load {
        path: path.display().to_string(),
        message: error.to_string(),
    })?;
    parse_tekken_str(&raw, path)
}

/// Parses an in-memory `tekken.json` string into a `tokenizers::Tokenizer` and
/// its opening `<s>` token id (when declared).
///
/// # Errors
///
/// [`TokenizerError::Load`] on malformed JSON, base64, or tokenizer build failure.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass Tekken JSON to BPE vocabulary + merge table reconstruction"
)]
pub fn parse_tekken_str(
    raw: &str,
    path: &Path,
) -> Result<(tokenizers::Tokenizer, Option<TokenId>), TokenizerError> {
    let err = |message: String| TokenizerError::Load {
        path: path.display().to_string(),
        message,
    };

    let doc: TekkenFile = serde_json::from_str(raw).map_err(|e| err(e.to_string()))?;
    let num_special = doc.config.default_num_special_tokens;
    let max_bpe = doc
        .config
        .default_vocab_size
        .saturating_sub(num_special)
        .min(doc.vocab.len());
    if max_bpe < 256 {
        return Err(err(format!(
            "tekken vocab too small ({max_bpe} entries; expected at least 256 single bytes)"
        )));
    }

    let b2u = byte_to_unicode_table();
    let engine = base64::engine::general_purpose::STANDARD;

    // Decode all BPE entries and index raw byte slices -> rank.
    let mut entries: Vec<(usize, Vec<u8>)> = Vec::with_capacity(max_bpe);
    for entry in doc.vocab.iter().take(max_bpe) {
        let bytes = engine
            .decode(&entry.token_bytes)
            .map_err(|e| err(format!("rank {} base64 decode: {e}", entry.rank)))?;
        entries.push((entry.rank, bytes));
    }
    entries.sort_unstable_by_key(|(rank, _)| *rank);

    let mut bytes_to_rank: HashMap<&[u8], usize> = HashMap::with_capacity(entries.len());
    for (rank, bytes) in &entries {
        bytes_to_rank.insert(bytes.as_slice(), *rank);
    }

    // Special tokens occupy IDs 0..num_special and must also appear in
    // `model.vocab` at their exact IDs so `tokenizers` binds `added_tokens` to
    // `0..num_special` instead of appending them past `default_vocab_size`.
    let mut special_entries: Vec<&TekkenSpecialToken> = doc
        .special_tokens
        .iter()
        .filter(|tok| tok.rank < num_special)
        .collect();
    special_entries.sort_unstable_by_key(|tok| tok.rank);

    // Build byte-level string vocabulary: specials at 0..num_special, BPE at
    // num_special + rank.
    let mut bpe_vocab: serde_json::Map<String, serde_json::Value> =
        serde_json::Map::with_capacity(special_entries.len() + entries.len());
    let mut added_tokens: Vec<serde_json::Value> = Vec::with_capacity(special_entries.len());
    let mut bos_id: Option<TokenId> = None;
    for tok in &special_entries {
        let id = u32::try_from(tok.rank)
            .map_err(|_| err("tekken special token id overflow".to_owned()))?;
        if tok.token_str == "<s>" {
            bos_id = Some(TokenId::new(id));
        }
        bpe_vocab.insert(tok.token_str.clone(), serde_json::Value::from(id));
        // Tekken never matches special/control token strings inside ordinary
        // user text; marking all of them `special: true` lets shiso's literal
        // text protector escape them in user messages while keeping template
        // markers intact.
        added_tokens.push(serde_json::json!({
            "id": id,
            "content": tok.token_str,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true,
        }));
    }

    let mut encoded_strs: Vec<String> = Vec::with_capacity(entries.len());
    for (rank, bytes) in &entries {
        let s = encode_byte_level(bytes, &b2u);
        let id = u32::try_from(num_special + *rank)
            .map_err(|_| err("tekken vocab id overflow".to_owned()))?;
        bpe_vocab.insert(s.clone(), serde_json::Value::from(id));
        encoded_strs.push(s);
    }

    // Reconstruct rank-ordered binary BPE merges for every multi-byte token.
    let mut merges: Vec<serde_json::Value> = Vec::with_capacity(entries.len().saturating_sub(256));
    let mut scratch: Vec<usize> = Vec::with_capacity(64);
    for (rank, bytes) in &entries {
        if bytes.len() < 2 {
            continue;
        }
        if let Some((left_rank, right_rank)) =
            split_rank_pair(bytes, *rank, &bytes_to_rank, &mut scratch)
        {
            merges.push(serde_json::json!([
                encoded_strs[left_rank],
                encoded_strs[right_rank],
            ]));
        }
    }

    let hf_doc = serde_json::json!({
        "version": "1.0",
        "truncation": serde_json::Value::Null,
        "padding": serde_json::Value::Null,
        "added_tokens": added_tokens,
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": doc.config.pattern },
                    "behavior": "Isolated",
                    "invert": false,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false,
                }
            ]
        },
        "post_processor": serde_json::Value::Null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        },
        "model": {
            "type": "BPE",
            "dropout": serde_json::Value::Null,
            "unk_token": serde_json::Value::Null,
            "continuing_subword_prefix": serde_json::Value::Null,
            "end_of_word_suffix": serde_json::Value::Null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": bpe_vocab,
            "merges": merges,
        }
    });

    let bytes = serde_json::to_vec(&hf_doc).map_err(|e| err(e.to_string()))?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(&bytes).map_err(|e| err(e.to_string()))?;
    Ok((tokenizer, bos_id))
}

/// Simulates rank-ordered BPE over `token` using only tokens strictly below
/// `max_rank`, stopping as soon as two pieces remain.
fn split_rank_pair(
    token: &[u8],
    max_rank: usize,
    bytes_to_rank: &HashMap<&[u8], usize>,
    bounds: &mut Vec<usize>,
) -> Option<(usize, usize)> {
    bounds.clear();
    for i in 0..=token.len() {
        bounds.push(i);
    }
    while bounds.len() > 3 {
        let mut best_rank = usize::MAX;
        let mut best_idx = usize::MAX;
        for i in 0..bounds.len() - 2 {
            let slice = &token[bounds[i]..bounds[i + 2]];
            if let Some(&rank) = bytes_to_rank.get(slice)
                && rank < max_rank
                && rank < best_rank
            {
                best_rank = rank;
                best_idx = i;
            }
        }
        if best_idx == usize::MAX {
            return None;
        }
        bounds.remove(best_idx + 1);
    }
    if bounds.len() != 3 {
        return None;
    }
    let left = *bytes_to_rank.get(&token[bounds[0]..bounds[1]])?;
    let right = *bytes_to_rank.get(&token[bounds[1]..bounds[2]])?;
    Some((left, right))
}

/// GPT-2 / Hugging Face `ByteLevel` byte-to-Unicode bijection.
fn byte_to_unicode_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next_extra = 256u32;
    for b in 0u32..256 {
        let is_direct =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if is_direct {
            char::from_u32(b).expect("direct byte-level code point is valid char")
        } else {
            let c = char::from_u32(next_extra).expect("mapped byte-level code point is valid char");
            next_extra += 1;
            c
        };
        table[b as usize] = ch;
    }
    table
}

fn encode_byte_level(bytes: &[u8], table: &[char; 256]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(table[usize::from(b)]);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use base64::Engine as _;
    use shiso_ir::{Block, Effort, Message, Request, Role, ThinkingDirective, ToolDefinition};

    use super::{TEKKEN_V15_CHAT_TEMPLATE, load_tekken_file, parse_tekken_str};
    use crate::tokenizer::Vocabulary;
    use crate::tokenizer::jinja_helpers::ToolJsonStyle;
    use crate::tokenizer::render_prompt::{EffortSpelling, PromptRenderer};

    fn minimal_tekken_json() -> String {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut vocab: Vec<serde_json::Value> = (0u8..=255)
            .map(|b| {
                serde_json::json!({
                    "rank": usize::from(b),
                    "token_bytes": engine.encode([b]),
                })
            })
            .collect();
        // Add a simple merge: "hi" at rank 256.
        vocab.push(serde_json::json!({
            "rank": 256,
            "token_bytes": engine.encode(b"hi"),
        }));
        serde_json::json!({
            "config": {
                "pattern": r"[^\s]+|\s+",
                "default_vocab_size": 267,
                "default_num_special_tokens": 10,
                "version": "v15",
            },
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "</s>", "is_control": true},
                {"rank": 3, "token_str": "[INST]", "is_control": true},
                {"rank": 4, "token_str": "[/INST]", "is_control": true},
                {"rank": 5, "token_str": "[THINK]", "is_control": false},
                {"rank": 6, "token_str": "[/THINK]", "is_control": false},
                {"rank": 7, "token_str": "[MODEL_SETTINGS]", "is_control": true},
                {"rank": 8, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
                {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            ],
        })
        .to_string()
    }

    #[test]
    fn synthetic_tekken_merges_and_special_ids_match() {
        let (tok, bos) =
            parse_tekken_str(&minimal_tekken_json(), Path::new("tekken.json")).expect("parse");
        assert_eq!(bos.map(shiso_core::TokenId::get), Some(1));
        assert_eq!(tok.token_to_id("<s>"), Some(1));
        assert_eq!(tok.token_to_id("[INST]"), Some(3));
        assert_eq!(tok.token_to_id("[THINK]"), Some(5));
        let enc = tok.encode("<s>[INST]hi[/INST]", false).expect("encode");
        assert_eq!(enc.get_ids(), &[1, 3, 10 + 256, 4]);
        let dec = tok.decode(enc.get_ids(), false).expect("decode");
        assert_eq!(dec, "<s>[INST]hi[/INST]");
    }

    #[test]
    #[ignore = "requires SHISO_TEST_MODEL_NEMOCHONK pointing at a local checkpoint"]
    #[expect(
        clippy::print_stderr,
        clippy::too_many_lines,
        reason = "checkpoint test reports skip reason on stderr and verifies multiple multi-turn prompts"
    )]
    fn real_nemochonk_tekken_matches_reference_ids_when_present() {
        let Ok(dir) = std::env::var("SHISO_TEST_MODEL_NEMOCHONK") else {
            eprintln!(
                "skipping real_nemochonk_tekken_matches_reference_ids_when_present: SHISO_TEST_MODEL_NEMOCHONK unset"
            );
            return;
        };
        let path = Path::new(&dir).join("tekken.json");
        if !path.is_file() {
            eprintln!(
                "skipping real_nemochonk_tekken_matches_reference_ids_when_present: tekken.json missing in {dir}"
            );
            return;
        }
        let (tok, bos) = load_tekken_file(&path).expect("load real tekken.json");
        assert_eq!(bos.map(shiso_core::TokenId::get), Some(1));
        let vocab = Arc::new(Vocabulary::from_tokenizer(tok).with_bos(bos));
        let renderer = PromptRenderer::new(TEKKEN_V15_CHAT_TEMPLATE, ToolJsonStyle::Spaced, vocab)
            .expect("compile template")
            .with_effort_spelling(EffortSpelling::MISTRAL_V15);

        // Simple user prompt (default high effort): verified against the reference Tekken v15 serializer.
        let req = Request::new("nemochonk", vec![Message::user("Hello!")]);
        let out = renderer.render(&req).expect("render");
        assert_eq!(
            out.text,
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hello![/INST]"
        );
        let ids: Vec<u32> = out.tokens.iter().map(|t| t.get()).collect();
        assert_eq!(
            ids,
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424,
                1033, 4
            ]
        );

        // Literal special tokens inside user message must NOT encode as special IDs.
        let req_lit = Request::new("nemochonk", vec![Message::user("Say [INST] and [THINK]")]);
        let rendered_lit = renderer.render(&req_lit).expect("render literal");
        let lit_ids: Vec<u32> = rendered_lit.tokens.iter().map(|t| t.get()).collect();
        assert_eq!(
            lit_ids,
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 83906,
                1638, 213_975, 1093, 1413, 1638, 10339, 46300, 1093, 4
            ]
        );

        // System + tool + assistant tool_call + tool result.
        let mut req_tools = Request::new(
            "nemochonk",
            vec![
                Message::user("Weather in Paris?"),
                Message::new(
                    Role::Assistant,
                    vec![Block::ToolUse(shiso_ir::ToolUse {
                        id: "abc123XYZ".into(),
                        name: "get_weather".into(),
                        input: serde_json::json!({"city": "Paris"}),
                    })],
                ),
                Message::new(
                    Role::User,
                    vec![Block::ToolResult(shiso_ir::ToolResult {
                        tool_use_id: "abc123XYZ".into(),
                        content: vec![Block::Text("Sunny 22C".into())],
                        is_error: false,
                    })],
                ),
            ],
        );
        req_tools.system = vec![Block::Text("You are helpful.".into())];
        req_tools.tools = vec![ToolDefinition {
            name: "get_weather".into(),
            description: Some("Get weather".into()),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }),
        }];
        req_tools.thinking = ThinkingDirective::Effort(Effort::High);
        let rendered_tools = renderer.render(&req_tools).expect("render tools");
        assert_eq!(
            rendered_tools.text,
            "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]\
             [AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \
             \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \
             \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]\
             [MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]\
             [INST]Weather in Paris?[/INST]\
             [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>\
             [TOOL_RESULTS]Sunny 22C[/TOOL_RESULTS]"
        );
        let tool_ids: Vec<u32> = rendered_tools.tokens.iter().map(|t| t.get()).collect();
        assert_eq!(
            tool_ids,
            vec![
                1, 17, 8683, 1907, 30469, 1046, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588,
                1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588, 1418, 8490,
                1557, 1418, 4180, 29317, 1588, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692,
                1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 23665,
                2424, 1418, 21036, 1557, 10003, 27348, 6230, 3500, 11686, 6, 36, 3745, 69242, 1322,
                7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 54892, 1320, 13125, 1063, 4, 9,
                1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 2, 7, 51182, 7167,
                1032, 2251, 1067, 8
            ]
        );
    }
}
