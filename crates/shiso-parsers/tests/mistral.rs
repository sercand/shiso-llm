//! Streaming reasoning and tool-call parser tests for Mistral `[THINK]` / `[TOOL_CALLS]`.

use shiso_parsers::{
    ReasoningScheme, Segment, ToolCallScheme, generated_tags, parser, parser_for_prompt,
};

#[test]
fn plain_text_without_tags() {
    let mut p = parser(ReasoningScheme::Mistral, ToolCallScheme::Mistral);
    let mut segs = p.push("Hello world.");
    segs.extend(p.finish());
    assert_eq!(segs, vec![Segment::Text("Hello world.".into())]);
}

#[test]
fn reasoning_and_content_across_chunks() {
    let mut p = parser(ReasoningScheme::Mistral, ToolCallScheme::Mistral);
    let mut segs = Vec::new();
    for chunk in ["[THI", "NK]Step ", "1\nStep 2[/THI", "NK]Final answer."] {
        segs.extend(p.push(chunk));
    }
    segs.extend(p.finish());

    let mut thinking = String::new();
    let mut text = String::new();
    let mut starts = 0;
    let mut ends = 0;
    for seg in segs {
        match seg {
            Segment::ThinkingStart => starts += 1,
            Segment::Thinking(s) => thinking.push_str(&s),
            Segment::ThinkingEnd => ends += 1,
            Segment::Text(s) => text.push_str(&s),
            other => panic!("unexpected segment: {other:?}"),
        }
    }
    assert_eq!((starts, ends), (1, 1));
    assert_eq!(thinking, "Step 1\nStep 2");
    assert_eq!(text, "Final answer.");
}

#[test]
fn single_and_parallel_tool_calls_with_and_without_call_id() {
    let mut p = parser(ReasoningScheme::Mistral, ToolCallScheme::Mistral);
    let input = "[THINK]need weather[/THINK]Checking.\
        [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"unit\": \"C\"}\
        [TOOL_CALLS]add[CALL_ID]abc123XYZ[ARGS]{\"x\": 1, \"nested\": {\"a\": \"}\"}}";
    let mut segs = Vec::new();
    // Feed 3 bytes at a time to stress tag hold-back and JSON brace scanning.
    for chunk in input.as_bytes().chunks(3) {
        segs.extend(p.push(std::str::from_utf8(chunk).expect("ascii")));
    }
    segs.extend(p.finish());

    let calls: Vec<(String, String)> = segs
        .iter()
        .filter_map(|s| match s {
            Segment::ToolCall { name, arguments } => Some((name.clone(), arguments.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[0].1).expect("valid json"),
        serde_json::json!({"city": "Paris", "unit": "C"})
    );
    assert_eq!(calls[1].0, "add");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[1].1).expect("valid json"),
        serde_json::json!({"x": 1, "nested": {"a": "}"}})
    );
}

#[test]
fn tool_call_from_reasoning_closes_reasoning_implicitly() {
    let mut p = parser(ReasoningScheme::Mistral, ToolCallScheme::Mistral);
    let mut segs = p.push("[THINK]plan[TOOL_CALLS]ping[ARGS]{}");
    segs.extend(p.finish());
    assert_eq!(
        segs,
        vec![
            Segment::ThinkingStart,
            Segment::Thinking("plan".into()),
            Segment::ThinkingEnd,
            Segment::ToolCall {
                name: "ping".into(),
                arguments: "{}".into(),
            },
        ]
    );
}

#[test]
fn prompt_ending_with_think_resumes_in_thinking_mode() {
    let mut p = parser_for_prompt(
        ReasoningScheme::Mistral,
        ToolCallScheme::Mistral,
        "<s>[INST]hi[/INST][THINK]",
    );
    assert!(p.in_reasoning());
    let mut segs = p.push("thought[/THINK]answer");
    segs.extend(p.finish());
    assert_eq!(
        segs,
        vec![
            Segment::Thinking("thought".into()),
            Segment::ThinkingEnd,
            Segment::Text("answer".into()),
        ]
    );
}

#[test]
fn generated_tags_cover_all_mistral_delimiters() {
    let tags = generated_tags(ReasoningScheme::Mistral, ToolCallScheme::Mistral);
    for expected in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"] {
        assert!(tags.contains(&expected), "missing {expected} in {tags:?}");
    }
}
