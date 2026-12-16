//! Conversion between the image APIs clients speak (OpenRouter `/v1/images`,
//! OpenAI `/v1/images/generations` and `/v1/images/edits`, all JSON) and
//! Runware's task API.
//!
//! Runware serves every model from one endpoint. The body is an array of
//! tasks; an image request is one `imageInference` task naming the model by
//! its Runware id (`openai:gpt-image@2.6-sunburst`), and generation and
//! editing differ only in whether `inputs.referenceImages` is set. The
//! answer is `{data: [{taskUUID, imageUUID, imageURL | imageBase64Data, …}]}`,
//! one row per picture, with failures in a sibling `errors` array.
//!
//! The fields every client image API shares are renamed; Runware's own
//! fields (`seed`, `outputQuality`, `settings`, `advancedFeatures`, …) pass
//! through. Runware refuses unknown fields per model, so a knob the model
//! lacks comes back as Runware's 400 rather than being dropped here. The
//! knobs whose value is `"auto"` are left out, though: that is Runware's
//! default too, and a model without the knob (Nano Banana has no `quality`)
//! would otherwise refuse a request that asked for nothing.

use axum::body::Bytes;
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::error::AppError;
use crate::image_inputs::{ImageInputs, wants_b64};

/// A request converted to a Runware task.
#[derive(Debug)]
pub(crate) struct RunwareRequest {
    /// The task array.
    pub body: Bytes,
    /// The client asked for `b64_json` (or nothing): Runware is asked for
    /// `base64Data` and the rows' base64 is relayed.
    pub want_b64: bool,
}

/// Fields that are routing metadata, OpenAI-only metadata, or renamed
/// below; none of them go to Runware as-is.
const HANDLED: &[&str] = &[
    "model",
    "user",
    "safety_identifier",
    "provider",
    "session_id",
    "trace",
    "stream",
    "partial_images",
    "response_format",
    "input_references",
    "images",
    "mask",
    "markup",
    "prompt",
    "n",
    "size",
    "aspect_ratio",
    "resolution",
    "quality",
    "background",
    "moderation",
    "output_format",
    "output_compression",
];

/// Converts a JSON image request on `inbound_path` (canonical: `/v1/images`,
/// `/v1/images/generations` or `/v1/images/edits`) to one `imageInference`
/// task for the Runware model `model`, identified by `task_uuid`.
pub(crate) fn convert_request(
    inbound_path: &str,
    body: &Bytes,
    model: &str,
    task_uuid: Uuid,
) -> Result<RunwareRequest, AppError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|_| AppError::BadRequest("request body must be valid JSON".into()))?;
    let Value::Object(src) = value else {
        return Err(AppError::BadRequest(
            "request body must be a JSON object".into(),
        ));
    };
    let inputs = ImageInputs::read(inbound_path, &src, "Runware")?;
    let want_b64 = wants_b64(&src)?;
    // The router answers with one JSON body; a client waiting for SSE
    // frames would never get them.
    if src.get("stream").is_some_and(|s| s.as_bool() == Some(true)) {
        return Err(AppError::BadRequest(
            "stream is not supported by this model".into(),
        ));
    }
    if src
        .get("partial_images")
        .is_some_and(|p| !p.is_null() && p.as_u64() != Some(0))
    {
        return Err(AppError::BadRequest(
            "partial_images is not supported by this model".into(),
        ));
    }

    let mut task = Map::new();
    for (k, v) in &src {
        if !HANDLED.contains(&k.as_str()) {
            task.insert(k.clone(), v.clone());
        }
    }
    put(&mut task, "taskType", json!("imageInference"))?;
    put(&mut task, "taskUUID", json!(task_uuid.to_string()))?;
    put(&mut task, "model", json!(model))?;
    put(
        &mut task,
        "outputType",
        json!(if want_b64 { "base64Data" } else { "URL" }),
    )?;
    if let Some(prompt) = present(&src, "prompt") {
        put(&mut task, "positivePrompt", prompt.clone())?;
    }
    if let Some(n) = present(&src, "n") {
        put(&mut task, "numberResults", n.clone())?;
    }
    // OpenAI's default is PNG and clients name files after it; Runware's
    // would be JPEG.
    let format = match present(&src, "output_format") {
        Some(f) => output_format(f)?,
        None => "PNG",
    };
    put(&mut task, "outputFormat", json!(format))?;
    if let Some(c) = present(&src, "output_compression") {
        put(&mut task, "outputQuality", c.clone())?;
    }
    dimensions(&src, &mut task)?;
    for knob in ["quality", "background", "moderation"] {
        if let Some(v) = present(&src, knob).filter(|v| v.as_str() != Some("auto")) {
            put(nested(&mut task, "settings")?, knob, v.clone())?;
        }
    }
    if !inputs.images.is_empty() {
        put(
            nested(&mut task, "inputs")?,
            "referenceImages",
            json!(inputs.images),
        )?;
    }
    if let Some(mask) = inputs.mask {
        put(nested(&mut task, "inputs")?, "maskImage", json!(mask))?;
    }
    if let Some(markup) = inputs.markup {
        put(nested(&mut task, "inputs")?, "markupImage", json!(markup))?;
    }

    Ok(RunwareRequest {
        body: Bytes::from(
            serde_json::to_vec(&[Value::Object(task)]).expect("serializing a Value cannot fail"),
        ),
        want_b64,
    })
}

/// The body that asks Runware for the results of a task that outlived the
/// synchronous window.
pub(crate) fn poll_body(task_uuid: Uuid) -> Bytes {
    let body = json!([{ "taskType": "getResponse", "taskUUID": task_uuid.to_string() }]);
    Bytes::from(serde_json::to_vec(&body).expect("serializing a Value cannot fail"))
}

/// `src[key]` unless absent or `null`.
fn present<'a>(src: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    src.get(key).filter(|v| !v.is_null())
}

/// Sets `key`, refusing a client that sent the Runware field itself as well
/// as the client-API field it is converted from: which one was meant cannot
/// be told.
fn put(obj: &mut Map<String, Value>, key: &str, value: Value) -> Result<(), AppError> {
    if obj.contains_key(key) {
        return Err(AppError::BadRequest(format!(
            "{key} is set twice: once directly and once through the field it is converted from"
        )));
    }
    obj.insert(key.into(), value);
    Ok(())
}

/// The object at `task[key]`, created when absent.
fn nested<'a>(
    task: &'a mut Map<String, Value>,
    key: &str,
) -> Result<&'a mut Map<String, Value>, AppError> {
    task.entry(key)
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| AppError::BadRequest(format!("{key} must be an object")))
}

/// OpenAI's `output_format` as Runware's `outputFormat`.
fn output_format(v: &Value) -> Result<&'static str, AppError> {
    match v.as_str() {
        Some("png") => Ok("PNG"),
        Some("jpeg" | "jpg") => Ok("JPG"),
        Some("webp") => Ok("WEBP"),
        Some("gif") => Ok("GIF"),
        Some("svg") => Ok("SVG"),
        _ => Err(AppError::BadRequest(format!(
            "output_format must be png, jpeg, webp, gif or svg, got {v}"
        ))),
    }
}

/// Writes the output size. OpenAI's `size` is `"WxH"` or `"auto"`;
/// OpenRouter's may also be a tier (`"2K"`), which is Runware's
/// `resolution`, as is OpenRouter's own `resolution`. An `aspect_ratio` alone
/// becomes a size of about one megapixel. With a size or tier as well it is
/// refused: Runware takes no aspect ratio, and models price and validate
/// each tier's sizes themselves (Nano Banana accepts only its listed 2K
/// sizes), so a size derived here would be refused upstream or silently
/// differ from the tier asked for.
fn dimensions(src: &Map<String, Value>, task: &mut Map<String, Value>) -> Result<(), AppError> {
    let mut sized = false;
    if let Some(size) = present(src, "size") {
        let bad = || {
            AppError::BadRequest(format!(
                "size must be \"WxH\", \"auto\" or a tier like \"2K\", got {size}"
            ))
        };
        let s = size.as_str().ok_or_else(bad)?;
        if s.ends_with('K') {
            put(task, "resolution", json!(s))?;
            sized = true;
        } else if s != "auto" {
            let (w, h) = s.split_once('x').ok_or_else(bad)?;
            let w: u32 = w.parse().map_err(|_| bad())?;
            let h: u32 = h.parse().map_err(|_| bad())?;
            put(task, "width", json!(w))?;
            put(task, "height", json!(h))?;
            sized = true;
        }
    }
    if let Some(r) = present(src, "resolution") {
        put(task, "resolution", r.clone())?;
        sized = true;
    }
    if let Some(ar) = present(src, "aspect_ratio").filter(|a| a.as_str() != Some("auto")) {
        if sized {
            return Err(AppError::BadRequest(
                "aspect_ratio cannot be combined with size or resolution on this model; \
                 send size as \"WxH\" instead"
                    .into(),
            ));
        }
        let (w, h) = aspect_ratio_size(ar)?;
        put(task, "width", json!(w))?;
        put(task, "height", json!(h))?;
    }
    Ok(())
}

/// About one megapixel at the aspect ratio `"W:H"`, each side a multiple of
/// 16 (GPT Image needs that; Nano Banana generates any side from 512 to
/// 2048 as sent).
fn aspect_ratio_size(ar: &Value) -> Result<(u32, u32), AppError> {
    let bad = || AppError::BadRequest(format!("aspect_ratio must be \"W:H\", got {ar}"));
    let (w, h) = ar
        .as_str()
        .and_then(|s| s.split_once(':'))
        .ok_or_else(bad)?;
    let w: u32 = w.parse().map_err(|_| bad())?;
    let h: u32 = h.parse().map_err(|_| bad())?;
    if w == 0 || h == 0 {
        return Err(bad());
    }
    let ratio = f64::from(w) / f64::from(h);
    let width = (1024.0 * 1024.0 * ratio).sqrt();
    let height = width / ratio;
    let round16 = |x: f64| ((x / 16.0).round() as u32).max(1) * 16;
    Ok((round16(width), round16(height)))
}

/// What a Runware answer says about the task.
#[derive(Debug)]
pub(crate) enum Progress {
    /// Finished: the OpenAI image response for the client.
    Done(Bytes),
    /// Still running past the synchronous window; poll again.
    Processing,
}

/// Reads a successful Runware answer for `task_uuid` and, once the task has
/// finished, rebuilds it as the OpenAI image response
/// `{created, data: [{b64_json} | {url}]}`.
pub(crate) fn read_response(
    body: &[u8],
    task_uuid: Uuid,
    want_b64: bool,
    now_unix: i64,
) -> Result<Progress, AppError> {
    let bad = |why: &str| AppError::BadGateway(format!("Runware response: {why}"));
    let value: Value = serde_json::from_slice(body).map_err(|_| bad("not JSON"))?;
    let task = task_uuid.to_string();
    let ours = |row: &&Value| row.get("taskUUID").and_then(Value::as_str) == Some(task.as_str());

    if let Some(err) = value
        .get("errors")
        .and_then(Value::as_array)
        .and_then(|errs| errs.iter().find(ours).or_else(|| errs.first()))
    {
        return Err(task_error(err));
    }
    let rows: Vec<&Value> = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("missing data"))?
        .iter()
        .filter(ours)
        .collect();
    let status = |row: &Value| row.get("status").and_then(Value::as_str).map(str::to_owned);
    if let Some(row) = rows.iter().find(|r| status(r).as_deref() == Some("error")) {
        return Err(task_error(row));
    }
    if rows.is_empty()
        || rows
            .iter()
            .any(|r| status(r).as_deref() == Some("processing"))
    {
        return Ok(Progress::Processing);
    }
    let field = if want_b64 {
        "imageBase64Data"
    } else {
        "imageURL"
    };
    let data = rows
        .iter()
        .map(|row| {
            let v = row
                .get(field)
                .and_then(Value::as_str)
                .ok_or_else(|| bad(&format!("image without {field}")))?;
            Ok(if want_b64 {
                json!({ "b64_json": v })
            } else {
                json!({ "url": v })
            })
        })
        .collect::<Result<Vec<_>, AppError>>()?;
    let out = json!({ "created": now_unix, "data": data });
    Ok(Progress::Done(Bytes::from(
        serde_json::to_vec(&out).expect("serializing a Value cannot fail"),
    )))
}

/// A Runware task failure as the client's error. A refusal of the request
/// or its content is the client's to fix; anything else is the provider's.
fn task_error(err: &Value) -> AppError {
    let code = err.get("code").and_then(Value::as_str).unwrap_or("unknown");
    let message = err
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("no message");
    let text = format!("Runware task failed ({code}): {message}");
    match code {
        "rejectedContent" | "rejectedRequest" => AppError::BadRequest(text),
        _ => AppError::BadGateway(text),
    }
}

/// How many finished pictures a Runware answer carries, for billing one
/// that could not be converted: Runware has produced and charged for them.
pub(crate) fn image_count(body: &[u8]) -> Option<i64> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let n = value
        .get("data")?
        .as_array()?
        .iter()
        .filter(|r| r.get("imageUUID").is_some())
        .count();
    i64::try_from(n).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const TASK: Uuid = Uuid::from_u128(0x0123_4567_89ab_4def_8123_4567_89ab_cdef);
    const TASK_S: &str = "01234567-89ab-4def-8123-456789abcdef";

    fn conv(path: &str, body: Value) -> Result<(Value, bool), AppError> {
        let r = convert_request(path, &Bytes::from(body.to_string()), "m:x@1", TASK)?;
        let tasks: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(tasks.as_array().map(Vec::len), Some(1), "{tasks}");
        Ok((tasks[0].clone(), r.want_b64))
    }

    fn bad(r: Result<(Value, bool), AppError>) -> String {
        match r {
            Err(AppError::BadRequest(m)) => m,
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn openai_generate() {
        let (task, b64) = conv(
            "/v1/images/generations",
            json!({"model":"gpt","prompt":"a fox","n":2,"size":"1536x1024",
                   "quality":"high","background":"auto","user":"u"}),
        )
        .unwrap();
        assert!(b64);
        assert_eq!(
            task,
            json!({"taskType":"imageInference","taskUUID":TASK_S,"model":"m:x@1",
                   "outputType":"base64Data","positivePrompt":"a fox","numberResults":2,
                   "outputFormat":"PNG","width":1536,"height":1024,
                   "settings":{"quality":"high"}})
        );
    }

    #[test]
    fn openai_edit_with_mask() {
        let (task, b64) = conv(
            "/v1/images/edits",
            json!({"prompt":"p","images":[{"image_url":"https://x/a.png"},{"image_url":"data:image/png;base64,AA"}],
                   "mask":{"image_url":"https://x/m.png"},"response_format":"url",
                   "output_format":"webp","output_compression":80,"moderation":"low"}),
        )
        .unwrap();
        assert!(!b64);
        assert_eq!(task["outputType"], "URL");
        assert_eq!(task["outputFormat"], "WEBP");
        assert_eq!(task["outputQuality"], 80);
        assert_eq!(task["settings"], json!({"moderation":"low"}));
        assert_eq!(
            task["inputs"],
            json!({"referenceImages":["https://x/a.png","data:image/png;base64,AA"],
                   "maskImage":"https://x/m.png"})
        );
    }

    #[test]
    fn openrouter_edit_with_markup() {
        let part = |u: &str| json!({"type":"image_url","image_url":{"url":u}});
        let (task, _) = conv(
            "/v1/images",
            json!({"prompt":"p","input_references":[part("https://x/a.png")],
                   "markup":part("https://x/k.png"),"session_id":"s","provider":{"only":["x"]}}),
        )
        .unwrap();
        assert_eq!(
            task["inputs"],
            json!({"referenceImages":["https://x/a.png"],"markupImage":"https://x/k.png"})
        );
        assert!(task.get("session_id").is_none());
        assert!(task.get("provider").is_none());
    }

    #[test]
    fn openrouter_generate_without_references_has_no_inputs() {
        let (task, _) = conv("/v1/images", json!({"prompt":"p","input_references":[]})).unwrap();
        assert!(task.get("inputs").is_none(), "{task}");
    }

    #[test]
    fn resolution_and_tier_sizes_pass_as_resolution() {
        let (task, _) = conv("/v1/images", json!({"prompt":"p","resolution":"4K"})).unwrap();
        assert_eq!(task["resolution"], "4K");
        let (task, _) = conv("/v1/images", json!({"prompt":"p","size":"2K"})).unwrap();
        assert_eq!(task["resolution"], "2K");
        assert!(task.get("width").is_none());
    }

    #[test]
    fn aspect_ratio_alone_becomes_a_megapixel_size() {
        for (ar, w, h) in [
            ("1:1", 1024, 1024),
            ("16:9", 1360, 768),
            ("9:16", 768, 1360),
            ("3:2", 1248, 832),
        ] {
            let (task, _) = conv("/v1/images", json!({"prompt":"p","aspect_ratio":ar})).unwrap();
            assert_eq!(
                (task["width"].as_u64(), task["height"].as_u64()),
                (Some(w), Some(h)),
                "{ar}"
            );
        }
        let (task, _) = conv("/v1/images", json!({"prompt":"p","aspect_ratio":"auto"})).unwrap();
        assert!(task.get("width").is_none());
    }

    #[test]
    fn aspect_ratio_with_a_size_or_tier_is_refused() {
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","aspect_ratio":"16:9","resolution":"2K"}),
        ));
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","aspect_ratio":"16:9","size":"1024x1024"}),
        ));
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","aspect_ratio":"wide"}),
        ));
    }

    #[test]
    fn auto_size_sends_no_dimensions() {
        let (task, _) = conv(
            "/v1/images/generations",
            json!({"prompt":"p","size":"auto","quality":"auto"}),
        )
        .unwrap();
        assert!(task.get("width").is_none() && task.get("resolution").is_none());
        assert!(task.get("settings").is_none(), "{task}");
    }

    #[test]
    fn runware_fields_pass_through_and_merge() {
        let (task, _) = conv(
            "/v1/images",
            json!({"prompt":"p","quality":"high","seed":7,"outputQuality":90,
                   "settings":{"thinkingLevel":"low"}}),
        )
        .unwrap();
        assert_eq!(task["seed"], 7);
        assert_eq!(task["outputQuality"], 90);
        assert_eq!(
            task["settings"],
            json!({"thinkingLevel":"low","quality":"high"})
        );
    }

    #[test]
    fn a_field_set_twice_is_refused() {
        let m = bad(conv(
            "/v1/images",
            json!({"prompt":"p","quality":"high","settings":{"quality":"low"}}),
        ));
        assert!(m.contains("quality"), "{m}");
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","size":"1024x1024","width":512,"height":512}),
        ));
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","settings":"x","quality":"high"}),
        ));
    }

    #[test]
    fn streaming_and_bad_formats_are_refused() {
        bad(conv("/v1/images", json!({"prompt":"p","stream":true})));
        bad(conv("/v1/images", json!({"prompt":"p","partial_images":2})));
        bad(conv(
            "/v1/images",
            json!({"prompt":"p","output_format":"bmp"}),
        ));
        bad(conv("/v1/images", json!({"prompt":"p","size":"big"})));
        // `stream: false` and `partial_images: 0` ask for nothing.
        conv(
            "/v1/images",
            json!({"prompt":"p","stream":false,"partial_images":0}),
        )
        .unwrap();
    }

    #[test]
    fn mask_rules_come_from_image_inputs() {
        bad(conv(
            "/v1/images/generations",
            json!({"prompt":"p","mask":{"image_url":"m"}}),
        ));
        bad(conv(
            "/v1/images/edits",
            json!({"prompt":"p","images":[{"image_url":"a"}],
                   "mask":{"image_url":"m"},"markup":{"image_url":"k"}}),
        ));
    }

    fn read(body: Value, b64: bool) -> Result<Progress, AppError> {
        read_response(body.to_string().as_bytes(), TASK, b64, 9)
    }

    fn done(p: Result<Progress, AppError>) -> Value {
        match p {
            Ok(Progress::Done(b)) => serde_json::from_slice(&b).unwrap(),
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn b64_rows_become_b64_json() {
        let v = done(read(
            json!({"data":[
                {"taskType":"imageInference","taskUUID":TASK_S,"imageUUID":"i1","imageBase64Data":"QUJD","seed":1},
                {"taskType":"imageInference","taskUUID":TASK_S,"imageUUID":"i2","imageBase64Data":"REVG"}]}),
            true,
        ));
        assert_eq!(
            v,
            json!({"created":9,"data":[{"b64_json":"QUJD"},{"b64_json":"REVG"}]})
        );
    }

    #[test]
    fn url_rows_become_urls() {
        let v = done(read(
            json!({"data":[{"taskUUID":TASK_S,"imageUUID":"i","imageURL":"https://im.runware.ai/a.png"}]}),
            false,
        ));
        assert_eq!(v["data"], json!([{"url":"https://im.runware.ai/a.png"}]));
    }

    #[test]
    fn processing_rows_mean_poll_again() {
        let p = read(
            json!({"data":[{"taskUUID":TASK_S,"status":"processing"}]}),
            true,
        )
        .unwrap();
        assert!(matches!(p, Progress::Processing));
        // Rows for some other task are not ours to wait for or return.
        let p = read(
            json!({"data":[{"taskUUID":"other","imageUUID":"i","imageBase64Data":"AA"}]}),
            true,
        )
        .unwrap();
        assert!(matches!(p, Progress::Processing));
    }

    #[test]
    fn task_errors_are_typed_by_whose_fault() {
        let r = read(
            json!({"data":[],"errors":[{"code":"rejectedContent","message":"nope","taskUUID":TASK_S}]}),
            true,
        );
        assert!(
            matches!(r, Err(AppError::BadRequest(ref m)) if m.contains("nope")),
            "{r:?}"
        );
        let r = read(
            json!({"data":[{"taskUUID":TASK_S,"status":"error","code":"failedGeneration","message":"x"}]}),
            true,
        );
        assert!(matches!(r, Err(AppError::BadGateway(_))), "{r:?}");
    }

    #[test]
    fn a_row_without_the_asked_field_is_bad_gateway() {
        let r = read(
            json!({"data":[{"taskUUID":TASK_S,"imageUUID":"i","imageURL":"https://x"}]}),
            true,
        );
        assert!(matches!(r, Err(AppError::BadGateway(_))), "{r:?}");
    }

    #[test]
    fn image_count_counts_finished_rows() {
        assert_eq!(
            image_count(
                br#"{"data":[{"imageUUID":"a"},{"imageUUID":"b"},{"status":"processing"}]}"#
            ),
            Some(2)
        );
        assert_eq!(image_count(b"nope"), None);
    }

    #[test]
    fn poll_body_names_the_task() {
        let v: Value = serde_json::from_slice(&poll_body(TASK)).unwrap();
        assert_eq!(v, json!([{"taskType":"getResponse","taskUUID":TASK_S}]));
    }
}
