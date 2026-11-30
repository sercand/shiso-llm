//! Conversion between the image APIs clients speak (OpenRouter `/v1/images`,
//! OpenAI `/v1/images/generations` and `/v1/images/edits`, all JSON) and
//! fal's synchronous model endpoints.
//!
//! fal takes one flat JSON input per model and answers
//! `{images: [{url, content_type, …}]}`. Its knobs differ per model, so only
//! the fields every image API shares are renamed; everything else is passed
//! through for fal to accept or reject. Input fal cannot honor (an OpenAI
//! `file_id`, a size that is not `WxH`) is refused here rather than dropped.

use axum::body::Bytes;
use serde_json::{Map, Value, json};

use crate::error::AppError;
use crate::proxy::extract_content_part_image_url;

/// Which of a fal target's two endpoints a request goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FalOp {
    /// Text-to-image: the target's `url`.
    Generate,
    /// Image editing: the target's `edit_url`.
    Edit,
}

/// A request converted to fal's input.
#[derive(Debug)]
pub(crate) struct FalRequest {
    /// The endpoint the body goes to.
    pub op: FalOp,
    /// fal input JSON.
    pub body: Bytes,
    /// The client asked for `b64_json` (or nothing): `sync_mode` is set and
    /// the response's data URIs are unwrapped to base64.
    pub want_b64: bool,
}

/// Fields that are routing metadata or are renamed below; none of them go
/// to fal as-is.
const DROPPED: &[&str] = &[
    "model",
    "user",
    "provider",
    "session_id",
    "trace",
    "stream",
    "response_format",
    "input_references",
    "images",
    "mask",
    "markup",
    "n",
    "size",
];

/// Converts a JSON image request on `inbound_path` (canonical: `/v1/images`,
/// `/v1/images/generations` or `/v1/images/edits`) to fal's input.
pub(crate) fn convert_request(inbound_path: &str, body: &Bytes) -> Result<FalRequest, AppError> {
    let value: Value = serde_json::from_slice(body)
        .map_err(|_| AppError::BadRequest("request body must be valid JSON".into()))?;
    let Value::Object(src) = value else {
        return Err(AppError::BadRequest(
            "request body must be a JSON object".into(),
        ));
    };

    let image_urls = match inbound_path {
        "/v1/images" => match src.get("input_references") {
            Some(Value::Array(refs)) => refs
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    extract_content_part_image_url(r).ok_or_else(|| {
                        AppError::BadRequest(format!(
                            "input_references[{i}] must have image_url.url"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            None | Some(Value::Null) => Vec::new(),
            Some(_) => {
                return Err(AppError::BadRequest(
                    "input_references must be an array".into(),
                ));
            }
        },
        "/v1/images/generations" => Vec::new(),
        "/v1/images/edits" => {
            let urls = match src.get("images") {
                Some(Value::Array(imgs)) => imgs
                    .iter()
                    .enumerate()
                    .map(|(i, img)| openai_image_ref(img, &format!("images[{i}]")))
                    .collect::<Result<Vec<_>, _>>()?,
                _ => Vec::new(),
            };
            if urls.is_empty() {
                return Err(AppError::BadRequest(
                    "images must hold at least one {image_url}".into(),
                ));
            }
            urls
        }
        other => {
            return Err(AppError::BadRequest(format!(
                "{other} cannot be sent to a fal target"
            )));
        }
    };
    let op = if image_urls.is_empty() {
        FalOp::Generate
    } else {
        FalOp::Edit
    };

    let want_b64 = match src.get("response_format") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) if s == "b64_json" => true,
        Some(Value::String(s)) if s == "url" => false,
        Some(other) => {
            return Err(AppError::BadRequest(format!(
                "response_format must be \"b64_json\" or \"url\", got {other}"
            )));
        }
    };

    let mut out = Map::new();
    for (k, v) in &src {
        if !DROPPED.contains(&k.as_str()) {
            out.insert(k.clone(), v.clone());
        }
    }
    if !image_urls.is_empty() {
        out.insert("image_urls".into(), json!(image_urls));
    }
    if let Some(n) = src.get("n").filter(|v| !v.is_null()) {
        out.insert("num_images".into(), n.clone());
    }
    if let Some(size) = src.get("size").filter(|v| !v.is_null()) {
        out.insert("image_size".into(), fal_image_size(size)?);
    }
    if let Some(mask) = src.get("mask").filter(|m| !m.is_null()) {
        out.insert("mask_url".into(), json!(openai_image_ref(mask, "mask")?));
    }
    if let Some(markup) = src.get("markup").filter(|m| !m.is_null()) {
        let url = extract_content_part_image_url(markup)
            .ok_or_else(|| AppError::BadRequest("markup must have image_url.url".into()))?;
        out.insert("markup_image_url".into(), json!(url));
    }
    if want_b64 {
        out.insert("sync_mode".into(), Value::Bool(true));
    }

    Ok(FalRequest {
        op,
        body: Bytes::from(serde_json::to_vec(&out).expect("serializing a Value cannot fail")),
        want_b64,
    })
}

/// An OpenAI image reference (`{image_url}` or `{file_id}`) as a URL. fal
/// cannot resolve OpenAI file ids, so those are refused.
fn openai_image_ref(value: &Value, field: &str) -> Result<String, AppError> {
    if value.get("file_id").is_some_and(|f| !f.is_null()) {
        return Err(AppError::BadRequest(format!(
            "{field}: file_id is not supported by this model; send image_url"
        )));
    }
    extract_content_part_image_url(value)
        .ok_or_else(|| AppError::BadRequest(format!("{field} must have image_url")))
}

/// OpenAI's `size` (`"WxH"` or `"auto"`) as fal's `image_size`.
fn fal_image_size(size: &Value) -> Result<Value, AppError> {
    let bad = || AppError::BadRequest(format!("size must be \"WxH\" or \"auto\", got {size}"));
    let s = size.as_str().ok_or_else(bad)?;
    if s == "auto" {
        return Ok(json!("auto"));
    }
    let (w, h) = s.split_once('x').ok_or_else(bad)?;
    let w: u32 = w.parse().map_err(|_| bad())?;
    let h: u32 = h.parse().map_err(|_| bad())?;
    Ok(json!({ "width": w, "height": h }))
}

/// Converts fal's `{images: [{url, …}]}` to the OpenAI image response
/// `{created, data: [{b64_json} | {url}]}`. In base64 mode every URL must be
/// a `data:…;base64,` URI (what `sync_mode` returns); anything else means
/// fal ignored `sync_mode` and is a 502 rather than a silently different
/// response shape.
pub(crate) fn convert_response(
    body: &[u8],
    want_b64: bool,
    now_unix: i64,
) -> Result<Bytes, AppError> {
    let bad = |why: &str| AppError::BadGateway(format!("fal response: {why}"));
    let value: Value = serde_json::from_slice(body).map_err(|_| bad("not JSON"))?;
    let Some(images) = value.get("images").and_then(Value::as_array) else {
        // A queue receipt means the target points at queue.fal.run; say so
        // rather than leaving the operator to guess.
        if value.get("request_id").is_some() {
            return Err(bad(
                "got a queue receipt (request_id) instead of images; the target's URL must use \
                 the synchronous host https://fal.run/…, not https://queue.fal.run/…",
            ));
        }
        return Err(bad("missing images"));
    };
    let data = images
        .iter()
        .map(|img| {
            let url = img
                .get("url")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("image without url"))?;
            if !want_b64 {
                return Ok(json!({ "url": url }));
            }
            let b64 = url
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"))
                .map(|(_, b64)| b64)
                .ok_or_else(|| bad("expected a base64 data URI in sync mode"))?;
            Ok(json!({ "b64_json": b64 }))
        })
        .collect::<Result<Vec<_>, AppError>>()?;
    let out = json!({ "created": now_unix, "data": data });
    Ok(Bytes::from(
        serde_json::to_vec(&out).expect("serializing a Value cannot fail"),
    ))
}

/// How many pictures a fal response carries, for billing a response that
/// could not be converted: fal has produced and charged for them anyway.
pub(crate) fn image_count(body: &[u8]) -> Option<i64> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let n = value.get("images")?.as_array()?.len();
    i64::try_from(n).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(path: &str, body: Value) -> Result<(FalOp, Value, bool), AppError> {
        let r = convert_request(path, &Bytes::from(body.to_string()))?;
        Ok((r.op, serde_json::from_slice(&r.body).unwrap(), r.want_b64))
    }

    fn is_bad_request(r: Result<(FalOp, Value, bool), AppError>) -> bool {
        matches!(r, Err(AppError::BadRequest(_)))
    }

    #[test]
    fn openrouter_generate() {
        let (op, body, b64) = conv(
            "/v1/images",
            json!({"model":"m","prompt":"p","aspect_ratio":"16:9"}),
        )
        .unwrap();
        assert_eq!(op, FalOp::Generate);
        assert_eq!(
            body,
            json!({"prompt":"p","aspect_ratio":"16:9","sync_mode":true})
        );
        assert!(b64);
    }

    #[test]
    fn openrouter_edit() {
        let (op, body, _) = conv(
            "/v1/images",
            json!({"prompt":"p","input_references":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]}),
        )
        .unwrap();
        assert_eq!(op, FalOp::Edit);
        assert_eq!(body["image_urls"], json!(["data:image/png;base64,AA"]));
        assert!(body.get("input_references").is_none());
    }

    #[test]
    fn openrouter_empty_references_is_generate() {
        let (op, _, _) = conv("/v1/images", json!({"prompt":"p","input_references":[]})).unwrap();
        assert_eq!(op, FalOp::Generate);
    }

    #[test]
    fn openai_edit_json() {
        let (op, body, b64) = conv(
            "/v1/images/edits",
            json!({"images":[{"image_url":"https://x/a.png"}],"prompt":"p",
                   "size":"1024x768","n":2,"response_format":"url",
                   "mask":{"image_url":"https://x/m.png"}}),
        )
        .unwrap();
        assert_eq!(op, FalOp::Edit);
        assert_eq!(
            body,
            json!({"prompt":"p","image_urls":["https://x/a.png"],"num_images":2,
                   "image_size":{"width":1024,"height":768},"mask_url":"https://x/m.png"})
        );
        assert!(!b64);
    }

    #[test]
    fn openai_generations_is_generate() {
        let (op, body, _) = conv(
            "/v1/images/generations",
            json!({"prompt":"p","size":"auto"}),
        )
        .unwrap();
        assert_eq!(op, FalOp::Generate);
        assert_eq!(body["image_size"], json!("auto"));
    }

    #[test]
    fn null_n_and_size_are_absent() {
        let (_, body, _) = conv(
            "/v1/images/generations",
            json!({"prompt":"p","n":null,"size":null}),
        )
        .unwrap();
        assert_eq!(body, json!({"prompt":"p","sync_mode":true}));
    }

    #[test]
    fn image_count_reads_fal_body() {
        assert_eq!(
            image_count(br#"{"images":[{"url":"a"},{"url":"b"}]}"#),
            Some(2)
        );
        assert_eq!(image_count(b"nope"), None);
    }

    #[test]
    fn file_id_rejected() {
        assert!(is_bad_request(conv(
            "/v1/images/edits",
            json!({"prompt":"p","images":[{"file_id":"file-1"}]})
        )));
    }

    #[test]
    fn empty_edit_images_rejected() {
        assert!(is_bad_request(conv(
            "/v1/images/edits",
            json!({"prompt":"p","images":[]})
        )));
        assert!(is_bad_request(conv(
            "/v1/images/edits",
            json!({"prompt":"p"})
        )));
    }

    #[test]
    fn bad_size_rejected() {
        assert!(is_bad_request(conv(
            "/v1/images/generations",
            json!({"prompt":"p","size":"big"})
        )));
    }

    #[test]
    fn bad_response_format_rejected() {
        assert!(is_bad_request(conv(
            "/v1/images/generations",
            json!({"prompt":"p","response_format":"png"})
        )));
    }

    #[test]
    fn fal_knobs_pass_through() {
        let (_, body, _) = conv(
            "/v1/images",
            json!({"prompt":"p","thinking_level":"high","safety_tolerance":"2","quality":"max"}),
        )
        .unwrap();
        assert_eq!(body["thinking_level"], "high");
        assert_eq!(body["safety_tolerance"], "2");
        assert_eq!(body["quality"], "max");
    }

    #[test]
    fn b64_mode_strips_data_uri() {
        let out = convert_response(
            br#"{"images":[{"url":"data:image/png;base64,QUJD","content_type":"image/png"}],"description":"d"}"#,
            true,
            7,
        )
        .unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v, json!({"created":7,"data":[{"b64_json":"QUJD"}]}));
    }

    #[test]
    fn b64_mode_rejects_https_url() {
        let r = convert_response(
            br#"{"images":[{"url":"https://fal.media/a.png"}]}"#,
            true,
            0,
        );
        assert!(matches!(r, Err(AppError::BadGateway(_))));
    }

    #[test]
    fn url_mode_passes_any_url() {
        let out = convert_response(
            br#"{"images":[{"url":"https://fal.media/a.png"},{"url":"data:image/png;base64,AA"}]}"#,
            false,
            1,
        )
        .unwrap();
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(
            v["data"],
            json!([{"url":"https://fal.media/a.png"},{"url":"data:image/png;base64,AA"}])
        );
    }

    #[test]
    fn queue_receipt_names_the_sync_host() {
        let r = convert_response(
            br#"{"status":"IN_QUEUE","request_id":"abc","status_url":"https://queue.fal.run/x/requests/abc/status"}"#,
            true,
            0,
        );
        let Err(AppError::BadGateway(msg)) = r else {
            panic!("expected BadGateway, got {r:?}");
        };
        assert!(msg.contains("fal.run"), "{msg}");
        assert!(msg.contains("queue"), "{msg}");
    }

    #[test]
    fn missing_images_is_bad_gateway() {
        assert!(matches!(
            convert_response(br#"{"detail":"x"}"#, true, 0),
            Err(AppError::BadGateway(_))
        ));
    }
}
