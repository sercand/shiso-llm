//! The pictures an image request carries, read the same way for every target
//! that converts it.
//!
//! The two client image APIs name them differently. OpenRouter `/v1/images`
//! puts source pictures in `input_references`, each a content part
//! (`{"type":"image_url","image_url":{"url":…}}`). OpenAI `/v1/images/edits`
//! puts them in `images`, each `{"image_url":"…"}` or `{"file_id":"…"}`. Both
//! carry an optional `mask` (white marks the area to repaint) and `markup` (a
//! transparent PNG drawn over the first picture, pointing at what to change),
//! in their own picture shape. Both mask and markup apply to the first
//! picture, so a request with either and no picture is refused, and so is one
//! with both: neither OpenAI nor the providers we convert to accept the pair.

use serde_json::{Map, Value};

use crate::error::AppError;
use crate::proxy::extract_content_part_image_url;

/// A converted image request's pictures, as URLs or `data:` URIs.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ImageInputs {
    /// The pictures to edit or take as reference; empty for generation.
    pub images: Vec<String>,
    /// Marks the area of the first picture to repaint.
    pub mask: Option<String>,
    /// A transparent overlay on the first picture marking what to change.
    pub markup: Option<String>,
}

impl ImageInputs {
    /// Reads the pictures of a JSON request on `inbound_path` (canonical:
    /// `/v1/images`, `/v1/images/generations` or `/v1/images/edits`).
    /// `target` names the target kind in the refusal for any other path.
    pub(crate) fn read(
        inbound_path: &str,
        src: &Map<String, Value>,
        target: &str,
    ) -> Result<Self, AppError> {
        let images = match inbound_path {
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
            // OpenAI's generation endpoint takes no pictures at all; a mask
            // sent there is refused below for having nothing to apply to.
            "/v1/images/generations" => Vec::new(),
            "/v1/images/edits" => {
                let urls = match src.get("images") {
                    Some(Value::Array(imgs)) => imgs
                        .iter()
                        .enumerate()
                        .map(|(i, img)| image_ref(img, &format!("images[{i}]")))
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
                    "{other} cannot be sent to a {target} target"
                )));
            }
        };
        let mask = optional_ref(src, "mask")?;
        let markup = optional_ref(src, "markup")?;
        if mask.is_some() && markup.is_some() {
            return Err(AppError::BadRequest(
                "send either mask or markup, not both".into(),
            ));
        }
        if images.is_empty() {
            for (field, set) in [("mask", mask.is_some()), ("markup", markup.is_some())] {
                if set {
                    return Err(AppError::BadRequest(format!(
                        "{field} applies to the first input image, and the request has none"
                    )));
                }
            }
        }
        Ok(Self {
            images,
            mask,
            markup,
        })
    }
}

/// `src[field]` as a picture URL; absent and `null` are `None`.
fn optional_ref(src: &Map<String, Value>, field: &str) -> Result<Option<String>, AppError> {
    match src.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => image_ref(v, field).map(Some),
    }
}

/// A picture in either client shape (`{image_url:"…"}`,
/// `{image_url:{url:"…"}}`) as a URL. An OpenAI `file_id` names a file in
/// OpenAI's own storage, which no converted target can read, so it is
/// refused rather than dropped.
fn image_ref(value: &Value, field: &str) -> Result<String, AppError> {
    if value.get("file_id").is_some_and(|f| !f.is_null()) {
        return Err(AppError::BadRequest(format!(
            "{field}: file_id is not supported by this model; send image_url"
        )));
    }
    extract_content_part_image_url(value)
        .ok_or_else(|| AppError::BadRequest(format!("{field} must have image_url")))
}

/// Whether the client wants base64 back: `b64_json` or no
/// `response_format` (both APIs' default) is `true`, `url` is `false`.
pub(crate) fn wants_b64(src: &Map<String, Value>) -> Result<bool, AppError> {
    match src.get("response_format") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::String(s)) if s == "b64_json" => Ok(true),
        Some(Value::String(s)) if s == "url" => Ok(false),
        Some(other) => Err(AppError::BadRequest(format!(
            "response_format must be \"b64_json\" or \"url\", got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn read(path: &str, body: Value) -> Result<ImageInputs, AppError> {
        let Value::Object(src) = body else {
            panic!("test body must be an object")
        };
        ImageInputs::read(path, &src, "test")
    }

    fn bad(r: Result<ImageInputs, AppError>) -> String {
        match r {
            Err(AppError::BadRequest(m)) => m,
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    #[test]
    fn openrouter_mask_and_markup_take_the_content_part_shape() {
        let part = |u: &str| json!({"type":"image_url","image_url":{"url":u}});
        let got = read(
            "/v1/images",
            json!({"input_references":[part("https://x/a.png")],"mask":part("https://x/m.png")}),
        )
        .unwrap();
        assert_eq!(got.images, vec!["https://x/a.png"]);
        assert_eq!(got.mask.as_deref(), Some("https://x/m.png"));
        let got = read(
            "/v1/images",
            json!({"input_references":[part("a")],"markup":part("data:image/png;base64,AA")}),
        )
        .unwrap();
        assert_eq!(got.markup.as_deref(), Some("data:image/png;base64,AA"));
    }

    #[test]
    fn openai_mask_and_markup_take_the_bare_shape() {
        let got = read(
            "/v1/images/edits",
            json!({"images":[{"image_url":"a"}],"markup":{"image_url":"k"}}),
        )
        .unwrap();
        assert_eq!(
            got,
            ImageInputs {
                images: vec!["a".into()],
                mask: None,
                markup: Some("k".into()),
            }
        );
    }

    #[test]
    fn mask_or_markup_without_a_picture_is_refused() {
        let m = bad(read(
            "/v1/images/generations",
            json!({"mask":{"image_url":"m"}}),
        ));
        assert!(m.contains("mask"), "{m}");
        let m = bad(read("/v1/images", json!({"markup":{"image_url":"k"}})));
        assert!(m.contains("markup"), "{m}");
    }

    #[test]
    fn mask_with_markup_is_refused() {
        let m = bad(read(
            "/v1/images/edits",
            json!({"images":[{"image_url":"a"}],"mask":{"image_url":"m"},"markup":{"image_url":"k"}}),
        ));
        assert!(m.contains("not both"), "{m}");
    }

    #[test]
    fn file_ids_are_refused_everywhere() {
        bad(read(
            "/v1/images/edits",
            json!({"images":[{"file_id":"f"}]}),
        ));
        bad(read(
            "/v1/images/edits",
            json!({"images":[{"image_url":"a"}],"mask":{"file_id":"f"}}),
        ));
    }

    #[test]
    fn null_mask_and_markup_are_absent() {
        let got = read("/v1/images/generations", json!({"mask":null,"markup":null})).unwrap();
        assert_eq!(got, ImageInputs::default());
    }

    #[test]
    fn response_format_reads_both_values() {
        let m = |v: Value| {
            let Value::Object(src) = v else {
                panic!("test body must be an object")
            };
            wants_b64(&src)
        };
        assert!(m(json!({})).unwrap());
        assert!(m(json!({"response_format":"b64_json"})).unwrap());
        assert!(!m(json!({"response_format":"url"})).unwrap());
        assert!(m(json!({"response_format":"png"})).is_err());
    }
}
