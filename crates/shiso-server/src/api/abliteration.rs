//! Per-request runtime directional-ablation switch via HTTP header.
//!
//! Every text generation surface (`/v1/chat/completions`, `/v1/completions`,
//! `/v1/responses`, `/v1/messages`) reads [`ABLITERATION_HEADER`]. When the
//! server has no `--abliteration-edit` file loaded, the flag is a silent no-op
//! and the model runs unmodified.

use axum::http::HeaderMap;

use crate::error::AppError;

/// The HTTP header that activates a loaded runtime abliteration edit for one
/// request (`true`/`1`/`yes`/`on` to enable; `false`/`0`/`no`/`off` or absent
/// to leave off unless `--abliteration-always` is enabled).
pub const ABLITERATION_HEADER: &str = "x-shiso-abliteration";

/// Parses [`ABLITERATION_HEADER`] from `headers`.
///
/// Absent header returns `Ok(false)`.
///
/// # Errors
///
/// Returns `400 Bad Request` when the header is present with non-UTF-8 bytes
/// or an unrecognized boolean spelling.
pub fn header_enabled(headers: &HeaderMap) -> Result<bool, AppError> {
    let Some(raw) = headers.get(ABLITERATION_HEADER) else {
        return Ok(false);
    };
    let value = raw.to_str().map_err(|_not_text| {
        AppError::bad_request(
            "the X-Shiso-Abliteration header is not text",
            Some("abliteration"),
            "invalid_request",
        )
    })?;
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(AppError::bad_request(
            format!(
                "the X-Shiso-Abliteration header must be a boolean \
                 (\"true\", \"false\", \"1\", \"0\", \"yes\", \"no\", \"on\" or \"off\"), \
                 not {value:?}"
            ),
            Some("abliteration"),
            "invalid_request",
        )),
    }
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, StatusCode};

    use super::{ABLITERATION_HEADER, header_enabled};

    fn with_header(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(ABLITERATION_HEADER, value.parse().expect("header value"));
        headers
    }

    #[test]
    fn absent_header_is_false() {
        assert!(!header_enabled(&HeaderMap::new()).expect("absent"));
    }

    #[test]
    fn truthy_and_falsy_spellings_parse_case_insensitively() {
        for v in ["true", "TRUE", "1", "yes", "On", " true "] {
            assert!(
                header_enabled(&with_header(v)).expect(v),
                "expected true for {v}"
            );
        }
        for v in ["false", "FALSE", "0", "no", "Off", " false "] {
            assert!(
                !header_enabled(&with_header(v)).expect(v),
                "expected false for {v}"
            );
        }
    }

    #[test]
    fn invalid_header_value_is_refused_with_400() {
        let err = header_enabled(&with_header("maybe")).expect_err("invalid spelling");
        assert_eq!(err.status(), StatusCode::BAD_REQUEST);
    }
}
