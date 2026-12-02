//! Token estimation, session keys and chars-per-token calibration (pure, no I/O).
//! Owned by the "core" sub-session.

use serde_json::{Map, Value};
use std::sync::Mutex;

/// Result of estimating a chat request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Estimate {
    /// Estimated prompt tokens (text / chars-per-token + images * image_tokens).
    pub prompt: u64,
    /// JSON chars counted for the prompt; `0` when the request has images (no calibration).
    pub chars: u64,
    /// Output tokens: `max_tokens`, `max_completion_tokens`, or the configured reserve.
    pub output: u64,
}

impl Estimate {
    /// `prompt + output`.
    pub fn need(&self) -> u64 {
        self.prompt + self.output
    }
}

/// Replaces image parts with `{"type":"image"}` and drops Ollama-native `images` arrays.
/// Returns the stripped value and the number of images removed.
pub fn strip_images(node: &Value) -> (Value, u64) {
    match node {
        Value::Array(items) => {
            let mut count = 0;
            let out = items
                .iter()
                .map(|item| {
                    let (v, n) = strip_images(item);
                    count += n;
                    v
                })
                .collect();
            (Value::Array(out), count)
        }
        Value::Object(map) => {
            if matches!(
                map.get("type").and_then(Value::as_str),
                Some("image_url" | "input_image" | "image")
            ) {
                return (serde_json::json!({"type": "image"}), 1);
            }
            let mut out = Map::new();
            let mut count = 0;
            for (k, v) in map {
                if k == "images"
                    && let Value::Array(imgs) = v
                {
                    // Ollama-native image list.
                    count += imgs.len() as u64;
                    continue;
                }
                let (v, n) = strip_images(v);
                count += n;
                out.insert(k.clone(), v);
            }
            (Value::Object(out), count)
        }
        other => (other.clone(), 0),
    }
}

/// Length in Unicode code points of `json.dumps(value, ensure_ascii=False)` as Python
/// would print it (separators `", "` and `": "`), without allocating the string.
///
/// Numbers are counted from serde_json's text, which can differ from Python's `repr` for
/// some floats (e.g. Python prints `1e+16`, serde_json `1e16`); the difference is a few
/// chars per number and irrelevant for token estimation.
pub fn python_json_len(value: &Value) -> u64 {
    match value {
        Value::Null => 4,
        Value::Bool(true) => 4,
        Value::Bool(false) => 5,
        Value::Number(n) => n.to_string().len() as u64,
        Value::String(s) => python_str_len(s),
        Value::Array(items) => {
            let inner: u64 = items.iter().map(python_json_len).sum();
            2 + inner + 2 * items.len().saturating_sub(1) as u64
        }
        Value::Object(map) => {
            // Each entry is `"key": value`; entries joined by `", "`.
            let inner: u64 = map
                .iter()
                .map(|(k, v)| python_str_len(k) + 2 + python_json_len(v))
                .sum();
            2 + inner + 2 * map.len().saturating_sub(1) as u64
        }
    }
}

/// Code-point length of a quoted JSON string with `ensure_ascii=False` escaping.
fn python_str_len(s: &str) -> u64 {
    2 + s
        .chars()
        .map(|c| match c {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{08}' | '\u{0c}' => 2,
            c if (c as u32) < 0x20 => 6,
            _ => 1,
        })
        .sum::<u64>()
}

/// Estimates tokens for an OpenAI chat-completions body.
pub fn estimate_tokens(
    body: &Value,
    chars_per_token: f64,
    image_tokens: u64,
    output_reserve: u64,
) -> Estimate {
    let empty = Value::Array(Vec::new());
    let messages = body.get("messages").filter(|v| truthy(v)).unwrap_or(&empty);
    let tools = body.get("tools").filter(|v| truthy(v)).unwrap_or(&empty);
    let (messages, images) = strip_images(messages);
    let chars = python_json_len(&messages) + python_json_len(tools);
    // `as u64` truncates toward zero like Python's `int()` and saturates on NaN/inf.
    let prompt = (chars as f64 / chars_per_token) as u64 + images * image_tokens;
    let output = ["max_tokens", "max_completion_tokens"]
        .iter()
        .filter_map(|k| body.get(*k).and_then(positive_int))
        .next()
        .unwrap_or(output_reserve);
    Estimate {
        prompt,
        chars: if images > 0 { 0 } else { chars },
        output,
    }
}

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A token count given as a JSON number (floats truncated), if positive.
fn positive_int(v: &Value) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_f64().filter(|f| *f >= 1.0).map(|f| f as u64))
        .filter(|n| *n > 0)
}

/// `"<base>:<12 hex of sha1>"` over the first system message and first user message.
///
/// Keys are sorted before hashing (like Python's `sort_keys=True`), but the serialization
/// is compact serde_json, so the hash does not match the Python version byte for byte.
pub fn session_key(base: &str, body: &Value) -> String {
    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let first_with_role = |role: &str| {
        msgs.iter()
            .find(|m| m.get("role").and_then(Value::as_str) == Some(role))
    };
    let head: Vec<Value> = [first_with_role("system"), first_with_role("user")]
        .into_iter()
        .flatten()
        .map(sorted_keys)
        .collect();
    let text = serde_json::to_string(&head).unwrap_or_default();
    let hex = sha1_smol::Sha1::from(text.as_bytes()).digest().to_string();
    format!("{base}:{}", &hex[..12])
}

/// Copy of `v` with every object's keys in sorted order, independent of whether
/// serde_json's `preserve_order` feature is enabled somewhere in the dependency graph.
fn sorted_keys(v: &Value) -> Value {
    match v {
        Value::Array(items) => Value::Array(items.iter().map(sorted_keys).collect()),
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(k, v)| (k.clone(), sorted_keys(v)))
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// Adaptive chars-per-token ratio shared across requests.
#[derive(Debug)]
pub struct CharsPerToken(Mutex<f64>);

impl CharsPerToken {
    /// Starts at `initial`.
    pub fn new(initial: f64) -> Self {
        Self(Mutex::new(initial))
    }

    /// Current ratio.
    pub fn get(&self) -> f64 {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Calibrates from real `prompt_tokens`. Ignored when `prompt_tokens < 500` or `chars == 0`.
    /// `exact` (after an underestimate overflow): take `min(current, observed)` directly.
    /// Otherwise: `min(0.8 * current + 0.2 * observed, observed * 1.05)`.
    pub fn learn(&self, chars: u64, prompt_tokens: u64, exact: bool) {
        if prompt_tokens < 500 || chars == 0 {
            return;
        }
        let observed = chars as f64 / prompt_tokens as f64;
        let mut cur = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *cur = if exact {
            // Just underestimated: take the real ratio without smoothing.
            cur.min(observed)
        } else {
            // Bias toward the smaller ratio (overestimating tokens is safer).
            (0.8 * *cur + 0.2 * observed).min(observed * 1.05)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strip_images_replaces_parts_and_drops_native_images() {
        let msgs = json!([
            {"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "input_image", "image_url": "x"},
            ]},
            {"role": "user", "content": "look", "images": ["b64a", "b64b"]},
            {"role": "user", "images": "not-a-list"},
        ]);
        let (out, n) = strip_images(&msgs);
        assert_eq!(n, 4);
        assert_eq!(
            out,
            json!([
                {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image"}, {"type": "image"}]},
                {"role": "user", "content": "look"},
                {"role": "user", "images": "not-a-list"},
            ])
        );
    }

    #[test]
    fn python_json_len_matches_python() {
        // Values from `len(json.dumps(v, ensure_ascii=False))` in CPython.
        assert_eq!(python_json_len(&json!({"a": [1, 2], "b": "x\ny"})), 26);
        assert_eq!(
            python_json_len(&json!(["\u{1}\u{e9}\u{1F600}", {"k": null, "t": true}])),
            36
        );
        assert_eq!(python_json_len(&json!([])), 2);
        assert_eq!(python_json_len(&json!({})), 2);
        assert_eq!(python_json_len(&json!(1.5)), 3);
        assert_eq!(python_json_len(&json!("\u{7f}\t")), 5);
        assert_eq!(python_json_len(&json!(false)), 5);
        assert_eq!(python_json_len(&json!("q\"\\\u{8}\u{c}\r")), 13);
    }

    #[test]
    fn estimate_uses_reserve_or_max_tokens() {
        let body = json!({"messages": [{"role": "user", "content": "hello world"}]});
        let chars = python_json_len(&body["messages"]) + 2;
        let e = estimate_tokens(&body, 3.0, 2048, 16384);
        assert_eq!(
            e,
            Estimate {
                prompt: chars / 3,
                chars,
                output: 16384
            }
        );
        assert_eq!(e.need(), chars / 3 + 16384);

        let mut b = body.clone();
        b["max_tokens"] = json!(0);
        b["max_completion_tokens"] = json!(512);
        assert_eq!(estimate_tokens(&b, 3.0, 2048, 16384).output, 512);
        b["max_tokens"] = json!(100);
        assert_eq!(estimate_tokens(&b, 3.0, 2048, 16384).output, 100);

        let mut t = body.clone();
        t["tools"] = json!([{"type": "function", "function": {"name": "f"}}]);
        let with_tools = estimate_tokens(&t, 1.0, 2048, 0);
        assert_eq!(with_tools.chars, chars - 2 + python_json_len(&t["tools"]));
    }

    #[test]
    fn estimate_with_images_counts_image_tokens_and_hides_chars() {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAAAAAAAAAA"}},
        ]}]});
        let stripped = json!([{"role": "user", "content": [{"type": "text", "text": "what"}, {"type": "image"}]}]);
        let chars = python_json_len(&stripped) + 2;
        let e = estimate_tokens(&body, 2.0, 1000, 10);
        assert_eq!(
            e,
            Estimate {
                prompt: chars / 2 + 1000,
                chars: 0,
                output: 10
            }
        );
    }

    #[test]
    fn estimate_handles_missing_messages() {
        let e = estimate_tokens(&json!({}), 3.0, 1, 7);
        assert_eq!(
            e,
            Estimate {
                prompt: 1,
                chars: 4,
                output: 7
            }
        );
    }

    #[test]
    fn session_key_stable_and_ignores_later_messages() {
        let a = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first"},
        ]});
        let b = json!({"messages": [
            {"content": "sys", "role": "system"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
            {"role": "system", "content": "another system"},
        ]});
        let ka = session_key("saluki", &a);
        assert_eq!(ka, session_key("saluki", &b));
        assert!(ka.starts_with("saluki:"));
        assert_eq!(ka.len(), "saluki:".len() + 12);
        assert!(ka[7..].chars().all(|c| c.is_ascii_hexdigit()));
        let c = json!({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "other"}]});
        assert_ne!(ka, session_key("saluki", &c));
        assert_ne!(ka, session_key("other", &a));
        // No messages at all still yields a key.
        assert_eq!(session_key("x", &json!({})).len(), 14);
    }

    #[test]
    fn learn_ignores_small_or_imageless_samples() {
        let r = CharsPerToken::new(3.0);
        r.learn(1000, 499, false);
        r.learn(0, 10_000, true);
        assert_eq!(r.get(), 3.0);
    }

    #[test]
    fn learn_smooths_toward_observed() {
        let r = CharsPerToken::new(3.0);
        r.learn(4000, 1000, false); // observed 4.0: 0.8*3 + 0.2*4 = 3.2, cap 4.2
        assert!((r.get() - 3.2).abs() < 1e-12);
        let r = CharsPerToken::new(3.0);
        r.learn(2000, 1000, false); // observed 2.0: smoothed 2.8, cap 2.1
        assert!((r.get() - 2.1).abs() < 1e-12);
    }

    #[test]
    fn learn_exact_takes_min() {
        let r = CharsPerToken::new(3.0);
        r.learn(2500, 1000, true);
        assert!((r.get() - 2.5).abs() < 1e-12);
        r.learn(4000, 1000, true);
        assert!((r.get() - 2.5).abs() < 1e-12);
    }
}
