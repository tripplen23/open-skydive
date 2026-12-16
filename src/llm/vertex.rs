//! Google Cloud Vertex AI native streaming provider (`streamGenerateContent?alt=sse`).
//!
//! Works with all `google-vertex` Gemini models (e.g. `gemini-3.8-flash`,
//! `gemini-4-argon/carbon/hydrogen/neon`, `gemini-robotics-er-2-preview`),
//! authenticating via ADC (`crate::vertex_auth`).

use super::tags::{TagEvent, TagParser};
use super::{
    ChatModel, Flow, Message, Part, Request, StreamEvent, ToolCall, Turn, hermes_render_calls,
    hermes_render_result, hermes_tools_prompt, http_error, read_sse, uses_native_tools,
};
use crate::config::ModelConfig;
use crate::realtime::gemini::function_declaration;
use crate::vertex_auth;
use anyhow::Result;
use serde_json::{Value, json};
use std::time::Duration;

pub struct GoogleVertex {
    cfg: ModelConfig,
    http: reqwest::blocking::Client,
}

impl GoogleVertex {
    pub fn new(cfg: ModelConfig) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(10)))
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(300))
            .tcp_nodelay(true)
            .build()?;
        Ok(Self { cfg, http })
    }

    fn endpoint_url(&self) -> Result<String> {
        let project = vertex_auth::resolve_project(self.cfg.vertex_project.as_deref())?;
        let location = vertex_auth::resolve_location(self.cfg.vertex_location.as_deref(), "global");
        Ok(vertex_auth::rest_stream_url(&project, &location, &self.cfg.name))
    }

    pub fn build_body(&self, req: &Request<'_>) -> Value {
        let native = uses_native_tools(&self.cfg);
        let mut system = req.system.to_string();
        if !native && !req.tools.is_empty() {
            system.push_str(&hermes_tools_prompt(req.tools));
        }

        let mut contents: Vec<Value> = Vec::new();
        for m in req.messages {
            let (role, parts): (&str, Vec<Value>) = match m {
                Message::User(ps) => (
                    "user",
                    ps.iter()
                        .map(|p| match p {
                            Part::Text(t) => json!({ "text": t }),
                            Part::Image(b64) => json!({
                                "inlineData": {
                                    "mimeType": "image/jpeg",
                                    "data": b64,
                                }
                            }),
                        })
                        .collect(),
                ),
                Message::Assistant { text, calls } => {
                    let mut parts = Vec::new();
                    if native {
                        if !text.trim().is_empty() {
                            parts.push(json!({ "text": text }));
                        }
                        for c in calls {
                            let args = if c.args.is_object() {
                                c.args.clone()
                            } else {
                                json!({})
                            };
                            parts.push(json!({
                                "functionCall": {
                                    "name": c.name,
                                    "args": args,
                                }
                            }));
                        }
                    } else {
                        let rendered = hermes_render_calls(text, calls);
                        if !rendered.is_empty() {
                            parts.push(json!({ "text": rendered }));
                        }
                    }
                    if parts.is_empty() {
                        parts.push(json!({ "text": "(no action)" }));
                    }
                    ("model", parts)
                }
                Message::ToolResult { call_id: _, name, text } => {
                    let part = if native {
                        let response = match serde_json::from_str::<Value>(text) {
                            Ok(v @ Value::Object(_)) => v,
                            _ => json!({ "result": text }),
                        };
                        json!({
                            "functionResponse": {
                                "name": name,
                                "response": response,
                            }
                        })
                    } else {
                        json!({ "text": hermes_render_result(name, text) })
                    };
                    ("user", vec![part])
                }
            };

            // Merge consecutive turns of the same role (required by Vertex Gemini).
            match contents.last_mut() {
                Some(last) if last["role"] == role => {
                    if let Some(arr) = last["parts"].as_array_mut() {
                        arr.extend(parts);
                    }
                }
                _ => contents.push(json!({ "role": role, "parts": parts })),
            }
        }

        let mut gen_cfg = json!({
            "maxOutputTokens": self.cfg.max_tokens,
        });
        if self.cfg.temperature >= 0.0 {
            gen_cfg["temperature"] = json!(self.cfg.temperature);
        }
        if let Some(budget) = self.cfg.thinking_budget {
            gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": budget });
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": gen_cfg,
        });
        if !system.trim().is_empty() {
            body["systemInstruction"] = json!({
                "parts": [{ "text": system }]
            });
        }
        if native && !req.tools.is_empty() {
            let decls: Vec<Value> = req.tools.iter().map(function_declaration).collect();
            body["tools"] = json!([{ "functionDeclarations": decls }]);
        }
        body
    }

    fn send_request(&self, url: &str, body: &Value, force_refresh: bool) -> Result<reqwest::blocking::Response> {
        let token = vertex_auth::access_token(force_refresh)?;
        let resp = self
            .http
            .post(url)
            .bearer_auth(token)
            .header("Accept", "text/event-stream")
            .json(body)
            .send()?;
        Ok(resp)
    }
}

fn process_chunk(
    data: &str,
    parser: &mut TagParser,
    call_seq: &mut u64,
    turn: &mut Turn,
    on_event: &mut dyn FnMut(StreamEvent<'_>) -> Flow,
) -> Result<bool> {
    if data.is_empty() || data == "[DONE]" {
        return Ok(true);
    }
    let v: Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(e) => {
            log::debug!("vertex: ignoring non-JSON SSE chunk: {e}");
            return Ok(true);
        }
    };
    let Some(parts) = v
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)
    else {
        return Ok(true);
    };

    for p in parts {
        let is_thought = p.get("thought").and_then(Value::as_bool) == Some(true);
        if let Some(t) = p.get("text").and_then(Value::as_str)
            && !t.is_empty()
        {
            if is_thought {
                if on_event(StreamEvent::Thinking(t)) == Flow::Abort {
                    turn.aborted = true;
                    return Ok(false);
                }
            } else {
                let mut aborted = false;
                parser.feed(t, &mut |ev| {
                    if aborted {
                        return;
                    }
                    let flow = match ev {
                        TagEvent::Text(s) => {
                            turn.text.push_str(&s);
                            on_event(StreamEvent::Text(&s))
                        }
                        TagEvent::Thinking(s) => on_event(StreamEvent::Thinking(&s)),
                        TagEvent::Call(c) => {
                            turn.calls.push(c.clone());
                            on_event(StreamEvent::Call(c))
                        }
                    };
                    if flow == Flow::Abort {
                        aborted = true;
                    }
                });
                if aborted {
                    turn.aborted = true;
                    return Ok(false);
                }
            }
        }
        if let Some(fc) = p.get("functionCall")
            && let Some(name) = fc.get("name").and_then(Value::as_str)
        {
            *call_seq += 1;
            let id = fc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| format!("vertex_call_{}", *call_seq));
            let args = match fc.get("args") {
                Some(a) if a.is_object() => a.clone(),
                _ => json!({}),
            };
            let call = ToolCall {
                id,
                name: name.to_string(),
                args,
            };
            turn.calls.push(call.clone());
            if on_event(StreamEvent::Call(call)) == Flow::Abort {
                turn.aborted = true;
                return Ok(false);
            }
        }
    }
    Ok(true)
}

impl ChatModel for GoogleVertex {
    fn stream(
        &self,
        req: &Request<'_>,
        on_event: &mut dyn FnMut(StreamEvent<'_>) -> Flow,
    ) -> Result<Turn> {
        let url = self.endpoint_url()?;
        let body = self.build_body(req);
        let mut resp = self.send_request(&url, &body, false)?;
        if resp.status().as_u16() == 401 {
            resp = self.send_request(&url, &body, true)?;
        }
        if !resp.status().is_success() {
            return Err(http_error(resp));
        }

        let mut turn = Turn::default();
        let mut parser = TagParser::default();
        let mut call_seq = 0u64;

        read_sse(resp, |_event, data| {
            process_chunk(data, &mut parser, &mut call_seq, &mut turn, on_event)
        })?;

        if !turn.aborted {
            let mut aborted = false;
            parser.finish(&mut |ev| {
                if aborted {
                    return;
                }
                let flow = match ev {
                    TagEvent::Text(s) => {
                        turn.text.push_str(&s);
                        on_event(StreamEvent::Text(&s))
                    }
                    TagEvent::Thinking(s) => on_event(StreamEvent::Thinking(&s)),
                    TagEvent::Call(c) => {
                        turn.calls.push(c.clone());
                        on_event(StreamEvent::Call(c))
                    }
                };
                if flow == Flow::Abort {
                    aborted = true;
                }
            });
            if aborted {
                turn.aborted = true;
            }
        }
        Ok(turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Provider;
    use crate::llm::ToolSpec;

    fn test_cfg() -> ModelConfig {
        ModelConfig {
            provider: Provider::GoogleVertex,
            name: "gemini-3.8-flash".into(),
            vertex_project: Some("my-gcp-project".into()),
            vertex_location: Some("global".into()),
            ..ModelConfig::default()
        }
    }

    #[test]
    fn builds_native_body_with_images_and_tools() {
        let v = GoogleVertex::new(test_cfg()).unwrap();
        let tools = [ToolSpec {
            name: "click",
            description: "Click a point",
            parameters: json!({
                "type": "object",
                "properties": { "x": { "type": "integer" }, "y": { "type": "integer" } },
                "required": ["x", "y"]
            }),
        }];
        let msgs = [
            Message::User(vec![
                Part::Text("click ok".into()),
                Part::Image("AAAA".into()),
            ]),
            Message::Assistant {
                text: String::new(),
                calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "click".into(),
                    args: json!({"x": 100, "y": 200}),
                }],
            },
            Message::ToolResult {
                call_id: "c1".into(),
                name: "click".into(),
                text: "clicked".into(),
            },
        ];
        let body = v.build_body(&Request {
            system: "Be brief.",
            messages: &msgs,
            tools: &tools,
        });
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be brief.");
        assert_eq!(body["contents"].as_array().unwrap().len(), 3);
        assert_eq!(body["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/jpeg");
        assert_eq!(body["contents"][1]["role"], "model");
        assert_eq!(body["contents"][1]["parts"][0]["functionCall"]["name"], "click");
        assert_eq!(body["contents"][2]["parts"][0]["functionResponse"]["response"]["result"], "clicked");
        assert_eq!(body["tools"][0]["functionDeclarations"][0]["name"], "click");
    }

    #[test]
    fn parses_sse_text_thought_and_function_call() {
        let mut parser = TagParser::default();
        let mut seq = 0;
        let mut turn = Turn::default();
        let mut thoughts = String::new();

        let chunk = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "thinking...", "thought": true },
                        { "text": "Clicking now." },
                        { "functionCall": { "name": "click", "args": { "x": 500, "y": 300 } } }
                    ]
                }
            }]
        })
        .to_string();

        let keep_going = process_chunk(&chunk, &mut parser, &mut seq, &mut turn, &mut |ev| {
            if let StreamEvent::Thinking(t) = ev {
                thoughts.push_str(t);
            }
            Flow::Continue
        })
        .unwrap();

        assert!(keep_going);
        assert_eq!(thoughts, "thinking...");
        assert_eq!(turn.text, "Clicking now.");
        assert_eq!(turn.calls.len(), 1);
        assert_eq!(turn.calls[0].name, "click");
        assert_eq!(turn.calls[0].args["x"], 500);
    }
}
