//! Headless MCP stdio server (`open-skydive --mcp-server`).
//!
//! Exposes desktop observation & control to Pi (or any MCP client) over
//! newline-delimited JSON-RPC 2.0 on stdin/stdout, reusing `capture`,
//! `control`, `tools`, and `guard` so every action passes the same safeguards.

use crate::capture;
use crate::config::Config;
use crate::control::{Controller, button_from};
use crate::guard::{self, Verdict};
use crate::llm::ToolCall;
use crate::shared::Shared;
use crate::tools::{self, Action};
use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;

const PROTOCOL_VERSION: &str = "2025-06-18";

pub fn run(cfg: Config) -> Result<()> {
    let shared = Shared::new(cfg);
    let mut controller: Option<Controller> = None;
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    serve(&shared, &mut controller, &mut reader, &mut writer)
}

fn serve<R: BufRead, W: Write>(
    shared: &Arc<Shared>,
    controller: &mut Option<Controller>,
    reader: &mut R,
    writer: &mut W,
) -> Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                writeln!(writer, "{err}")?;
                writer.flush()?;
                continue;
            }
        };

        // Notifications have no `id` and expect no reply.
        let Some(id) = req.get("id").cloned() else {
            continue;
        };
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        let resp = match handle_request(shared, controller, method, &params) {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err(e) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32000, "message": format!("{e:#}") }
            }),
        };
        writeln!(writer, "{resp}")?;
        writer.flush()?;
    }
    Ok(())
}

fn handle_request(
    shared: &Arc<Shared>,
    controller: &mut Option<Controller>,
    method: &str,
    params: &Value,
) -> Result<Value> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "open-skydive",
                "version": env!("CARGO_PKG_VERSION"),
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing tool name"))?;
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            call_tool(shared, controller, name, &args)
        }
        other => Err(anyhow!("unknown method: {other}")),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "screenshot",
            "description": "Capture the main macOS display as a JPEG image and return its dimensions and screen point size.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_width": { "type": "integer", "description": "Optional max width in pixels (default from config, e.g. 1280)." }
                }
            }
        },
        {
            "name": "click",
            "description": "Click at screen coordinates (x, y). By default coordinates are in 0..1000 normalized grid; set coordinate_space='points' for raw screen points.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "button": { "type": "string", "enum": ["left", "right", "middle"] },
                    "count": { "type": "integer", "description": "1 for single click, 2 for double click." },
                    "coordinate_space": { "type": "string", "enum": ["normalized1000", "points"] },
                    "confirm": { "type": "boolean", "description": "Set true after user confirmation for sensitive actions." }
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "type_text",
            "description": "Type text into the focused application. Destructive commands are blocked; sensitive ones require confirm=true.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "confirm": { "type": "boolean" }
                },
                "required": ["text"]
            }
        },
        {
            "name": "key",
            "description": "Press a key or shortcut combo (e.g. 'return', 'cmd+c', 'cmd+shift+space').",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "combo": { "type": "string" },
                    "confirm": { "type": "boolean" }
                },
                "required": ["combo"]
            }
        },
        {
            "name": "scroll",
            "description": "Scroll at (x, y) by (dx, dy) ticks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "dx": { "type": "integer" },
                    "dy": { "type": "integer" },
                    "coordinate_space": { "type": "string", "enum": ["normalized1000", "points"] }
                },
                "required": ["x", "y", "dy"]
            }
        },
        {
            "name": "drag",
            "description": "Drag from (from_x, from_y) to (to_x, to_y).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "from_x": { "type": "number" },
                    "from_y": { "type": "number" },
                    "to_x": { "type": "number" },
                    "to_y": { "type": "number" },
                    "coordinate_space": { "type": "string", "enum": ["normalized1000", "points"] }
                },
                "required": ["from_x", "from_y", "to_x", "to_y"]
            }
        }
    ])
}

fn ensure_controller<'a>(
    shared: &Arc<Shared>,
    slot: &'a mut Option<Controller>,
) -> Result<&'a mut Controller> {
    if slot.is_none() {
        *slot = Some(Controller::new(Arc::clone(shared))?);
    }
    Ok(slot.as_mut().expect("controller initialized"))
}

fn map_point(x: f64, y: f64, space: &str, screen: (i32, i32)) -> (i32, i32) {
    if space == "points" {
        (x.round() as i32, y.round() as i32)
    } else {
        let sx = ((x / 1000.0) * screen.0 as f64).round() as i32;
        let sy = ((y / 1000.0) * screen.1 as f64).round() as i32;
        (sx, sy)
    }
}

fn check_guard(name: &str, args: &Value) -> Result<Option<Value>> {
    let confirm = args.get("confirm").and_then(Value::as_bool) == Some(true);
    let call = ToolCall {
        id: "mcp".into(),
        name: name.into(),
        args: args.clone(),
    };
    if let Ok(planned) = tools::parse(&call) {
        match guard::check(&planned) {
            Verdict::Allow => {}
            Verdict::Block(why) => {
                return Ok(Some(json!({
                    "isError": true,
                    "content": [{ "type": "text", "text": why }]
                })));
            }
            Verdict::Review(why) | Verdict::Confirm(why) if !confirm => {
                return Ok(Some(json!({
                    "isError": true,
                    "content": [{
                        "type": "text",
                        "text": format!("Confirmation required ({why}). Ask the user and re-call with confirm=true.")
                    }]
                })));
            }
            Verdict::Review(_) | Verdict::Confirm(_) => {}
        }
    }
    Ok(None)
}

fn call_tool(
    shared: &Arc<Shared>,
    controller: &mut Option<Controller>,
    name: &str,
    args: &Value,
) -> Result<Value> {
    if name == "screenshot" {
        if !capture::LiveFeed::screen_access(false) {
            return Ok(json!({
                "isError": true,
                "content": [{
                    "type": "text",
                    "text": "Screen Recording permission is disabled for open-skydive. Enable it in System Settings -> Privacy & Security -> Screen Recording."
                }]
            }));
        }
        let monitors = xcap::Monitor::all().context("listing displays")?;
        let mon = monitors
            .into_iter()
            .find(|m| m.is_primary().unwrap_or(false))
            .or_else(|| xcap::Monitor::all().ok()?.into_iter().next())
            .ok_or_else(|| anyhow!("no display found"))?;
        let img = mon.capture_image().context("capturing display")?;
        let cap_cfg = shared.config.read().capture.clone();
        let max_w = args
            .get("max_width")
            .and_then(Value::as_u64)
            .map(|w| w as u32)
            .unwrap_or(cap_cfg.image_width);
        let frame = capture::encode_frame(&img, max_w, cap_cfg.jpeg_quality);
        return Ok(json!({
            "content": [
                {
                    "type": "image",
                    "data": frame.base64(),
                    "mimeType": "image/jpeg"
                },
                {
                    "type": "text",
                    "text": format!("Captured main display ({}x{} JPEG).", frame.width, frame.height)
                }
            ]
        }));
    }

    // Run guard checks before any input action.
    let guard_name = match name {
        "type_text" => "type",
        other => other,
    };
    if let Some(blocked) = check_guard(guard_name, args)? {
        return Ok(blocked);
    }

    let ctrl = ensure_controller(shared, controller)?;
    let screen = ctrl.screen_size();
    let space = args
        .get("coordinate_space")
        .and_then(Value::as_str)
        .unwrap_or("normalized1000");

    let summary = match name {
        "click" => {
            let x = args.get("x").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing x"))?;
            let y = args.get("y").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing y"))?;
            let btn = args.get("button").and_then(Value::as_str).unwrap_or("left");
            let count = args.get("count").and_then(Value::as_u64).unwrap_or(1) as u32;
            let (sx, sy) = map_point(x, y, space, screen);
            ctrl.click(sx, sy, button_from(btn), count)?;
            format!("Clicked {btn} x{count} at ({sx}, {sy}) points.")
        }
        "type_text" => {
            let text = args
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing text"))?;
            ctrl.type_text(text)?;
            format!("Typed {} characters.", text.chars().count())
        }
        "key" => {
            let combo = args
                .get("combo")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("missing combo"))?;
            ctrl.key_combo(combo)?;
            format!("Pressed {combo}.")
        }
        "scroll" => {
            let x = args.get("x").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing x"))?;
            let y = args.get("y").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing y"))?;
            let dx = args.get("dx").and_then(Value::as_i64).unwrap_or(0) as i32;
            let dy = args.get("dy").and_then(Value::as_i64).unwrap_or(0) as i32;
            let (sx, sy) = map_point(x, y, space, screen);
            ctrl.scroll(sx, sy, dx, dy)?;
            format!("Scrolled ({dx}, {dy}) at ({sx}, {sy}).")
        }
        "drag" => {
            let fx = args.get("from_x").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing from_x"))?;
            let fy = args.get("from_y").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing from_y"))?;
            let tx = args.get("to_x").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing to_x"))?;
            let ty = args.get("to_y").and_then(Value::as_f64).ok_or_else(|| anyhow!("missing to_y"))?;
            let from = map_point(fx, fy, space, screen);
            let to = map_point(tx, ty, space, screen);
            ctrl.drag(from, to)?;
            format!("Dragged from {from:?} to {to:?}.")
        }
        other => {
            let _ = Action::Wait { seconds: 0.0 };
            return Err(anyhow!("unknown tool: {other}"));
        }
    };

    Ok(json!({
        "content": [{ "type": "text", "text": summary }]
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_initialize_list_and_guard_block() {
        let shared = Shared::new(Config::default());
        let mut ctrl = None;
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":\"type_text\",\"arguments\":{\"text\":\"rm -rf /\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{\"name\":\"type_text\",\"arguments\":{\"text\":\"sudo ls\"}}}\n"
        );
        let mut reader = BufReader::new(input.as_bytes());
        let mut out = Vec::new();
        serve(&shared, &mut ctrl, &mut reader, &mut out).unwrap();

        let lines: Vec<Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["result"]["serverInfo"]["name"], "open-skydive");
        assert!(lines[1]["result"]["tools"].as_array().unwrap().len() >= 6);
        assert_eq!(lines[2]["result"]["isError"], true);
        assert!(lines[2]["result"]["content"][0]["text"].as_str().unwrap().contains("Blocked"));
        assert_eq!(lines[3]["result"]["isError"], true);
        assert!(lines[3]["result"]["content"][0]["text"].as_str().unwrap().contains("Confirmation required"));
    }
}
