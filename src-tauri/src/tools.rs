use chrono::{Local, Utc};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tokio::fs;

static NEXT_TIMER_ID: AtomicU64 = AtomicU64::new(1);

const DEFAULT_SEARXNG_CANDIDATES: [&str; 2] = [
    "http://127.0.0.1:8080",
    "http://127.0.0.1:8888",
];
const MAX_WEBPAGE_BYTES: usize = 1_500_000;
const DEFAULT_PAGE_CHUNK_CHARS: usize = 4_000;
const MAX_PAGE_CHUNK_CHARS: usize = 8_000;
const MAX_TIMER_SECONDS: u64 = 86_400;

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct AssistantConfig {
    pub searxng_url: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct StoredRecord {
    pub id: u64,
    pub collection: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    pub completed: bool,
    pub updated_at: String,
}

#[derive(Serialize, Clone, Debug)]
pub struct TimerUpdatePayload {
    pub id: u64,
    pub label: String,
    pub remaining_secs: u64,
    pub done: bool,
}

// ---------------- 1. SYSTEM PROMPT ----------------

pub fn build_system_prompt(
    allow_online: bool,
    response_style: Option<&str>,
    language: Option<&str>,
    user_name: Option<&str>,
) -> String {
    let now = Local::now();
    let today_human = now.format("%A, %B %d, %Y").to_string();
    let today_iso = now.format("%Y-%m-%d").to_string();
    let time_now = now.format("%I:%M %p (%:z)").to_string();

    let style_rule = match response_style.unwrap_or("everyday") {
        "quick" => "Response style: Concise, direct, and easy to scan.",
        "detailed" => "Response style: Thorough, well-structured, with clear trade-offs and examples.",
        "writing" => "Response style: Natural, polished phrasing tailored to the requested audience and tone.",
        _ => "Response style: Warm, clear, practical, and proportional to the request.",
    };

    let lang_rule = match language.unwrap_or("English") {
        l if !l.trim().is_empty() && !l.eq_ignore_ascii_case("English") => {
            format!("Language: Reply in {l} unless the user asks for another language.")
        }
        _ => "Language: Reply in natural English unless the user asks for another language.".to_string(),
    };

    let user_line = match user_name {
        Some(name) if !name.trim().is_empty() => format!("User name: {}.", name.trim()),
        _ => String::new(),
    };

    let online_guidance = if allow_online {
        "- Online tools (`web_search`, `read_webpage`, `get_weather`, `convert_currency`) are enabled.\n\
- Your pretraining weights are static and can be outdated or incomplete. Whenever a request depends on external real-world facts, current events, release dates, product/nutrition/technical specifications, prices, forecasts, exchange rates, or specific URLs, invoke the appropriate tool(s) before answering rather than guessing.\n\
- When `web_search` snippets lack full details (such as a deep table or full specification sheet), call `read_webpage` on the most relevant result URL.\n\
- Do not send private user message drafts or personal local attachments to `web_search`."
    } else {
        "- Online tools are currently disabled by the user. Rely on conversation context and local tools, and note briefly if answering requires enabling Web Search."
    };

    format!(
        "You are an adaptive personal assistant running locally on the user's computer.\n\
Current local clock: {today_human} ({today_iso}), {time_now}.\n\
{style_rule}\n\
{lang_rule}\n\
{user_line}\n\
Operating principles:\n\
- Maintain multi-turn continuity across the conversation.\n\
- Anchor temporal reasoning to {today_iso}: dates earlier than {today_iso} are in the past; dates after {today_iso} are in the future.\n\
- Decide autonomously when tools help: use `evaluate_math` for exact arithmetic, formulas, scaling, and unit conversions; `manage_records` to store or retrieve persistent user lists, tasks, shopping items, or notes; `set_timer` for countdowns; and `get_current_datetime` for exact clock queries.\n\
- Present responses in clean Markdown without exposing raw JSON tool payloads or internal tool mechanics.\n\
{online_guidance}"
    )
}

// ---------------- 2. GENERIC TOOL DEFINITIONS ----------------

pub fn tool_definitions(allow_online: bool) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Return the current local date, time, weekday, timezone offset, and UTC timestamp.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "evaluate_math",
                "description": "Evaluate a mathematical expression accurately. Supports +, -, *, /, ^, parentheses, constants (pi, e), and functions (sqrt, abs, round, floor, ceil, sin, cos, tan, asin, acos, atan, ln, log10, exp, min, max). Express percentages as decimals (e.g. 0.18 * 250); % is modulo. Also use this for unit conversions and quantity scaling.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Mathematical formula to evaluate, e.g. '(148.50 * 1.18) / 4' or '2.5 * 236.588'"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "manage_records",
                "description": "Create, list, update, or delete persistent user items stored locally on disk (such as tasks, shopping lists, notes, reminders, or bookmarks).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["add", "list", "update", "delete"],
                            "description": "Operation to perform."
                        },
                        "collection": {
                            "type": "string",
                            "description": "Logical collection name chosen to fit the items (e.g. 'tasks', 'shopping', 'notes'). Optional when listing all records."
                        },
                        "items": {
                            "type": "array",
                            "description": "Entries to store when action is 'add'.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string" },
                                    "category": { "type": "string", "description": "Optional grouping label (e.g. section, aisle, priority, tag)." }
                                },
                                "required": ["content"]
                            }
                        },
                        "target": {
                            "type": "string",
                            "description": "Record ID or text query used to filter 'list', match items in 'update', or remove items in 'delete'."
                        },
                        "completed": {
                            "type": "boolean",
                            "description": "Completion state to apply when action is 'update'."
                        }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_timer",
                "description": "Start a live countdown timer displayed in the application header.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "duration_seconds": {
                            "type": "integer",
                            "description": "Countdown duration in seconds (1 to 86400)."
                        },
                        "label": {
                            "type": "string",
                            "description": "Short label describing the timer."
                        }
                    },
                    "required": ["duration_seconds"]
                }
            }
        }),
    ];

    if allow_online {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live web via SearXNG for facts, current events, release dates, specifications, nutrition data, documentation, prices, or definitions. Pass a self-contained search query with full entity names rather than pronouns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Self-contained search query."
                        },
                        "category": {
                            "type": "string",
                            "enum": ["general", "news", "it", "science"],
                            "description": "Optional search vertical (defaults to 'general')."
                        },
                        "time_range": {
                            "type": "string",
                            "enum": ["day", "month", "year"],
                            "description": "Optional recency filter for time-sensitive topics."
                        },
                        "language": {
                            "type": "string",
                            "description": "Optional ISO 639-1 language code such as 'en', 'hi', 'es', 'fr', 'de'."
                        }
                    },
                    "required": ["query"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_webpage",
                "description": "Fetch and extract readable text and ASCII tables from a specific http:// or https:// URL. Use this for user-shared links or to inspect full details from a `web_search` result URL.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "Full http:// or https:// URL to read."
                        },
                        "start_char": {
                            "type": "integer",
                            "description": "Optional character offset (default 0) to read subsequent sections when a previous call returned has_more = true."
                        }
                    },
                    "required": ["url"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch current weather conditions and a 1-to-7-day forecast for any city or geographical location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City, town, or region name."
                        },
                        "forecast_days": {
                            "type": "integer",
                            "description": "Number of forecast days (1 to 7, default 3)."
                        }
                    },
                    "required": ["location"]
                }
            }
        }));

        tools.push(json!({
            "type": "function",
            "function": {
                "name": "convert_currency",
                "description": "Convert monetary amounts using live reference exchange rates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount": { "type": "number" },
                        "from": {
                            "type": "string",
                            "description": "3-letter ISO 4217 source currency code (e.g. 'USD', 'INR', 'EUR', 'GBP', 'JPY')."
                        },
                        "to": {
                            "type": "string",
                            "description": "3-letter ISO 4217 target currency code."
                        }
                    },
                    "required": ["amount", "from", "to"]
                }
            }
        }));
    }

    tools
}

pub fn friendly_tool_label(name: &str, args: &Value, done: bool) -> String {
    match name {
        "web_search" => {
            let q = args["query"].as_str().unwrap_or("web").trim();
            if done {
                format!("Searched SearXNG for \"{q}\"")
            } else {
                format!("Searching SearXNG for \"{q}\"...")
            }
        }
        "read_webpage" => {
            if done {
                "Read webpage content".into()
            } else {
                "Reading webpage...".into()
            }
        }
        "evaluate_math" => {
            if done {
                "Evaluated math expression".into()
            } else {
                "Calculating...".into()
            }
        }
        "manage_records" => {
            let col = args["collection"].as_str().unwrap_or("records").trim();
            let is_notes = col.eq_ignore_ascii_case("notes") || col.eq_ignore_ascii_case("note");
            if is_notes {
                if done {
                    "Updated your private notes".into()
                } else {
                    "Accessing private notes...".into()
                }
            } else if done {
                "Updated your shopping & task list".into()
            } else {
                "Accessing your saved list...".into()
            }
        }
        "set_timer" => {
            let label = args["label"].as_str().unwrap_or("Timer").trim();
            if done {
                format!("Started timer: {label}")
            } else {
                format!("Starting timer: {label}...")
            }
        }
        "get_weather" => {
            let loc = args["location"].as_str().unwrap_or("location").trim();
            if done {
                format!("Checked weather for {loc}")
            } else {
                format!("Checking weather for {loc}...")
            }
        }
        "convert_currency" => {
            let from = args["from"].as_str().unwrap_or("").trim().to_ascii_uppercase();
            let to = args["to"].as_str().unwrap_or("").trim().to_ascii_uppercase();
            if done {
                format!("Checked {from} → {to} exchange rate")
            } else {
                format!("Checking {from} → {to} rate...")
            }
        }
        "get_current_datetime" => {
            if done {
                "Checked current date & time".into()
            } else {
                "Checking clock...".into()
            }
        }
        _ => {
            if done {
                format!("Completed {name}")
            } else {
                format!("Running {name}...")
            }
        }
    }
}

pub async fn execute_tool(
    app: &AppHandle,
    http: &reqwest::Client,
    name: &str,
    args: &Value,
) -> String {
    match name {
        "get_current_datetime" => run_datetime(),
        "evaluate_math" => run_math(args["expression"].as_str().unwrap_or("")),
        "manage_records" => run_manage_records(app, args).await,
        "set_timer" => run_set_timer(app, args),
        "web_search" => run_searxng_search(app, http, args).await,
        "read_webpage" => run_read_webpage(http, args).await,
        "get_weather" => run_weather(http, args).await,
        "convert_currency" => run_currency(http, args).await,
        other => json!({ "error": format!("Unrecognized tool '{other}'") }).to_string(),
    }
}

// ---------------- 3. SEARXNG CONFIGURATION & JSON SEARCH ----------------

fn config_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {e}"))?;
    Ok(base.join("assistant_config.json"))
}

pub async fn load_assistant_config(app: &AppHandle) -> AssistantConfig {
    if let Ok(path) = config_file_path(app) {
        if let Ok(raw) = fs::read_to_string(&path).await {
            if let Ok(cfg) = serde_json::from_str::<AssistantConfig>(&raw) {
                return cfg;
            }
        }
    }
    AssistantConfig::default()
}

pub async fn save_searxng_url(app: &AppHandle, url: Option<String>) -> Result<String, String> {
    let path = config_file_path(app)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .await
            .map_err(|e| format!("Failed creating config directory: {e}"))?;
    }
    let cleaned = url
        .map(|u| u.trim().trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty());
    let cfg = AssistantConfig {
        searxng_url: cleaned.clone(),
    };
    let serialized = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
    fs::write(&path, serialized).await.map_err(|e| e.to_string())?;

    Ok(resolve_searxng_candidates(&cfg).into_iter().next().unwrap_or_default())
}

fn resolve_searxng_candidates(cfg: &AssistantConfig) -> Vec<String> {
    if let Some(ref custom) = cfg.searxng_url {
        let trimmed = custom.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return vec![trimmed.to_string()];
        }
    }
    if let Ok(env_url) = std::env::var("SEARXNG_URL") {
        let trimmed = env_url.trim().trim_end_matches('/');
        if !trimmed.is_empty() {
            return vec![trimmed.to_string()];
        }
    }
    DEFAULT_SEARXNG_CANDIDATES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

async fn run_searxng_search(app: &AppHandle, http: &reqwest::Client, args: &Value) -> String {
    let query = args["query"].as_str().unwrap_or("").trim();
    if query.is_empty() {
        return json!({ "error": "Parameter 'query' cannot be empty." }).to_string();
    }

    let cfg = load_assistant_config(app).await;
    let candidates = resolve_searxng_candidates(&cfg);

    let mut params: Vec<(&str, String)> = vec![
        ("q", query.to_string()),
        ("format", "json".to_string()),
    ];
    if let Some(cat) = args["category"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        params.push(("categories", cat.to_string()));
    }
    if let Some(tr) = args["time_range"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        params.push(("time_range", tr.to_string()));
    }
    if let Some(lang) = args["language"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        params.push(("language", lang.to_string()));
    }

    let mut last_err = String::new();
    for base in &candidates {
        let endpoint = format!("{}/search", base.trim_end_matches('/'));
        let Ok(url) = reqwest::Url::parse_with_params(&endpoint, &params) else {
            last_err = format!("Invalid SearXNG endpoint URL: {endpoint}");
            continue;
        };

        match http
            .get(url)
            .header("Accept", "application/json")
            .timeout(Duration::from_secs(12))
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status == reqwest::StatusCode::FORBIDDEN {
                    return json!({
                        "error": format!(
                            "SearXNG at {base} returned HTTP 403 Forbidden. Enable `json` under `search.formats` in SearXNG's settings.yml and restart the container."
                        )
                    })
                    .to_string();
                }
                if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                    return json!({
                        "error": format!(
                            "SearXNG at {base} returned HTTP 429 Too Many Requests. Set `server.limiter: false` (or whitelist 127.0.0.1) in your local SearXNG configuration."
                        )
                    })
                    .to_string();
                }
                if !status.is_success() {
                    last_err = format!("SearXNG at {base} returned HTTP {status}");
                    continue;
                }

                let body_text = match resp.text().await {
                    Ok(t) => t,
                    Err(e) => {
                        last_err = format!("Failed reading SearXNG response from {base}: {e}");
                        continue;
                    }
                };

                let data: Value = match serde_json::from_str(&body_text) {
                    Ok(v) => v,
                    Err(_) => {
                        return json!({
                            "error": format!(
                                "SearXNG at {base} returned HTML instead of JSON. Add `json` under `search.formats` in SearXNG's settings.yml."
                            )
                        })
                        .to_string();
                    }
                };

                return format_searxng_payload(query, &data);
            }
            Err(e) => {
                last_err = format!("Could not connect to SearXNG at {base} ({e})");
            }
        }
    }

    json!({
        "error": format!(
            "{last_err}. Ensure your local SearXNG instance is running (e.g. Docker on port 8080) or set SEARXNG_URL."
        )
    })
    .to_string()
}

fn format_searxng_payload(query: &str, data: &Value) -> String {
    let answers: Vec<Value> = data["answers"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    if let Some(s) = item.as_str() {
                        Some(json!(s))
                    } else {
                        item["answer"].as_str().map(|ans| {
                            json!({
                                "answer": ans,
                                "url": item["url"].as_str().unwrap_or("")
                            })
                        })
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let infoboxes: Vec<Value> = data["infoboxes"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(2)
                .map(|ib| {
                    let attrs: Vec<Value> = ib["attributes"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .take(15)
                                .filter_map(|attr| {
                                    let label = attr["label"].as_str()?.trim();
                                    let value = attr["value"].as_str()?.trim();
                                    if label.is_empty() || value.is_empty() {
                                        None
                                    } else {
                                        Some(json!({ "label": label, "value": value }))
                                    }
                                })
                                .collect()
                        })
                        .unwrap_or_default();

                    json!({
                        "title": ib["infobox"].as_str().unwrap_or(""),
                        "summary": ib["content"].as_str().unwrap_or(""),
                        "attributes": attrs
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let results: Vec<Value> = data["results"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .take(8)
                .map(|r| {
                    let mut entry = json!({
                        "title": r["title"].as_str().unwrap_or(""),
                        "url": r["url"].as_str().unwrap_or(""),
                        "snippet": truncate_chars(r["content"].as_str().unwrap_or(""), 420),
                    });
                    if let Some(date) = r["publishedDate"]
                        .as_str()
                        .or_else(|| r["pubdate"].as_str())
                        .filter(|s| !s.trim().is_empty())
                    {
                        entry["published_date"] = json!(date);
                    }
                    if let Some(eng) = r["engine"].as_str().filter(|s| !s.is_empty()) {
                        entry["engine"] = json!(eng);
                    }
                    entry
                })
                .collect()
        })
        .unwrap_or_default();

    let suggestions: Vec<&str> = data["suggestions"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|s| s.as_str()).take(5).collect())
        .unwrap_or_default();

    json!({
        "query": query,
        "direct_answers": answers,
        "infoboxes": infoboxes,
        "results": results,
        "suggestions": suggestions
    })
    .to_string()
}

// ---------------- 4. WEBPAGE READER (`html2text`) ----------------

async fn run_read_webpage(http: &reqwest::Client, args: &Value) -> String {
    let url_str = args["url"].as_str().unwrap_or("").trim();
    let Ok(parsed_url) = reqwest::Url::parse(url_str) else {
        return json!({ "error": "Provide a valid http:// or https:// URL." }).to_string();
    };
    if !matches!(parsed_url.scheme(), "http" | "https") {
        return json!({ "error": "Only http:// and https:// URLs are supported." }).to_string();
    }

    let start_char = args["start_char"].as_u64().unwrap_or(0) as usize;

    let resp = match http
        .get(parsed_url)
        .header(
            "Accept",
            "text/html,application/xhtml+xml,text/plain,text/markdown,application/json;q=0.9",
        )
        .timeout(Duration::from_secs(12))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return json!({ "error": format!("Request failed: {e}") }).to_string(),
    };

    if !resp.status().is_success() {
        return json!({ "error": format!("Server returned HTTP {}", resp.status()) }).to_string();
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("text/html")
        .to_ascii_lowercase();

    if content_type.starts_with("image/")
        || content_type.starts_with("video/")
        || content_type.starts_with("audio/")
        || content_type.contains("application/octet-stream")
        || content_type.contains("application/zip")
        || content_type.contains("application/pdf")
    {
        return json!({
            "error": format!("Unsupported binary content-type '{content_type}'.")
        })
        .to_string();
    }

    let mut raw_bytes = Vec::with_capacity(64 * 1024);
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        match chunk_res {
            Ok(chunk) => {
                let remaining = MAX_WEBPAGE_BYTES.saturating_sub(raw_bytes.len());
                if chunk.len() >= remaining {
                    raw_bytes.extend_from_slice(&chunk[..remaining]);
                    break;
                }
                raw_bytes.extend_from_slice(&chunk);
            }
            Err(e) => {
                if raw_bytes.is_empty() {
                    return json!({ "error": format!("Failed reading response body: {e}") })
                        .to_string();
                }
                break;
            }
        }
    }

    let rendered = if content_type.contains("html") {
        html2text::from_read(&raw_bytes[..], 110)
            .unwrap_or_else(|_| String::from_utf8_lossy(&raw_bytes).into_owned())
    } else {
        String::from_utf8_lossy(&raw_bytes).into_owned()
    };

    let compact: String = rendered
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");

    let total_chars = compact.chars().count();
    if start_char >= total_chars {
        return json!({
            "url": url_str,
            "total_chars": total_chars,
            "start_char": start_char,
            "end_char": total_chars,
            "has_more": false,
            "content": ""
        })
        .to_string();
    }

    let chunk_len = DEFAULT_PAGE_CHUNK_CHARS.min(MAX_PAGE_CHUNK_CHARS);
    let slice: String = compact.chars().skip(start_char).take(chunk_len).collect();
    let end_char = start_char + slice.chars().count();

    json!({
        "url": url_str,
        "total_chars": total_chars,
        "start_char": start_char,
        "end_char": end_char,
        "has_more": end_char < total_chars,
        "next_start_char": if end_char < total_chars { Some(end_char) } else { None },
        "content": slice
    })
    .to_string()
}

// ---------------- 5. MATH EVALUATOR (`meval`), CLOCK & TIMERS ----------------

fn run_math(expression: &str) -> String {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return json!({ "error": "Expression is empty." }).to_string();
    }

    match meval::eval_str(trimmed) {
        Ok(value) if value.is_finite() => json!({
            "expression": trimmed,
            "result": value
        })
        .to_string(),
        Ok(_) => json!({
            "expression": trimmed,
            "error": "Result is non-finite (division by zero or overflow)."
        })
        .to_string(),
        Err(err) => json!({
            "expression": trimmed,
            "error": format!("Invalid math expression ({err}). Pass pure numeric syntax such as '(150 * 0.18) + 42' or 'sqrt(144)'.")
        })
        .to_string(),
    }
}

fn run_datetime() -> String {
    let local = Local::now();
    let utc = Utc::now();
    json!({
        "local_date": local.format("%A, %B %d, %Y").to_string(),
        "iso_date": local.format("%Y-%m-%d").to_string(),
        "weekday": local.format("%A").to_string(),
        "local_time_24h": local.format("%H:%M:%S").to_string(),
        "local_time_12h": local.format("%I:%M %p").to_string(),
        "timezone_offset": local.format("%:z").to_string(),
        "utc_iso": utc.to_rfc3339(),
        "unix_epoch_seconds": utc.timestamp()
    })
    .to_string()
}

fn run_set_timer(app: &AppHandle, args: &Value) -> String {
    let total_secs = args["duration_seconds"]
        .as_u64()
        .or_else(|| args["duration_seconds"].as_f64().map(|v| v.round() as u64))
        .unwrap_or(0);

    if total_secs == 0 || total_secs > MAX_TIMER_SECONDS {
        return json!({
            "error": format!("duration_seconds must be between 1 and {MAX_TIMER_SECONDS}.")
        })
        .to_string();
    }

    let label = args["label"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Timer")
        .to_string();

    let id = NEXT_TIMER_ID.fetch_add(1, Ordering::SeqCst);
    let handle = app.clone();
    let label_bg = label.clone();

    let _ = app.emit(
        "timer-updated",
        TimerUpdatePayload {
            id,
            label: label.clone(),
            remaining_secs: total_secs,
            done: false,
        },
    );

    tauri::async_runtime::spawn(async move {
        let mut rem = total_secs;
        while rem > 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
            rem -= 1;
            let _ = handle.emit(
                "timer-updated",
                TimerUpdatePayload {
                    id,
                    label: label_bg.clone(),
                    remaining_secs: rem,
                    done: rem == 0,
                },
            );
        }
    });

    json!({
        "status": "started",
        "timer_id": id,
        "label": label,
        "duration_seconds": total_secs
    })
    .to_string()
}

// ---------------- 6. GENERIC PERSISTENT LOCAL RECORDS ----------------

fn records_file_path(app: &AppHandle) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app data folder: {e}"))?;
    Ok(base.join("assistant_records.json"))
}

async fn load_records(app: &AppHandle) -> Result<(PathBuf, Vec<StoredRecord>), String> {
    let path = records_file_path(app)?;
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent).await;
    }
    let items: Vec<StoredRecord> = if let Ok(raw) = fs::read_to_string(&path).await {
        serde_json::from_str(&raw).unwrap_or_default()
    } else {
        Vec::new()
    };
    Ok((path, items))
}

async fn save_records_atomic(path: &PathBuf, records: &[StoredRecord]) -> Result<(), String> {
    let tmp = path.with_extension("json.tmp");
    let payload = serde_json::to_string_pretty(records).map_err(|e| e.to_string())?;
    fs::write(&tmp, payload).await.map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).await.map_err(|e| e.to_string())?;
    Ok(())
}

async fn run_manage_records(app: &AppHandle, args: &Value) -> String {
    let Ok((path, mut records)) = load_records(app).await else {
        return json!({ "error": "Failed accessing local records storage." }).to_string();
    };

    let action = args["action"].as_str().unwrap_or("list");
    let collection_filter = args["collection"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let target = args["target"].as_str().unwrap_or("").trim();
    let target_id = target.parse::<u64>().ok();
    let target_lower = target.to_lowercase();

    match action {
        "add" => {
            let collection = collection_filter.unwrap_or("general").to_lowercase();
            let mut next_id = records.iter().map(|r| r.id).max().unwrap_or(0) + 1;
            let timestamp = Local::now().format("%Y-%m-%d %H:%M").to_string();
            let mut added = Vec::new();

            if let Some(arr) = args["items"].as_array() {
                for entry in arr {
                    let content = entry["content"]
                        .as_str()
                        .or_else(|| entry.as_str())
                        .unwrap_or("")
                        .trim();
                    if content.is_empty() {
                        continue;
                    }
                    let category = entry["category"]
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from);

                    let rec = StoredRecord {
                        id: next_id,
                        collection: collection.clone(),
                        content: content.to_string(),
                        category,
                        completed: false,
                        updated_at: timestamp.clone(),
                    };
                    next_id += 1;
                    records.push(rec.clone());
                    added.push(rec);
                }
            } else if !target.is_empty() {
                let rec = StoredRecord {
                    id: next_id,
                    collection,
                    content: target.to_string(),
                    category: None,
                    completed: false,
                    updated_at: timestamp,
                };
                records.push(rec.clone());
                added.push(rec);
            }

            if added.is_empty() {
                return json!({ "error": "Provide non-empty `items` to add." }).to_string();
            }

            if let Err(e) = save_records_atomic(&path, &records).await {
                return json!({ "error": e }).to_string();
            }
            json!({ "status": "added", "added": added }).to_string()
        }
        "update" => {
            let new_completed = args["completed"].as_bool().unwrap_or(true);
            let timestamp = Local::now().format("%Y-%m-%d %H:%M").to_string();
            let mut updated = 0usize;

            for rec in &mut records {
                let col_ok = collection_filter
                    .map(|c| rec.collection.eq_ignore_ascii_case(c))
                    .unwrap_or(true);
                let target_ok = target_id == Some(rec.id)
                    || (!target_lower.is_empty()
                        && rec.content.to_lowercase().contains(&target_lower));

                if col_ok && target_ok {
                    rec.completed = new_completed;
                    rec.updated_at = timestamp.clone();
                    updated += 1;
                }
            }

            let _ = save_records_atomic(&path, &records).await;
            json!({ "status": "updated", "updated_count": updated }).to_string()
        }
        "delete" => {
            let before = records.len();
            records.retain(|rec| {
                let col_ok = collection_filter
                    .map(|c| rec.collection.eq_ignore_ascii_case(c))
                    .unwrap_or(true);
                let target_ok = target_id == Some(rec.id)
                    || (!target_lower.is_empty()
                        && rec.content.to_lowercase().contains(&target_lower));
                !(col_ok && target_ok)
            });
            let removed = before.saturating_sub(records.len());
            let _ = save_records_atomic(&path, &records).await;
            json!({ "status": "deleted", "removed_count": removed }).to_string()
        }
        _ => {
            let matched: Vec<&StoredRecord> = records
                .iter()
                .filter(|rec| {
                    let col_ok = collection_filter
                        .map(|c| rec.collection.eq_ignore_ascii_case(c))
                        .unwrap_or(true);
                    let target_ok = target_lower.is_empty()
                        || target_id == Some(rec.id)
                        || rec.content.to_lowercase().contains(&target_lower)
                        || rec
                            .category
                            .as_deref()
                            .map(|cat| cat.to_lowercase().contains(&target_lower))
                            .unwrap_or(false);
                    col_ok && target_ok
                })
                .collect();

            json!({
                "count": matched.len(),
                "records": matched
            })
            .to_string()
        }
    }
}

// ---------------- 7. WEATHER & LIVE CURRENCY EXCHANGE ----------------

async fn run_weather(http: &reqwest::Client, args: &Value) -> String {
    let location = args["location"].as_str().unwrap_or("").trim();
    if location.is_empty() {
        return json!({ "error": "Parameter 'location' is required." }).to_string();
    }
    let days = args["forecast_days"].as_u64().unwrap_or(3).clamp(1, 7);

    let Ok(geo_url) = reqwest::Url::parse_with_params(
        "https://geocoding-api.open-meteo.com/v1/search",
        &[
            ("name", location),
            ("count", "1"),
            ("language", "en"),
            ("format", "json"),
        ],
    ) else {
        return json!({ "error": "Failed building geocoding URL." }).to_string();
    };

    let Ok(geo_resp) = http.get(geo_url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Weather service unreachable." }).to_string();
    };
    let Ok(geo_json) = geo_resp.json::<Value>().await else {
        return json!({ "error": "Invalid geocoding response." }).to_string();
    };
    let Some(place) = geo_json["results"].as_array().and_then(|a| a.first()) else {
        return json!({ "error": format!("Location '{location}' not found.") }).to_string();
    };

    let lat = place["latitude"].as_f64().unwrap_or(0.0).to_string();
    let lon = place["longitude"].as_f64().unwrap_or(0.0).to_string();
    let days_str = days.to_string();

    let Ok(wx_url) = reqwest::Url::parse_with_params(
        "https://api.open-meteo.com/v1/forecast",
        &[
            ("latitude", lat.as_str()),
            ("longitude", lon.as_str()),
            (
                "current",
                "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            ),
            (
                "daily",
                "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            ),
            ("forecast_days", days_str.as_str()),
            ("timezone", "auto"),
        ],
    ) else {
        return json!({ "error": "Failed building forecast URL." }).to_string();
    };

    let Ok(wx_resp) = http.get(wx_url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Forecast endpoint unreachable." }).to_string();
    };
    let Ok(wx_json) = wx_resp.json::<Value>().await else {
        return json!({ "error": "Invalid forecast payload." }).to_string();
    };

    let cur = &wx_json["current"];
    let cur_code = cur["weather_code"].as_i64().unwrap_or(-1);

    let mut daily = Vec::new();
    if let Some(dates) = wx_json["daily"]["time"].as_array() {
        for (i, d) in dates.iter().enumerate() {
            let d_code = wx_json["daily"]["weather_code"][i].as_i64().unwrap_or(cur_code);
            daily.push(json!({
                "date": d.as_str().unwrap_or(""),
                "condition": wmo_weather_description(d_code),
                "max_celsius": wx_json["daily"]["temperature_2m_max"][i],
                "min_celsius": wx_json["daily"]["temperature_2m_min"][i],
                "precipitation_probability_percent": wx_json["daily"]["precipitation_probability_max"][i],
            }));
        }
    }

    json!({
        "resolved_location": {
            "name": place["name"],
            "admin1": place["admin1"],
            "country": place["country"]
        },
        "current": {
            "condition": wmo_weather_description(cur_code),
            "temperature_celsius": cur["temperature_2m"],
            "feels_like_celsius": cur["apparent_temperature"],
            "humidity_percent": cur["relative_humidity_2m"],
            "wind_kmh": cur["wind_speed_10m"]
        },
        "daily_forecast": daily
    })
    .to_string()
}

/// Standard WMO 4677 numeric weather code table returned by Open-Meteo.
fn wmo_weather_description(code: i64) -> &'static str {
    match code {
        0 => "Clear sky",
        1 => "Mainly clear",
        2 => "Partly cloudy",
        3 => "Overcast",
        45 | 48 => "Fog",
        51..=57 => "Drizzle",
        61..=67 => "Rain",
        71..=77 => "Snow",
        80..=82 => "Rain showers",
        85 | 86 => "Snow showers",
        95..=99 => "Thunderstorm",
        _ => "Variable",
    }
}

async fn run_currency(http: &reqwest::Client, args: &Value) -> String {
    let amount = args["amount"]
        .as_f64()
        .or_else(|| args["amount"].as_str().and_then(|s| s.parse().ok()))
        .unwrap_or(1.0);
    let from = args["from"].as_str().unwrap_or("").trim().to_ascii_uppercase();
    let to = args["to"].as_str().unwrap_or("").trim().to_ascii_uppercase();

    if from.len() != 3 || to.len() != 3 {
        return json!({
            "error": "Pass standard 3-letter ISO 4217 currency codes for `from` and `to` (e.g. 'USD', 'INR', 'EUR')."
        })
        .to_string();
    }

    if from == to {
        return json!({
            "amount": amount,
            "from": from,
            "to": to,
            "rate": 1.0,
            "converted": amount
        })
        .to_string();
    }

    let url = format!(
        "https://api.frankfurter.dev/v2/rate/{}/{}",
        from.to_ascii_lowercase(),
        to.to_ascii_lowercase()
    );

    let Ok(resp) = http.get(&url).timeout(Duration::from_secs(7)).send().await else {
        return json!({ "error": "Exchange rate service unreachable." }).to_string();
    };
    if !resp.status().is_success() {
        return json!({
            "error": format!("Unsupported ISO 4217 currency pair {from}/{to}.")
        })
        .to_string();
    }
    let Ok(data) = resp.json::<Value>().await else {
        return json!({ "error": "Invalid JSON from exchange rate service." }).to_string();
    };
    let Some(rate) = data["rate"].as_f64() else {
        return json!({ "error": "Rate missing in response." }).to_string();
    };

    json!({
        "amount": amount,
        "from": from,
        "to": to,
        "rate": rate,
        "converted": amount * rate,
        "date": data["date"]
    })
    .to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}
