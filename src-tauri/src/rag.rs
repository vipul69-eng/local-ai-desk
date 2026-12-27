use chrono::Local;
use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tokio::fs;
use tokio::sync::RwLock;

const CHUNK_TARGET_CHARS: usize = 1_100;
const CHUNK_OVERLAP_CHARS: usize = 200;
const EMBED_BATCH_SIZE: usize = 8;
const MAX_DOCUMENT_BYTES: u64 = 60 * 1024 * 1024; // 60 MB safety cap per file
const BGE_QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct IndexedDocument {
    pub doc_id: String,
    pub file_name: String,
    pub sha256: String,
    pub page_count: usize,
    pub chunk_count: usize,
    pub total_chars: usize,
    pub added_at: String,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DocumentChunk {
    pub doc_id: String,
    pub file_name: String,
    pub chunk_index: usize,
    pub page_number: Option<usize>,
    pub content: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
struct StoredIndexMeta {
    embedding_dim: usize,
    documents: Vec<IndexedDocument>,
    chunks: Vec<DocumentChunk>,
}

#[derive(Clone, Debug, Default)]
pub struct ThreadRagIndex {
    pub embedding_dim: usize,
    pub documents: Vec<IndexedDocument>,
    pub chunks: Vec<DocumentChunk>,
    /// Flat row-major buffer of L2-normalized vectors: length == chunks.len() * embedding_dim
    pub vectors: Vec<f32>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RagProgressPayload {
    pub thread_id: String,
    pub file_name: String,
    pub stage: String, // "parsing" | "embedding" | "ready" | "error"
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub message: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RetrievedPassage {
    pub file_name: String,
    pub page_number: Option<usize>,
    pub chunk_index: usize,
    pub score: f32,
    pub content: String,
}

pub type RagCache = RwLock<HashMap<String, ThreadRagIndex>>;

// ---------------- 1. STORAGE PATHS & PERSISTENCE ----------------

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "default".into()
    } else {
        cleaned
    }
}

fn thread_rag_dir(app: &AppHandle, thread_id: &str) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| format!("Could not resolve app local data directory: {e}"))?;
    Ok(base.join("rag").join(sanitize_id(thread_id)))
}

async fn load_or_init_thread_index(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
) -> Result<ThreadRagIndex, String> {
    if let Some(existing) = cache.read().await.get(thread_id).cloned() {
        return Ok(existing);
    }

    let dir = thread_rag_dir(app, thread_id)?;
    let meta_path = dir.join("index.json");
    let vec_path = dir.join("vectors.f32");

    if !fs::try_exists(&meta_path).await.unwrap_or(false) {
        return Ok(ThreadRagIndex::default());
    }

    let meta_raw = fs::read_to_string(&meta_path)
        .await
        .map_err(|e| format!("Failed reading RAG metadata: {e}"))?;
    let meta: StoredIndexMeta = serde_json::from_str(&meta_raw)
        .map_err(|e| format!("Corrupted RAG metadata JSON: {e}"))?;

    let vec_bytes = fs::read(&vec_path).await.unwrap_or_default();
    let mut vectors = Vec::with_capacity(vec_bytes.len() / 4);
    for chunk in vec_bytes.chunks_exact(4) {
        vectors.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let expected_floats = meta.chunks.len().saturating_mul(meta.embedding_dim);
    if meta.embedding_dim == 0 || vectors.len() != expected_floats {
        return Ok(ThreadRagIndex::default());
    }

    let loaded = ThreadRagIndex {
        embedding_dim: meta.embedding_dim,
        documents: meta.documents,
        chunks: meta.chunks,
        vectors,
    };

    cache
        .write()
        .await
        .insert(thread_id.to_string(), loaded.clone());
    Ok(loaded)
}

async fn persist_thread_index(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    index: &ThreadRagIndex,
) -> Result<(), String> {
    let dir = thread_rag_dir(app, thread_id)?;
    if index.documents.is_empty() {
        cache.write().await.remove(thread_id);
        let _ = fs::remove_dir_all(&dir).await;
        return Ok(());
    }

    fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Failed creating RAG directory: {e}"))?;

    let meta = StoredIndexMeta {
        embedding_dim: index.embedding_dim,
        documents: index.documents.clone(),
        chunks: index.chunks.clone(),
    };
    let meta_json = serde_json::to_string(&meta).map_err(|e| e.to_string())?;

    let mut raw_vec = Vec::with_capacity(index.vectors.len() * 4);
    for &v in &index.vectors {
        raw_vec.extend_from_slice(&v.to_le_bytes());
    }

    let meta_tmp = dir.join("index.json.tmp");
    let vec_tmp = dir.join("vectors.f32.tmp");
    fs::write(&meta_tmp, meta_json)
        .await
        .map_err(|e| format!("Failed writing RAG metadata: {e}"))?;
    fs::write(&vec_tmp, raw_vec)
        .await
        .map_err(|e| format!("Failed writing RAG vectors: {e}"))?;

    fs::rename(&meta_tmp, dir.join("index.json"))
        .await
        .map_err(|e| e.to_string())?;
    fs::rename(&vec_tmp, dir.join("vectors.f32"))
        .await
        .map_err(|e| e.to_string())?;

    cache
        .write()
        .await
        .insert(thread_id.to_string(), index.clone());
    Ok(())
}

pub async fn list_documents(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
) -> Result<Vec<IndexedDocument>, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    Ok(idx.documents)
}

pub async fn remove_document(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    doc_id_or_name: &str,
) -> Result<Vec<IndexedDocument>, String> {
    let mut idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = doc_id_or_name.trim();

    let Some(target_doc) = idx
        .documents
        .iter()
        .find(|d| d.doc_id == needle || d.file_name.eq_ignore_ascii_case(needle))
        .cloned()
    else {
        return Ok(idx.documents);
    };

    let dim = idx.embedding_dim;
    let mut kept_chunks = Vec::with_capacity(idx.chunks.len());
    let mut kept_vectors = Vec::with_capacity(idx.vectors.len());

    for (i, ch) in idx.chunks.into_iter().enumerate() {
        if ch.doc_id != target_doc.doc_id {
            if dim > 0 {
                let start = i * dim;
                let end = start + dim;
                if end <= idx.vectors.len() {
                    kept_vectors.extend_from_slice(&idx.vectors[start..end]);
                }
            }
            kept_chunks.push(ch);
        }
    }

    idx.documents.retain(|d| d.doc_id != target_doc.doc_id);
    idx.chunks = kept_chunks;
    idx.vectors = kept_vectors;
    if idx.chunks.is_empty() {
        idx.embedding_dim = 0;
    }

    persist_thread_index(app, cache, thread_id, &idx).await?;
    Ok(idx.documents)
}

pub async fn delete_thread_index(app: &AppHandle, cache: &RagCache, thread_id: &str) {
    cache.write().await.remove(thread_id);
    if let Ok(dir) = thread_rag_dir(app, thread_id) {
        let _ = fs::remove_dir_all(dir).await;
    }
}

// ---------------- 2. PURE-RUST MULTI-FORMAT DOCUMENT PARSING ----------------

pub fn expand_user_path(raw_path: &str) -> PathBuf {
    let trimmed = raw_path.trim().trim_matches('"').trim_matches('\'');
    if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(trimmed)
}

pub async fn ingest_file_from_path(
    app: &AppHandle,
    http: &reqwest::Client,
    cache: &RagCache,
    embed_port: u16,
    thread_id: &str,
    raw_path: &str,
) -> Result<IndexedDocument, String> {
    let path = expand_user_path(raw_path);
    let meta = fs::metadata(&path)
        .await
        .map_err(|e| format!("Cannot access '{}': {e}", path.display()))?;

    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file.", path.display()));
    }
    if meta.len() > MAX_DOCUMENT_BYTES {
        return Err(format!(
            "File is too large ({:.1} MB). Maximum supported size is 60 MB.",
            meta.len() as f64 / (1024.0 * 1024.0)
        ));
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("document")
        .to_string();
    let bytes = fs::read(&path)
        .await
        .map_err(|e| format!("Failed reading '{}': {e}", file_name))?;

    ingest_bytes(app, http, cache, embed_port, thread_id, &file_name, bytes).await
}

pub async fn ingest_bytes(
    app: &AppHandle,
    http: &reqwest::Client,
    cache: &RagCache,
    embed_port: u16,
    thread_id: &str,
    file_name: &str,
    bytes: Vec<u8>,
) -> Result<IndexedDocument, String> {
    if bytes.is_empty() {
        return Err(format!("'{file_name}' is empty."));
    }
    if bytes.len() as u64 > MAX_DOCUMENT_BYTES {
        return Err(format!("'{file_name}' exceeds the 60 MB size limit."));
    }

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha256 = format!("{:x}", hasher.finalize());

    let mut idx = load_or_init_thread_index(app, cache, thread_id).await?;
    if let Some(existing) = idx.documents.iter().find(|d| d.sha256 == sha256).cloned() {
        return Ok(existing);
    }

    emit_progress(app, thread_id, file_name, "parsing", 0, 0, None);

    let name_owned = file_name.to_string();
    let pages = tokio::task::spawn_blocking(move || extract_document_pages(&name_owned, &bytes))
        .await
        .map_err(|e| format!("Document parser task failed: {e}"))??;

    let total_chars: usize = pages.iter().map(|(_, t)| t.chars().count()).sum();
    if total_chars == 0 {
        let err = format!(
            "No readable text found in '{file_name}'. (Scanned image-only PDFs require OCR first.)"
        );
        emit_progress(app, thread_id, file_name, "error", 0, 0, Some(err.clone()));
        return Err(err);
    }

    let doc_id = format!("doc_{}", &sha256[..12]);
    let raw_chunks = build_overlapping_chunks(&doc_id, file_name, &pages);
    if raw_chunks.is_empty() {
        return Err(format!("Could not segment text from '{file_name}'."));
    }

    let total_chunks = raw_chunks.len();
    emit_progress(app, thread_id, file_name, "embedding", 0, total_chunks, None);

    let mut all_vectors: Vec<f32> = Vec::new();
    let mut detected_dim = idx.embedding_dim;

    for (batch_start, batch) in raw_chunks.chunks(EMBED_BATCH_SIZE).enumerate() {
        let inputs: Vec<String> = batch
            .iter()
            .map(|c| match c.page_number {
                Some(p) => format!("[File: {} | Page {}]\n{}", c.file_name, p, c.content),
                None => format!("[File: {}]\n{}", c.file_name, c.content),
            })
            .collect();

        let batch_vecs = embed_texts_local(http, embed_port, &inputs).await.map_err(|e| {
            emit_progress(
                app,
                thread_id,
                file_name,
                "error",
                0,
                total_chunks,
                Some(e.clone()),
            );
            e
        })?;

        for vec in batch_vecs {
            if detected_dim == 0 {
                detected_dim = vec.len();
            } else if vec.len() != detected_dim {
                return Err(format!(
                    "Embedding dimension mismatch: expected {detected_dim}, got {}",
                    vec.len()
                ));
            }
            all_vectors.extend_from_slice(&vec);
        }

        let done_count = ((batch_start + 1) * EMBED_BATCH_SIZE).min(total_chunks);
        emit_progress(
            app,
            thread_id,
            file_name,
            "embedding",
            done_count,
            total_chunks,
            None,
        );
    }

    let doc_record = IndexedDocument {
        doc_id: doc_id.clone(),
        file_name: file_name.to_string(),
        sha256,
        page_count: pages.len(),
        chunk_count: total_chunks,
        total_chars,
        added_at: Local::now().format("%Y-%m-%d %H:%M").to_string(),
    };

    // Replace older version if a different file had the exact same filename in this thread
    if idx
        .documents
        .iter()
        .any(|d| d.file_name.eq_ignore_ascii_case(file_name))
    {
        idx = {
            let _ = remove_document(app, cache, thread_id, file_name).await?;
            load_or_init_thread_index(app, cache, thread_id).await?
        };
    }

    idx.embedding_dim = detected_dim;
    idx.documents.push(doc_record.clone());
    idx.chunks.extend(raw_chunks);
    idx.vectors.extend(all_vectors);

    persist_thread_index(app, cache, thread_id, &idx).await?;
    emit_progress(
        app,
        thread_id,
        file_name,
        "ready",
        total_chunks,
        total_chunks,
        None,
    );

    Ok(doc_record)
}

fn emit_progress(
    app: &AppHandle,
    thread_id: &str,
    file_name: &str,
    stage: &str,
    completed_chunks: usize,
    total_chunks: usize,
    message: Option<String>,
) {
    let _ = app.emit(
        "rag-index-progress",
        RagProgressPayload {
            thread_id: thread_id.to_string(),
            file_name: file_name.to_string(),
            stage: stage.to_string(),
            completed_chunks,
            total_chunks,
            message,
        },
    );
}

fn extract_document_pages(
    file_name: &str,
    bytes: &[u8],
) -> Result<Vec<(Option<usize>, String)>, String> {
    let ext = Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "pdf" => extract_pdf_pages(bytes),
        "docx" => {
            let text = extract_docx_text(bytes)?;
            Ok(vec![(None, normalize_whitespace(&text))])
        }
        "html" | "htm" => {
            let rendered = html2text::from_read(bytes, 110)
                .unwrap_or_else(|_| String::from_utf8_lossy(bytes).into_owned());
            Ok(vec![(None, normalize_whitespace(&rendered))])
        }
        "txt" | "md" | "markdown" | "csv" | "tsv" | "json" | "yaml" | "yml" | "toml" | "xml"
        | "log" | "ini" | "env" | "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "c" | "cpp"
        | "h" | "hpp" | "java" | "go" | "rb" | "php" | "sql" | "sh" | "css" => {
            let text = String::from_utf8_lossy(bytes).into_owned();
            Ok(vec![(None, normalize_whitespace(&text))])
        }
        _ => {
            // Heuristic fallback: allow clean UTF-8 text files even with uncommon extensions
            match std::str::from_utf8(bytes) {
                Ok(valid_utf8) => Ok(vec![(None, normalize_whitespace(valid_utf8))]),
                Err(_) => Err(format!(
                    "Unsupported binary document format '.{ext}'. Supported formats: PDF, DOCX, HTML, MD, CSV, JSON, TXT, and source code files."
                )),
            }
        }
    }
}

fn extract_pdf_pages(bytes: &[u8]) -> Result<Vec<(Option<usize>, String)>, String> {
    match pdf_extract::extract_text_from_mem_by_pages(bytes) {
        Ok(raw_pages) => {
            let mut out = Vec::with_capacity(raw_pages.len());
            for (idx, page_text) in raw_pages.into_iter().enumerate() {
                let cleaned = normalize_whitespace(&page_text);
                if !cleaned.is_empty() {
                    out.push((Some(idx + 1), cleaned));
                }
            }
            Ok(out)
        }
        Err(_) => {
            let whole = pdf_extract::extract_text_from_mem(bytes)
                .map_err(|e| format!("Failed parsing PDF file: {e}"))?;
            let cleaned = normalize_whitespace(&whole);
            if cleaned.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![(Some(1), cleaned)])
            }
        }
    }
}

fn extract_docx_text(bytes: &[u8]) -> Result<String, String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|e| format!("Invalid DOCX archive: {e}"))?;

    let mut xml = String::new();
    {
        let mut doc_xml = archive
            .by_name("word/document.xml")
            .map_err(|_| "DOCX is missing word/document.xml".to_string())?;
        doc_xml
            .read_to_string(&mut xml)
            .map_err(|e| format!("Failed reading DOCX XML stream: {e}"))?;
    }

    let mut reader = Reader::from_reader(Cursor::new(xml.as_bytes()));
    let mut buf = Vec::with_capacity(2048);
    let mut out = String::with_capacity(xml.len() / 3);
    let mut in_table_row = false;

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => match e.local_name().as_ref() {
                b"tr" => in_table_row = true,
                b"tab" => out.push('\t'),
                b"br" | b"cr" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Empty(ref e)) => match e.local_name().as_ref() {
                b"tab" => out.push('\t'),
                b"br" | b"cr" | b"p" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Text(e)) => {
                if let Ok(t) = e.decode() {
                    out.push_str(&t);
                }
            }
            Ok(Event::CData(e)) => {
                if let Ok(t) = e.decode() {
                    out.push_str(&t);
                }
            }
            Ok(Event::GeneralRef(e)) => {
                if let Ok(Some(ch)) = e.resolve_char_ref() {
                    out.push(ch);
                } else if let Ok(name) = e.decode() {
                    match name.as_ref() {
                        "amp" => out.push('&'),
                        "lt" => out.push('<'),
                        "gt" => out.push('>'),
                        "quot" => out.push('"'),
                        "apos" => out.push('\''),
                        _ => {}
                    }
                }
            }
            Ok(Event::End(ref e)) => match e.local_name().as_ref() {
                b"tc" => out.push_str(" | "),
                b"tr" => {
                    in_table_row = false;
                    out.push('\n');
                }
                b"p" => {
                    if in_table_row {
                        out.push(' ');
                    } else {
                        out.push('\n');
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("Failed parsing DOCX XML: {e}")),
            _ => {}
        }
    }

    Ok(out)
}

fn normalize_whitespace(raw: &str) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = false;

    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            if !prev_blank && !lines.is_empty() {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(trimmed.to_string());
            prev_blank = false;
        }
    }

    lines.join("\n").trim().to_string()
}

// ---------------- 3. STRUCTURE-AWARE OVERLAPPING CHUNKER ----------------

fn build_overlapping_chunks(
    doc_id: &str,
    file_name: &str,
    pages: &[(Option<usize>, String)],
) -> Vec<DocumentChunk> {
    let mut chunks = Vec::new();
    let mut chunk_index = 0usize;

    for (page_num, text) in pages {
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            continue;
        }

        let mut start = 0usize;
        while start < chars.len() {
            let max_end = (start + CHUNK_TARGET_CHARS).min(chars.len());
            let end = if max_end == chars.len() {
                max_end
            } else {
                find_natural_break(&chars, start, max_end)
            };

            let slice: String = chars[start..end].iter().collect();
            let cleaned = slice.trim().to_string();
            if !cleaned.is_empty() {
                chunks.push(DocumentChunk {
                    doc_id: doc_id.to_string(),
                    file_name: file_name.to_string(),
                    chunk_index,
                    page_number: *page_num,
                    content: cleaned,
                });
                chunk_index += 1;
            }

            if end >= chars.len() {
                break;
            }

            let next_start = end.saturating_sub(CHUNK_OVERLAP_CHARS);
            start = if next_start <= start {
                end
            } else {
                align_forward_word_boundary(&chars, next_start, end)
            };
        }
    }

    chunks
}

fn find_natural_break(chars: &[char], start: usize, max_end: usize) -> usize {
    let min_break = start + (CHUNK_TARGET_CHARS / 2);
    if max_end <= min_break {
        return max_end;
    }

    // 1. Prefer paragraph break (\n\n)
    for i in (min_break..max_end).rev() {
        if chars[i] == '\n' && i > start && chars[i - 1] == '\n' {
            return i + 1;
        }
    }
    // 2. Prefer single line break (\n)
    for i in (min_break..max_end).rev() {
        if chars[i] == '\n' {
            return i + 1;
        }
    }
    // 3. Prefer sentence boundary (. ? ! followed by space)
    for i in (min_break..max_end).rev() {
        if chars[i].is_whitespace() && i > start && matches!(chars[i - 1], '.' | '?' | '!') {
            return i + 1;
        }
    }
    // 4. Fallback to whitespace boundary
    for i in (min_break..max_end).rev() {
        if chars[i].is_whitespace() {
            return i + 1;
        }
    }

    max_end
}

fn align_forward_word_boundary(chars: &[char], pos: usize, limit: usize) -> usize {
    let mut idx = pos;
    while idx < limit && !chars[idx].is_whitespace() {
        idx += 1;
    }
    while idx < limit && chars[idx].is_whitespace() {
        idx += 1;
    }
    if idx >= limit {
        pos
    } else {
        idx
    }
}

// ---------------- 4. LOCAL LLAMA-SERVER EMBEDDING CLIENT ----------------

async fn embed_texts_local(
    http: &reqwest::Client,
    embed_port: u16,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    let url = format!("http://127.0.0.1:{embed_port}/v1/embeddings");
    let body = json!({
        "input": texts,
        "encoding_format": "float"
    });

    let resp = http
        .post(&url)
        .json(&body)
        .timeout(Duration::from_secs(45))
        .send()
        .await
        .map_err(|e| format!("Local embedding engine request failed: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Local embedding engine returned HTTP {status}: {err_body}"
        ));
    }

    let parsed: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid JSON from local embedding engine: {e}"))?;

    let arr = parsed["data"]
        .as_array()
        .ok_or_else(|| "Missing `data` array in embedding response.".to_string())?;

    let mut ordered: Vec<(usize, Vec<f32>)> = Vec::with_capacity(arr.len());
    for (fallback_idx, item) in arr.iter().enumerate() {
        let idx = item["index"].as_u64().unwrap_or(fallback_idx as u64) as usize;
        let raw_floats = item["embedding"]
            .as_array()
            .ok_or_else(|| "Missing `embedding` float array.".to_string())?;

        let mut vec: Vec<f32> = Vec::with_capacity(raw_floats.len());
        for v in raw_floats {
            vec.push(v.as_f64().unwrap_or(0.0) as f32);
        }
        l2_normalize(&mut vec);
        ordered.push((idx, vec));
    }

    ordered.sort_by_key(|(idx, _)| *idx);
    Ok(ordered.into_iter().map(|(_, v)| v).collect())
}

fn l2_normalize(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|&x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

// ---------------- 5. HYBRID SEMANTIC + LEXICAL RAG RETRIEVAL ----------------

pub async fn search_thread_documents(
    app: &AppHandle,
    http: &reqwest::Client,
    cache: &RagCache,
    embed_port: u16,
    thread_id: &str,
    query: &str,
    file_filter: Option<&str>,
    top_k: usize,
) -> Result<Vec<RetrievedPassage>, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    if idx.chunks.is_empty() || idx.embedding_dim == 0 {
        return Ok(Vec::new());
    }

    let trimmed_q = query.trim();
    if trimmed_q.is_empty() {
        return Ok(Vec::new());
    }

    let prefixed_query = format!("{BGE_QUERY_PREFIX}{trimmed_q}");
    let q_vecs = embed_texts_local(http, embed_port, &[prefixed_query]).await?;
    let Some(q_vec) = q_vecs.first() else {
        return Ok(Vec::new());
    };

    if q_vec.len() != idx.embedding_dim {
        return Err("Query vector dimension did not match stored thread index.".into());
    }

    let query_terms = tokenize_terms(trimmed_q);
    let lower_phrase = trimmed_q.to_lowercase();
    let dim = idx.embedding_dim;

    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(idx.chunks.len());

    for (i, chunk) in idx.chunks.iter().enumerate() {
        if let Some(filter) = file_filter.map(str::trim).filter(|s| !s.is_empty()) {
            let filter_low = filter.to_lowercase();
            if !chunk.file_name.to_lowercase().contains(&filter_low) && chunk.doc_id != filter {
                continue;
            }
        }

        let start = i * dim;
        let end = start + dim;
        if end > idx.vectors.len() {
            break;
        }

        let dense_sim = dot_product(q_vec, &idx.vectors[start..end]);
        let lexical_sim = compute_lexical_score(&chunk.content, &query_terms, &lower_phrase);
        let hybrid_score = 0.78 * dense_sim + 0.22 * lexical_sim;

        scored.push((hybrid_score, i));
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let k = top_k.clamp(1, 12);
    let mut results = Vec::with_capacity(k);
    for (score, chunk_pos) in scored.into_iter().take(k) {
        let ch = &idx.chunks[chunk_pos];
        results.push(RetrievedPassage {
            file_name: ch.file_name.clone(),
            page_number: ch.page_number,
            chunk_index: ch.chunk_index,
            score,
            content: ch.content.clone(),
        });
    }

    Ok(results)
}

pub async fn read_sequential_chunks(
    app: &AppHandle,
    cache: &RagCache,
    thread_id: &str,
    file_name: &str,
    start_chunk: usize,
    count: usize,
) -> Result<Value, String> {
    let idx = load_or_init_thread_index(app, cache, thread_id).await?;
    let needle = file_name.trim().to_lowercase();

    let matching: Vec<&DocumentChunk> = idx
        .chunks
        .iter()
        .filter(|c| {
            needle.is_empty()
                || c.file_name.to_lowercase().contains(&needle)
                || c.doc_id.eq_ignore_ascii_case(&needle)
        })
        .collect();

    if matching.is_empty() {
        return Ok(json!({
            "error": format!("No indexed document matching '{file_name}' in this chat.")
        }));
    }

    let capped_count = count.clamp(1, 6);
    let total_in_doc = matching.len();
    let selected: Vec<Value> = matching
        .into_iter()
        .filter(|c| c.chunk_index >= start_chunk)
        .take(capped_count)
        .map(|c| {
            json!({
                "file_name": c.file_name,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "content": c.content
            })
        })
        .collect();

    Ok(json!({
        "total_chunks_in_document": total_in_doc,
        "returned_chunks": selected
    }))
}

fn tokenize_terms(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|t| t.len() >= 2 && seen.insert(t.clone()))
        .collect()
}

fn compute_lexical_score(content: &str, query_terms: &[String], lower_phrase: &str) -> f32 {
    if query_terms.is_empty() {
        return 0.0;
    }
    let lower = content.to_lowercase();
    let matched = query_terms
        .iter()
        .filter(|term| lower.contains(term.as_str()))
        .count();

    let coverage = matched as f32 / query_terms.len() as f32;
    let phrase_bonus = if lower_phrase.len() >= 5 && lower.contains(lower_phrase) {
        0.25
    } else {
        0.0
    };
    (coverage + phrase_bonus).min(1.0)
}
