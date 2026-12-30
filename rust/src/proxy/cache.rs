use anyhow::Result;
use cot_proxy_native::*;
use lru::LruCache;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value as Json, json};
use sha2::{Digest, Sha256};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

struct Entry {
    raw: String,
    sig: String,
}
type Entries = LruCache<String, Arc<Entry>>;
pub struct Cache {
    db: Connection,
    hashes: Entries,
    signatures: Entries,
    pub hits: u64,
    pub misses: u64,
}
fn hash(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}
fn normalized(text: &str) -> String {
    hash(&text.split_whitespace().collect::<Vec<_>>().join(" "))
}
impl Cache {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?
        }
        let db = Connection::open(path)?;
        db.execute_batch("PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS shadow_cot(summary_hash TEXT PRIMARY KEY, signature TEXT, raw_thinking TEXT NOT NULL, summary_text TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_shadow_sig ON shadow_cot(signature);")?;
        let max = NonZeroUsize::new(number("SHADOW_CACHE_MAX_ENTRIES", 4096usize))
            .unwrap_or(NonZeroUsize::MIN);
        let mut cache = Self {
            db,
            hashes: Entries::new(max),
            signatures: Entries::new(max),
            hits: 0,
            misses: 0,
        };
        let mut stmt=cache.db.prepare("SELECT summary_hash,coalesce(signature,''),raw_thinking FROM (SELECT * FROM shadow_cot ORDER BY created_at DESC LIMIT ?) ORDER BY created_at")?;
        let mut rows = stmt.query([max.get()])?;
        while let Some(row) = rows.next()? {
            let key: String = row.get(0)?;
            let entry = Arc::new(Entry {
                sig: row.get(1)?,
                raw: row.get(2)?,
            });
            if !entry.sig.is_empty() {
                cache.signatures.put(entry.sig.clone(), entry.clone());
            }
            if !key.starts_with("sigonly:") {
                cache.hashes.put(key, entry);
            }
        }
        drop(rows);
        drop(stmt);
        Ok(cache)
    }
    pub fn size(&self) -> usize {
        self.hashes.len().max(self.signatures.len())
    }
    pub fn store(&mut self, raw: &str, summary: &str, sig: &str) -> Result<()> {
        if raw.is_empty() || (summary.trim().is_empty() && sig.is_empty()) {
            return Ok(());
        }
        let entry = Arc::new(Entry {
            raw: raw.into(),
            sig: sig.into(),
        });
        let key = if summary.trim().is_empty() {
            format!("sigonly:{}", hash(sig))
        } else {
            let key = normalized(summary);
            self.hashes.put(key.clone(), entry.clone());
            key
        };
        if !sig.is_empty() {
            self.signatures.put(sig.to_string(), entry);
        }
        self.db.execute("INSERT OR REPLACE INTO shadow_cot(summary_hash,signature,raw_thinking,summary_text,created_at) VALUES(?,nullif(?,''),?,?,?)",
        params![key,sig,raw,summary,super::now()])?;
        Ok(())
    }
    fn lookup(&mut self, value: &str, sig: &str) -> Result<Option<Arc<Entry>>> {
        for (col, key, cache) in [
            ("signature", sig.to_owned(), &mut self.signatures),
            (
                "summary_hash",
                if value.trim().is_empty() {
                    String::new()
                } else {
                    normalized(value)
                },
                &mut self.hashes,
            ),
        ] {
            if key.is_empty() {
                continue;
            }
            if let Some(entry) = cache.get(&key) {
                return Ok(Some(entry.clone()));
            }
            let row=self.db.query_row(&format!("SELECT raw_thinking,coalesce(signature,'') FROM shadow_cot WHERE {col}=? ORDER BY created_at DESC LIMIT 1"),[&key],|r|Ok(Arc::new(Entry{raw:r.get(0)?,sig:r.get(1)?}))).optional()?;
            if let Some(entry) = row {
                cache.put(key, entry.clone());
                return Ok(Some(entry));
            }
        }
        Ok(None)
    }
    fn field(&mut self, v: &mut Json, k: &str, anthropic: bool) -> Result<()> {
        let sig = if anthropic { text(v, "signature") } else { "" };
        let val = text(v, k);
        if val.trim().is_empty() && sig.is_empty() {
            return Ok(());
        }
        if let Some(entry) = self.lookup(val, sig)? {
            if anthropic && sig.is_empty() && !entry.sig.is_empty() {
                v["signature"] = json!(entry.sig)
            }
            v[k] = json!(entry.raw);
            self.hits += 1;
        } else {
            self.misses += 1
        }
        Ok(())
    }
    pub fn restore(&mut self, body: &mut Json, anthropic: bool) -> Result<bool> {
        let before = self.hits;
        if let Some(messages) = body.get_mut("messages").and_then(Json::as_array_mut) {
            for msg in messages.iter_mut().filter(|m| m["role"] == "assistant") {
                if !anthropic {
                    for k in ["reasoning", "reasoning_content"] {
                        self.field(msg, k, false)?;
                    }
                    if let Some(details) = msg
                        .get_mut("reasoning_details")
                        .and_then(Json::as_array_mut)
                    {
                        for d in details {
                            self.field(d, "text", false)?;
                        }
                    }
                }
                if let Some(parts) = msg.get_mut("content").and_then(Json::as_array_mut) {
                    for part in parts {
                        if anthropic && part["type"] == "thinking" {
                            self.field(part, "thinking", true)?
                        } else if !anthropic
                            && matches!(text(part, "type"), "reasoning" | "thinking")
                        {
                            let k = if part["thinking"].is_string() {
                                "thinking"
                            } else {
                                "text"
                            };
                            self.field(part, k, false)?;
                        }
                    }
                }
            }
        }
        Ok(self.hits != before)
    }
}
