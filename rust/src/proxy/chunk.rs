use regex::Regex;
use serde_json::Value;
use std::sync::LazyLock;

static PIVOT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\n\n(?:wait|actually|hold on|hmm|let me|let's|now|next|okay|alternatively|looking at|checking|so|however|but)\b").unwrap()
});
static SENTENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[.!?](?:\s+[A-Z0-9\x60"']|\n|$)"#).unwrap());
fn offset(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(i, _)| i)
}
fn outside(s: &str, i: usize) -> bool {
    s[..i].matches("\x60\x60\x60").count().is_multiple_of(2)
}
pub struct Chunker {
    min: usize,
    soft: usize,
    hard: usize,
    pub buf: String,
}
impl Chunker {
    pub fn new(cfg: &Value) -> Self {
        let size = |k: &str| cfg[k].as_u64().unwrap_or(1).clamp(1, 100_000_000) as usize;
        Self {
            min: size("chunk_min_chars"),
            soft: size("chunk_soft_chars"),
            hard: size("chunk_hard_chars"),
            buf: String::new(),
        }
    }
    fn boundary(&self, remaining: &str) -> Option<usize> {
        // A single upstream frame may contain many paragraphs. Never scan past the
        // hard limit when selecting an earlier sentence or paragraph boundary.
        let s = &remaining[..offset(remaining, self.hard)];
        let n = s.chars().count();
        if n < self.min.min(self.hard) {
            return None;
        }
        let min = offset(s, self.min);
        if let Some(m) = PIVOT
            .find_iter(s)
            .find(|m| m.start() >= min && outside(s, m.start()))
        {
            return Some(m.start() + 2);
        }
        if n >= self.soft {
            if let Some((i, _)) = s
                .rmatch_indices("\n\n")
                .find(|(i, _)| *i >= min && outside(s, *i))
            {
                return Some(i + 2);
            }
            if n >= self.soft * 115 / 100
                && let Some(i) = SENTENCE
                    .find_iter(s)
                    .map(|m| m.start() + 1)
                    .filter(|i| *i >= min && outside(s, *i))
                    .last()
            {
                return Some(i);
            }
        }
        if n >= self.hard {
            let end = s.len();
            let start = offset(s, self.hard / 2);
            for br in ["\n\n", "\n", " "] {
                if let Some(i) = s[start..end].rfind(br) {
                    return Some(start + i + br.len());
                }
            }
            return Some(end);
        }
        None
    }
    pub fn feed(&mut self, s: &str) -> Vec<String> {
        self.buf.push_str(s);
        let mut chunks = vec![];
        let mut rest = self.buf.as_str();
        while let Some(i) = self.boundary(rest) {
            let part = rest[..i].trim();
            if !part.is_empty() {
                chunks.push(part.to_owned())
            }
            rest = rest[i..].trim_start();
        }
        self.buf.drain(..self.buf.len() - rest.len());
        chunks
    }
    pub fn flush(&mut self) -> Vec<String> {
        let chunk = std::mem::take(&mut self.buf);
        let trimmed = chunk.trim();
        if trimmed.is_empty() {
            vec![]
        } else {
            vec![trimmed.to_owned()]
        }
    }
}
#[test]
fn boundaries() {
    let mut c = Chunker {
        min: 4,
        soft: 16,
        hard: 30,
        buf: String::new(),
    };
    assert_eq!(c.feed("一二三四\n\nWait, here"), ["一二三四"]);
    c.flush();
    assert!(c.feed("1234\x60\x60\x60\n\nActually this").is_empty());
    assert_eq!(c.feed("这段中文内容不会切断字符").len(), 1);
}

#[test]
fn batch_respects_character_limit() {
    let mut c = Chunker {
        min: 8,
        soft: 16,
        hard: 40,
        buf: String::new(),
    };
    let parts = c.feed(&"Wait, check configuration. ".repeat(50));
    assert!(parts.len() > 20);
    assert!(parts.iter().all(|p| p.chars().count() <= 40));
}
