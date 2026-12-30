use super::{chunk::Chunker, summary::Context, *};
use tokio::{
    sync::mpsc::{self, Sender, UnboundedReceiver, UnboundedSender},
    task::JoinHandle,
    time::{self, Instant as Clock},
};
type Output = Sender<std::io::Result<Bytes>>;

pub struct Event {
    pub data: String,
    kind: String,
    raw: Bytes,
}
pub struct Events {
    response: reqwest::Response,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}
impl Events {
    pub fn new(response: reqwest::Response) -> Self {
        Self {
            response,
            buf: vec![],
            pos: 0,
            eof: false,
        }
    }
    // Keep incomplete UTF-8 and partial CRLF delimiters across reads and timer ticks.
    pub async fn next(&mut self) -> Result<Option<Event>> {
        loop {
            let mut end = None;
            while self.pos < self.buf.len() {
                let i = self.pos;
                self.pos += 1;
                if self.buf[i] == b'\n' {
                    let prev = if i > 0 && self.buf[i - 1] == b'\r' {
                        i - 1
                    } else {
                        i
                    };
                    if prev == 0 || self.buf[prev - 1] == b'\n' {
                        end = Some(i + 1);
                        break;
                    }
                }
            }
            if end.is_some() || self.eof {
                let n = end.unwrap_or(self.buf.len());
                if n == 0 {
                    return Ok(None);
                }
                let bytes: Vec<u8> = self.buf.drain(..n).collect();
                self.pos = 0;
                let mut lines = vec![];
                let mut kind = String::new();
                let raw = String::from_utf8_lossy(&bytes);
                for line in raw.lines() {
                    if let Some(v) = line.strip_prefix("data:") {
                        lines.push(v.strip_prefix(' ').unwrap_or(v))
                    }
                    if let Some(v) = line.strip_prefix("event:") {
                        kind = v.trim().into()
                    }
                }
                return Ok(Some(Event {
                    data: lines.join("\n").trim().to_owned(),
                    kind,
                    raw: bytes.into(),
                }));
            }
            match self.response.chunk().await? {
                Some(b) => self.buf.extend_from_slice(&b),
                None => self.eof = true,
            }
        }
    }
}
fn encode(kind: &str, v: &V) -> Bytes {
    if kind.is_empty() {
        format!("data: {v}\n\n").into()
    } else {
        format!("event: {kind}\ndata: {v}\n\n").into()
    }
}
enum Item {
    Piece(String),
    Record(V),
}
struct Pipe {
    worker: JoinHandle<()>,
    chunks: Option<UnboundedSender<Vec<String>>>,
    updates: UnboundedReceiver<Item>,
    chunker: Chunker,
    raw: String,
    emitted: String,
    signature: String,
    post: Vec<Bytes>,
    records: Vec<V>,
    first: Option<f64>,
    start: Instant,
    idle: Clock,
    merges: usize,
}
impl Drop for Pipe {
    fn drop(&mut self) {
        self.worker.abort()
    }
}
impl Pipe {
    fn new(mut ctx: Context) -> Self {
        let chunker = Chunker::new(&ctx.cfg);
        let (chunks, mut pending) = mpsc::unbounded_channel::<Vec<String>>();
        let (out, updates) = mpsc::unbounded_channel();
        let worker = tokio::spawn(async move {
            let mut index = 0;
            let mut started = false;
            while let Some(mut batch) = pending.recv().await {
                while let Ok(mut more) = pending.try_recv() {
                    batch.append(&mut more)
                }
                let count = batch.len();
                let chunk = batch.join("\n\n");
                let skip = started || !pending.is_closed() || chunk.chars().count() < 80;
                let mut line = String::new();
                let t = Instant::now();
                let result = ctx
                    .summarize(&chunk, skip, |piece| {
                        if piece.is_empty() {
                            return;
                        }
                        if started && line.is_empty() {
                            let _ = out.send(Item::Piece("\n\n".into()));
                        }
                        started = true;
                        line.push_str(piece);
                        let _ = out.send(Item::Piece(piece.to_owned()));
                    })
                    .await;
                if let Err(e) = result {
                    ctx.app.error(format!("摘要失败  {e}"))
                }
                let rec = json!({"index":index,"raw_chunk":chunk,"merged_count":count,"emitted_summary":(!line.is_empty()).then_some(line),"latency_ms":ms(t)});
                if out.send(Item::Record(rec)).is_err() {
                    break;
                }
                index += 1;
            }
        });
        Self {
            worker,
            chunks: Some(chunks),
            updates,
            chunker,
            raw: String::new(),
            emitted: String::new(),
            signature: String::new(),
            post: vec![],
            records: vec![],
            first: None,
            start: Instant::now(),
            idle: Clock::now(),
            merges: 0,
        }
    }
    fn queue(&self, parts: Vec<String>) {
        if !parts.is_empty()
            && let Some(sender) = &self.chunks
        {
            let _ = sender.send(parts);
        }
    }
    fn feed(&mut self, delta: &str) {
        self.raw.push_str(delta);
        self.idle = Clock::now() + seconds(number("CHUNK_IDLE_FLUSH_SEC", 2.));
        let parts = self.chunker.feed(delta);
        self.queue(parts);
    }
    fn flush(&mut self) {
        let parts = self.chunker.flush();
        self.queue(parts)
    }
}
struct Pump {
    ctx: Context,
    tx: Output,
    pipe: Option<Pipe>,
    anthropic: bool,
    index: u64,
    field: &'static str,
    model: String,
    id: String,
    created: i64,
    role: bool,
}
impl Pump {
    async fn send(&self, bytes: Bytes) -> Result<()> {
        self.tx.send(Ok(bytes)).await?;
        Ok(())
    }
    async fn update(&mut self, item: Item) -> Result<()> {
        let p = self.pipe.as_mut().unwrap();
        let piece = match item {
            Item::Record(rec) => {
                p.merges += rec["merged_count"].as_u64().unwrap_or(1) as usize - 1;
                p.records.push(rec);
                return Ok(());
            }
            Item::Piece(piece) => piece,
        };
        let bytes = if self.anthropic {
            encode(
                "content_block_delta",
                &json!({"type":"content_block_delta","index":self.index,"delta":{"type":"thinking_delta","thinking":piece}}),
            )
        } else {
            let mut delta = json!({(self.field):piece});
            if !self.role {
                delta["role"] = json!("assistant");
                self.role = true
            }
            encode(
                "",
                &json!({"id":self.id,"object":"chat.completion.chunk","model":self.model,"created":self.created,"choices":[{"index":0,"delta":delta,"finish_reason":null}]}),
            )
        };
        self.tx.send(Ok(bytes)).await?;
        p.first.get_or_insert_with(|| ms(p.start));
        p.emitted.push_str(&piece);
        Ok(())
    }
    async fn finish(&mut self) -> Result<()> {
        let Some(p) = self.pipe.as_mut() else {
            return Ok(());
        };
        p.flush();
        p.chunks.take();
        let deadline = Clock::now()
            + seconds(
                self.ctx.cfg["final_flush_timeout_sec"]
                    .as_f64()
                    .unwrap_or(0.8),
            );
        while let Ok(Some(item)) =
            time::timeout_at(deadline, self.pipe.as_mut().unwrap().updates.recv()).await
        {
            self.update(item).await?;
        }
        let p = self.pipe.as_ref().unwrap();
        if !p.emitted.is_empty() && !p.emitted.ends_with("\n\n") {
            self.update(Item::Piece("\n\n".into())).await?
        }
        let mut p = self.pipe.take().unwrap();
        let n = p
            .records
            .iter()
            .filter(|v| v["emitted_summary"].is_string())
            .count();
        let trace = json!({"timestamp":Utc::now().to_rfc3339(),"protocol":if self.anthropic{"anthropic"}else{"openai"},"model":self.model,
            "user_intent":self.ctx.user,"raw_thinking":p.raw,"emitted_summary":p.emitted,"raw_chars":p.raw.chars().count(),"summary_chars":p.emitted.chars().count(),
            "chunks_summarized":n,"chunks_skipped":p.records.len()-n,"coalesced_merges":p.merges,"first_summary_latency_ms":p.first,"chunks":p.records});
        self.ctx.app.record(trace, &p.signature);
        for post in p.post.drain(..) {
            self.send(post).await?
        }
        Ok(())
    }
    async fn anthropic(&mut self, ev: Event, mut v: V) -> Result<()> {
        let idx = v["index"].as_u64().unwrap_or(0);
        match v["type"].as_str().unwrap_or(&ev.kind) {
            "content_block_start" => {
                self.finish().await?;
                if v["content_block"]["type"] == "thinking" {
                    self.index = idx;
                    let mut p = Pipe::new(self.ctx.clone());
                    let initial = text(&v["content_block"], "thinking");
                    if !initial.is_empty() {
                        p.feed(initial);
                        v["content_block"]["thinking"] = json!("")
                    }
                    self.pipe = Some(p);
                    return self.send(encode("content_block_start", &v)).await;
                }
            }
            "content_block_delta" if idx == self.index && self.pipe.is_some() => {
                let p = self.pipe.as_mut().unwrap();
                let delta = &v["delta"];
                match text(delta, "type") {
                    "thinking_delta" => {
                        p.feed(text(delta, "thinking"));
                        return Ok(());
                    }
                    "signature_delta" => {
                        p.signature.push_str(text(delta, "signature"));
                        p.post.push(ev.raw);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            "content_block_stop" if idx == self.index => self.finish().await?,
            "message_delta" | "message_stop" => self.finish().await?,
            _ => {}
        }
        self.send(ev.raw).await
    }
    async fn openai(&mut self, ev: Event, mut v: V) -> Result<()> {
        if let Some(id) = v["id"].as_str() {
            self.id = id.into()
        }
        if let Some(model) = v["model"].as_str() {
            self.model = model.into()
        }
        if let Some(created) = v["created"].as_i64() {
            self.created = created
        }
        let choice = &v["choices"][0];
        let d = &choice["delta"];
        let field = ["reasoning_content", "reasoning"]
            .into_iter()
            .find(|k| !text(d, k).is_empty());
        let visible = !text(d, "content").is_empty()
            || d["content"].is_array()
            || !list(d, "tool_calls").is_empty()
            || !d["function_call"].is_null()
            || !choice["finish_reason"].is_null()
            || !v["usage"].is_null();
        if let Some(k) = field {
            self.field = k;
            self.pipe
                .get_or_insert_with(|| Pipe::new(self.ctx.clone()))
                .feed(text(d, k));
            if !visible {
                return Ok(());
            }
        }
        if visible {
            self.finish().await?
        }
        let role = d["role"] == "assistant";
        if field.is_some() || role && self.role {
            if let Some(d) = v["choices"][0]["delta"].as_object_mut() {
                d.remove("reasoning");
                d.remove("reasoning_content");
                if self.role {
                    d.remove("role");
                }
            }
            self.role |= role;
            return self.send(encode("", &v)).await;
        }
        self.role |= role;
        self.send(ev.raw).await
    }
    async fn run(&mut self, mut events: Events) -> Result<()> {
        let min = number("CHUNK_IDLE_MIN_CHARS", 120usize);
        loop {
            let idle = self
                .pipe
                .as_ref()
                .filter(|p| !p.chunker.buf.is_empty() && p.chunker.buf.chars().count() >= min)
                .map(|p| p.idle);
            tokio::select! {
                Some(item)=async{self.pipe.as_mut().unwrap().updates.recv().await},if self.pipe.is_some()=>self.update(item).await?,
                _=async{time::sleep_until(idle.unwrap()).await},if idle.is_some()=>self.pipe.as_mut().unwrap().flush(),
                event=events.next()=>{
                    let Some(ev)=event? else{break};
                    if ev.data=="[DONE]"{self.finish().await?;self.send(ev.raw).await?;continue}
                    let Ok(v)=serde_json::from_str::<V>(&ev.data)else{self.send(ev.raw).await?;continue};
                    if self.anthropic{self.anthropic(ev,v).await?}else{self.openai(ev,v).await?}
                }
            }
        }
        self.finish().await
    }
}
impl Drop for Pump {
    fn drop(&mut self) {
        if let Some(p) = &self.pipe
            && self.ctx.app.replay
            && !p.raw.is_empty()
        {
            let _ = self
                .ctx
                .app
                .cache
                .lock()
                .unwrap()
                .store(&p.raw, &p.emitted, &p.signature);
        }
    }
}
pub async fn transform(
    resp: reqwest::Response,
    tx: Output,
    ctx: Context,
    anthropic: bool,
    model: String,
) -> Result<()> {
    let mut pump = Pump {
        ctx,
        tx,
        pipe: None,
        anthropic,
        index: 0,
        field: "reasoning_content",
        model,
        id: "chatcmpl-cot-proxy".into(),
        created: Utc::now().timestamp(),
        role: false,
    };
    pump.run(Events::new(resp)).await
}
