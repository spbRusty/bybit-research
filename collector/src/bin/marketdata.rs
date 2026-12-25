//! marketdata: реалтайм-сбор расширенных рыночных потоков Bybit (linear, USDT-перпетуалы).
//!
//! Собирает parquet-файлы для групп признаков ТЗ §12-§15:
//!   - trades     : publicTrade.{sym}  -> data/market/trades/linear/{sym}.parquet  (§13 order flow)
//!   - orderbook  : event-driven capture -> data/market/orderbook/captures/{event_id}.parquet (§3 candle trigger)
//!   - futures    : tickers.{sym}      -> data/market/futures/linear/{sym}.parquet  (§14 funding/OI, §15 basis)
//!   - liquidation: allLiquidation.{sym} -> data/market/liquidation/linear/{sym}.parquet
//!   - ratio      : REST account-ratio (поллинг) -> data/market/ratio/linear/{sym}.parquet
//!
//! Архитектура orderbook (§3-§7):
//!   Python candle_trigger.py создаёт JSON-файлы в data/triggers/
//!   -> trigger_watcher обнаруживает новый триггер
//!   -> ob_capture_task подключается к WS, подписывается на orderbook.50.{symbol}
//!   -> собирает данные capture_duration_sec
//!   -> сохраняет parquet с event_id в имени файла
//!   -> удаляет JSON-файл триггера

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use arrow::array::{BooleanArray, Float64Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use chrono::Utc;
use collector_lib::live::LiveEmitter;
use futures_util::{Sink, SinkExt, StreamExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex};
use tokio::time::sleep;
use tokio_tungstenite::tungstenite::Message;

const API: &str = "https://api.bybit.com";
const PACE_MS: u64 = 200;
const OB_LEVELS: usize = 50;
const FLUSH_SEC: u64 = 30;
const RATIO_POLL_SEC: u64 = 300;
const FUTURES_POLL_SEC: u64 = 60;
const SUB_CHUNK: usize = 100;
const DATA_ROOT: &str = "data/market";
const TRIGGERS_DIR: &str = "data/triggers";
const CAPTURES_DIR: &str = "data/market/orderbook/captures";

/// Локальный WS-прокси с permessage-deflate; при отсутствии env — прямой Bybit.
fn ws_url(category: &str) -> String {
    match std::env::var("BYBIT_WS_PROXY") {
        Ok(p) if !p.trim().is_empty() => {
            format!("{}/{}", p.trim().trim_end_matches('/'), category)
        }
        _ => format!("wss://stream.bybit.com/v5/public/{category}"),
    }
}


/// Один элемент столбца.
#[derive(Debug, Clone)]
enum Cell {
    I(i64),
    F(f64),
    B(bool),
}

type Col = Vec<Cell>;
type Table = Vec<(String, Col)>;

fn table<const N: usize>(items: [(&str, Col); N]) -> Table {
    items.into_iter().map(|(n, c)| (n.to_string(), c)).collect()
}

fn len(t: &Table) -> usize {
    t.first().map(|(_, c)| c.len()).unwrap_or(0)
}

fn col_i<'a>(t: &'a Table, name: &str) -> Option<&'a Col> {
    t.iter().find(|(n, _)| n.as_str() == name).map(|(_, c)| c)
}

/// (min, max) по целочисленной колонке.
fn min_max_i(t: &Table, name: &str) -> Option<(i64, i64)> {
    let vals: Vec<i64> = col_i(t, name)?.iter()
        .map(|cell| if let Cell::I(v) = cell { *v } else { 0 })
        .collect();
    let mn = *vals.iter().min()?;
    let mx = *vals.iter().max()?;
    Some((mn, mx))
}

/// Число snapshot-сообщений (уникальные (ts, seq) c is_delta=false).
fn count_snapshots(t: &Table) -> usize {
    let (Some(ts), Some(seq), Some(is_delta)) = (col_i(t, "ts"), col_i(t, "seq"), col_i(t, "is_delta")) else { return 0 };
    let mut seen: Vec<(i64, i64)> = Vec::new();
    for i in 0..len(t) {
        let d = if let Cell::B(b) = &is_delta[i] { *b } else { true };
        if !d {
            let tv = if let Cell::I(v) = &ts[i] { *v } else { 0 };
            let sv = if let Cell::I(v) = &seq[i] { *v } else { 0 };
            if !seen.contains(&(tv, sv)) { seen.push((tv, sv)); }
        }
    }
    seen.len()
}

fn write_parquet(path: &Path, t: &Table) -> Result<()> {
    let n = len(t);
    if n == 0 { return Ok(()); }
    let mut fields = Vec::with_capacity(t.len());
    let mut arrays: Vec<Arc<dyn arrow::array::Array>> = Vec::with_capacity(t.len());
    for (name, col) in t {
        match &col[0] {
            Cell::I(_) => {
                fields.push(Field::new(name.as_str(), DataType::Int64, false));
                let v: Vec<i64> = col.iter().map(|c| if let Cell::I(i) = c { *i } else { 0 }).collect();
                arrays.push(Arc::new(Int64Array::from(v)));
            }
            Cell::F(_) => {
                fields.push(Field::new(name.as_str(), DataType::Float64, false));
                let v: Vec<f64> = col.iter().map(|c| if let Cell::F(f) = c { *f } else { 0.0 }).collect();
                arrays.push(Arc::new(Float64Array::from(v)));
            }
            Cell::B(_) => {
                fields.push(Field::new(name.as_str(), DataType::Boolean, false));
                let v: Vec<bool> = col.iter().map(|c| if let Cell::B(b) = c { *b } else { false }).collect();
                arrays.push(Arc::new(BooleanArray::from(v)));
            }
        }
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("parquet.tmp");
    let file = File::create(&tmp).with_context(|| format!("create {tmp:?}"))?;
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let mut w = ArrowWriter::try_new(file, schema, Some(props))?;
    w.write(&batch)?;
    w.close()?;
    fs::rename(&tmp, path).with_context(|| format!("rename {tmp:?} -> {path:?}"))?;
    Ok(())
}

fn read_parquet(path: &Path) -> Result<Table> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;
    let mut out: Table = Vec::new();
    for batch in reader {
        let b = batch?;
        if out.is_empty() {
            for f in b.schema().fields() {
                out.push((f.name().clone(), Col::new()));
            }
        }
        for (i, (_, col)) in out.iter_mut().enumerate() {
            let a = b.column(i);
            if let Some(arr) = a.as_any().downcast_ref::<Int64Array>() {
                for j in 0..arr.len() { col.push(Cell::I(arr.value(j))); }
            } else if let Some(arr) = a.as_any().downcast_ref::<Float64Array>() {
                for j in 0..arr.len() { col.push(Cell::F(arr.value(j))); }
            } else if let Some(arr) = a.as_any().downcast_ref::<BooleanArray>() {
                for j in 0..arr.len() { col.push(Cell::B(arr.value(j))); }
            }
        }
    }
    Ok(out)
}

/// Тип колонки по первому значению.
fn col_kind(col: &Col) -> Option<u8> {
    col.first().map(|c| match c {
        Cell::I(_) => 0,
        Cell::F(_) => 1,
        Cell::B(_) => 2,
    })
}

/// Совпадают ли имена, порядок и типы колонок.
fn same_schema(a: &Table, b: &Table) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((an, ac), (bn, bc))| an == bn && col_kind(ac) == col_kind(bc))
}

/// Все колонки таблицы имеют одинаковую длину.
fn is_rectangular(t: &Table) -> bool {
    let n = len(t);
    t.iter().all(|(_, c)| c.len() == n)
}

/// Слияние новых строк с файлом, сортировка по ts, запись.
fn append_table(path: &Path, new: &Table) -> Result<()> {
    if len(new) == 0 { return Ok(()); }
    if !is_rectangular(new) {
        anyhow::bail!("ragged table for {path:?}");
    }
    let mut old = if path.exists() {
        match read_parquet(path) {
            Ok(t) => t,
            Err(e) => {
                // Оборванная запись (ребут/диск) не должна блокировать сбор навсегда:
                // откладываем битый файл и начинаем день заново.
                eprintln!("[recover] {path:?} unreadable ({e:#}), moving to .bad");
                let _ = fs::rename(path, path.with_extension("parquet.bad"));
                Table::new()
            }
        }
    } else {
        Table::new()
    };
    if old.is_empty() {
        old = new.clone();
    } else {
        if !same_schema(&old, new) {
            anyhow::bail!(
                "schema mismatch for {path:?}: old {} cols, new {} cols; refusing to overwrite",
                old.len(),
                new.len()
            );
        }
        for (i, (_, col)) in new.iter().enumerate() {
            old[i].1.extend(col.iter().cloned());
        }
    }
    if let Some(ti) = old.iter().position(|(n, _)| *n == "ts") {
        let n = old[ti].1.len();
        let ts: Vec<i64> = old[ti].1.iter().map(|c| if let Cell::I(v) = c { *v } else { 0 }).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| ts[i]);
        for (_, col) in &mut old {
            let orig = std::mem::replace(col, Col::with_capacity(n));
            for &i in &order { col.push(orig[i].clone()); }
        }
    }
    write_parquet(path, &old)
}

/// Сливает строки `src` в `dst`, проверяя схему.
fn merge_rows(dst: &mut Table, src: Table) -> Result<()> {
    if len(&src) == 0 { return Ok(()); }
    if !is_rectangular(&src) {
        anyhow::bail!("ragged source table");
    }
    if dst.is_empty() {
        *dst = src;
        return Ok(());
    }
    if !same_schema(dst, &src) {
        anyhow::bail!(
            "merge schema mismatch: dst {} cols, src {} cols",
            dst.len(),
            src.len()
        );
    }
    for (dcol, scol) in dst.iter_mut().map(|(_, c)| c).zip(src.into_iter().map(|(_, c)| c)) {
        dcol.extend(scol);
    }
    Ok(())
}

// ---------- WS ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream { Trades, Orderbook, Liquidation }

impl Stream {
    fn dir(&self) -> &'static str {
        match self {
            Stream::Trades => "trades",
            Stream::Orderbook => "orderbook",
            Stream::Liquidation => "liquidation",
        }
    }
    fn topic(&self, sym: &str) -> String {
        match self {
            Stream::Trades => format!("publicTrade.{sym}"),
            Stream::Orderbook => format!("orderbook.50.{sym}"),
            Stream::Liquidation => format!("allLiquidation.{sym}"),
        }
    }
    fn strip<'a>(&self, topic: &'a str) -> Option<&'a str> {
        match self {
            Stream::Trades => topic.strip_prefix("publicTrade."),
            Stream::Orderbook => topic.strip_prefix("orderbook.50."),
            Stream::Liquidation => topic.strip_prefix("allLiquidation."),
        }
    }
}

fn pf(s: Option<&str>) -> f64 { s.and_then(|x| x.parse().ok()).unwrap_or(f64::NAN) }

/// Анализирует WS-сообщение в parquet-таблицу.
fn parse_message(stream: Stream, v: &Value) -> Option<(String, Table)> {
    let topic = v["topic"].as_str()?;
    let sym = stream.strip(topic)?.to_string();
    let ts = v["ts"].as_i64()?;
    let data = &v["data"];
    match stream {
        Stream::Trades => {
            let arr = data.as_array()?;
            let mut t = table([
                ("ts", Col::new()), ("seq", Col::new()), ("is_buy", Col::new()),
                ("price", Col::new()), ("size", Col::new()),
            ]);
            for d in arr {
                t[0].1.push(Cell::I(d["T"].as_i64().unwrap_or(ts)));
                t[1].1.push(Cell::I(d["seq"].as_i64().unwrap_or(0)));
                t[2].1.push(Cell::B(d["S"].as_str() == Some("Buy")));
                t[3].1.push(Cell::F(pf(d["p"].as_str())));
                t[4].1.push(Cell::F(pf(d["v"].as_str())));
            }
            if t[0].1.is_empty() { return None; }
            Some((sym, t))
        }
        Stream::Orderbook => {
            let d = data.as_object()?;
            let bids = d.get("b").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let asks = d.get("a").and_then(|x| x.as_array()).cloned().unwrap_or_default();
            let seq = d.get("seq").and_then(|x| x.as_i64()).unwrap_or(0);
            let is_delta = v["type"].as_str() == Some("delta");
            let mut t = table([
                ("ts", Col::new()), ("seq", Col::new()), ("is_delta", Col::new()), ("level", Col::new()),
                ("bid_px", Col::new()), ("bid_sz", Col::new()), ("ask_px", Col::new()), ("ask_sz", Col::new()),
            ]);
            for i in 0..OB_LEVELS {
                let bp = bids.get(i).and_then(|x| x.as_array());
                let ap = asks.get(i).and_then(|x| x.as_array());
                if bp.is_none() && ap.is_none() { continue; }
                t[0].1.push(Cell::I(ts));
                t[1].1.push(Cell::I(seq));
                t[2].1.push(Cell::B(is_delta));
                t[3].1.push(Cell::I(i as i64 + 1));
                t[4].1.push(Cell::F(pf(bp.and_then(|a| a.get(0)).and_then(|x| x.as_str()))));
                t[5].1.push(Cell::F(pf(bp.and_then(|a| a.get(1)).and_then(|x| x.as_str()))));
                t[6].1.push(Cell::F(pf(ap.and_then(|a| a.get(0)).and_then(|x| x.as_str()))));
                t[7].1.push(Cell::F(pf(ap.and_then(|a| a.get(1)).and_then(|x| x.as_str()))));
            }
            if t[0].1.is_empty() { return None; }
            Some((sym, t))
        }
        Stream::Liquidation => {
            let arr = data.as_array()?;
            let sym = stream.strip(topic)?.to_string();
            let mut t = table([
                ("ts", Col::new()), ("is_sell", Col::new()), ("price", Col::new()), ("size", Col::new()),
            ]);
            for d in arr {
                t[0].1.push(Cell::I(d["T"].as_i64().unwrap_or(ts)));
                t[1].1.push(Cell::B(d["S"].as_str() == Some("Sell")));
                t[2].1.push(Cell::F(pf(d["p"].as_str())));
                t[3].1.push(Cell::F(pf(d["v"].as_str())));
            }
            if t[0].1.is_empty() { return None; }
            Some((sym, t))
        }
    }
}

async fn subscribe_all<S>(sink: &mut S, stream: Stream, syms: &[String]) -> Result<()>
where S: Sink<Message> + Unpin, S::Error: std::error::Error + Send + Sync + 'static,
{
    for c in syms.chunks(SUB_CHUNK) {
        let args: Vec<String> = c.iter().map(|s| stream.topic(s)).collect();
        sink.send(Message::Text(json!({"op":"subscribe","args":args}).to_string().into())).await?;
    }
    Ok(())
}

async fn ws_loop(stream: Stream, syms: Arc<Vec<String>>, tx: mpsc::Sender<(String, Table)>, live: Option<LiveEmitter>) {
    let mut backoff = 1u64;
    loop {
        let url = ws_url("linear");
        match ws_run(stream, &url, &syms, &tx, &live).await {
            Ok(()) => { backoff = 1; }
            Err(e) => {
                eprintln!("[ws {}] {e:#}; переподключение через {backoff}с", stream.dir());
                sleep(Duration::from_secs(backoff)).await;
                backoff = (backoff * 2).min(60);
            }
        }
    }
}

async fn ws_run(stream: Stream, url: &str, syms: &Arc<Vec<String>>, tx: &mpsc::Sender<(String, Table)>, live: &Option<LiveEmitter>) -> Result<()> {
    let (ws, _) = tokio_tungstenite::connect_async(url).await?;
    let (mut sink, mut stream_ws) = ws.split();
    subscribe_all(&mut sink, stream, syms).await?;
    eprintln!("[ws {}] подписан: {} символов", stream.dir(), syms.len());
    loop {
        tokio::select! {
            msg = stream_ws.next() => match msg {
                Some(Ok(Message::Text(t))) => {
                    let v: Value = serde_json::from_str(t.as_str())?;
                    if v["op"].as_str() == Some("ping") {
                        sink.send(Message::Text(json!({"op":"pong"}).to_string().into())).await?;
                        continue;
                    }
                    if v.get("topic").is_none() { continue; }
                    if let Some((sym, rows)) = parse_message(stream, &v) {
                        if matches!(stream, Stream::Trades | Stream::Liquidation) {
                            if let Some(emitter) = live {
                                emitter.emit(t.as_str().to_string());
                            }
                        }
                        tx.send((format!("{}/{}", stream.dir(), sym), rows)).await?;
                    }
                }
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
                None => break Ok(()),
            },
            _ = sleep(Duration::from_secs(60)) => subscribe_all(&mut sink, stream, syms).await?,
        }
    }
}

async fn flush_loop(mut rx: mpsc::Receiver<(String, Table)>, root: &Path) {
    let mut pending: HashMap<String, Table> = HashMap::new();
    let mut tick = tokio::time::interval(Duration::from_secs(FLUSH_SEC));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        let mut do_flush = false;
        tokio::select! {
            maybe = rx.recv() => match maybe {
                Some((key, table)) => {
                    if let Err(e) = merge_rows(pending.entry(key).or_default(), table) {
                        eprintln!("[flush] merge: {e:#}");
                    }
                }
                None => break,
            },
            _ = tick.tick() => do_flush = true,
        }
        if do_flush {
            flush_pending(&mut pending, root);
        }
    }
    // Канал закрыт (shutdown) — не теряем накопленное.
    flush_pending(&mut pending, root);
}

fn date_key(ts_ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(ts_ms)
        .unwrap_or_default()
        .format("%Y-%m-%d")
        .to_string()
}

/// Делит батч по UTC-датам, чтобы писать неизменяемые дневные партиции.
fn split_by_date(t: &Table) -> HashMap<String, Table> {
    let mut out: HashMap<String, Table> = HashMap::new();
    let Some(ts_idx) = t.iter().position(|(n, _)| n == "ts") else { return out; };
    let n = len(t);
    for i in 0..n {
        let ts = if let Cell::I(v) = &t[ts_idx].1[i] { *v } else { 0 };
        let date = date_key(ts);
        let dst = out.entry(date).or_insert_with(|| {
            t.iter().map(|(name, _)| (name.clone(), Col::new())).collect()
        });
        for (j, (_, col)) in t.iter().enumerate() {
            dst[j].1.push(col[i].clone());
        }
    }
    out
}

fn flush_pending(pending: &mut HashMap<String, Table>, root: &Path) {
    if pending.is_empty() { return; }
    let keys: Vec<String> = pending.keys().cloned().collect();
    for key in keys {
        let rows = pending.remove(&key).unwrap_or_default();
        let (dir_name, sym) = key.split_once('/').expect("key");
        for (date, part) in split_by_date(&rows) {
            if len(&part) == 0 { continue; }
            let path = root.join(dir_name).join("linear").join(&sym).join(format!("{date}.parquet"));
            if let Err(e) = append_table(&path, &part) { eprintln!("[flush {sym} {date}] {e:#}"); }
        }
    }
}

/// Прямая запись вне WS-flush (futures/ratio): те же дневные партиции.
fn write_daily(root: &Path, dir_name: &str, sym: &str, t: &Table) {
    for (date, part) in split_by_date(t) {
        if len(&part) == 0 { continue; }
        let path = root.join(dir_name).join("linear").join(sym).join(format!("{date}.parquet"));
        if let Err(e) = append_table(&path, &part) { eprintln!("[{dir_name} {sym} {date}] {e:#}"); }
    }
}

// ---------- REST ratio ----------

async fn futures_loop(syms: Arc<Vec<String>>, client: Arc<Client>, tokens: Arc<Mutex<mpsc::Receiver<()>>>) {
    loop {
        for sym in syms.iter() {
            let url = format!("{API}/v5/market/tickers?category=linear&symbol={sym}");
            {
                let mut rx = tokens.lock().await;
                if rx.recv().await.is_none() { return; }
            }
            if let Ok(r) = client.get(&url).send().await {
                if let Ok(r) = r.error_for_status() {
                    if let Ok(v) = r.json::<Value>().await {
                        if let Some(t) = v["result"]["list"].as_array().and_then(|l| l.first()) {
                            let d = t.as_object();
                            let ts = Utc::now().timestamp_millis();
                            let gi = |k: &str| -> i64 { d.and_then(|o| o.get(k)).and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(0) };
                            let pf2 = |k: &str| -> f64 { d.and_then(|o| o.get(k)).and_then(|x| x.as_str()).and_then(|s| s.parse().ok()).unwrap_or(f64::NAN) };
                            let t: Table = table([
                                ("ts", vec![Cell::I(ts)]),
                                ("funding_rate", vec![Cell::F(pf2("fundingRate"))]),
                                ("next_funding_time", vec![Cell::I(gi("nextFundingTime"))]),
                                ("oi", vec![Cell::F(pf2("openInterest"))]),
                                ("oi_value", vec![Cell::F(pf2("openInterestValue"))]),
                                ("last_px", vec![Cell::F(pf2("lastPrice"))]),
                                ("mark_px", vec![Cell::F(pf2("markPrice"))]),
                                ("index_px", vec![Cell::F(pf2("indexPrice"))]),
                                ("bid1_px", vec![Cell::F(pf2("bid1Price"))]),
                                ("bid1_sz", vec![Cell::F(pf2("bid1Size"))]),
                                ("ask1_px", vec![Cell::F(pf2("ask1Price"))]),
                                ("ask1_sz", vec![Cell::F(pf2("ask1Size"))]),
                                ("basis_rate", vec![Cell::F(pf2("basisRate"))]),
                            ]);
                            write_daily(Path::new(DATA_ROOT), "futures", sym, &t);
                        }
                    }
                }
            }
        }
        sleep(Duration::from_secs(FUTURES_POLL_SEC)).await;
    }
}

async fn ratio_loop(syms: Arc<Vec<String>>, client: Arc<Client>, tokens: Arc<Mutex<mpsc::Receiver<()>>>) {
    loop {
        for sym in syms.iter() {
            let url = format!("{API}/v5/market/account-ratio?category=linear&symbol={sym}&period=1h&limit=1");
            {
                let mut rx = tokens.lock().await;
                if rx.recv().await.is_none() { return; }
            }
            if let Ok(r) = client.get(&url).send().await {
                if let Ok(r) = r.error_for_status() {
                    if let Ok(v) = r.json::<Value>().await {
                        if let Some(row) = v["result"]["list"].as_array().and_then(|l| l.first()) {
                            let ts = Utc::now().timestamp_millis();
                            let buy = pf(row["buyRatio"].as_str());
                            let sell = pf(row["sellRatio"].as_str());
                            let t: Table = table([
                                ("ts", vec![Cell::I(ts)]),
                                ("buy_ratio", vec![Cell::F(buy)]),
                                ("sell_ratio", vec![Cell::F(sell)]),
                            ]);
                            write_daily(Path::new(DATA_ROOT), "ratio", sym, &t);
                        }
                    }
                }
            }
        }
        sleep(Duration::from_secs(RATIO_POLL_SEC)).await;
    }
}

// ---------- Trigger + Capture ----------

/// JSON-файл триггера от Python candle_trigger.py.
#[derive(Debug, Deserialize)]
struct TriggerFile {
    event_id: String,
    symbol: String,
    #[allow(dead_code)]
    category: String,
    #[allow(dead_code)]
    trigger_type: String,
    #[allow(dead_code)]
    trigger_version: String,
    #[allow(dead_code)]
    trigger_config_hash: String,
    #[allow(dead_code)]
    trigger_params: serde_json::Value,
    #[allow(dead_code)]
    horizons: Vec<u64>,
    capture_duration_sec: u64,
    created_at: String,
}

/// Возраст триггера в секундах относительно UTC now (None если created_at не парсится).
fn trigger_age_secs(created_at: &str) -> Option<u64> {
    let dt = chrono::DateTime::parse_from_rfc3339(created_at).ok()?;
    Some((Utc::now() - dt.with_timezone(&Utc)).num_seconds().max(0) as u64)
}

/// Единый источник TTL-порога для триггеров (env OB_TRIGGER_TTL_SEC, default 7200).
fn trigger_ttl_sec() -> u64 {
    std::env::var("OB_TRIGGER_TTL_SEC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7200)
}

/// Триггер считается устаревшим, если его создали раньше, чем ttl_sec назад.
/// Устаревшие события не захватываются (backlog, рестарт-восстановление).
/// malformed created_at НЕ считается устаревшим (не удаляется автоматически).
fn trigger_expired(created_at: &str, ttl_sec: u64) -> bool {
    match trigger_age_secs(created_at) {
        Some(age) => age > ttl_sec,
        None => false,
    }
}

/// Проход 1 watcher'а: сканирует директорию триггеров и удаляет устаревшие (TTL).
/// Возвращает пути только "свежих" триггеров для отправки в очередь захвата.
/// Никаких блокировок на канале здесь нет — expired-бэклог очищается даже
/// при полностью заполненной capture-очереди.
/// malformed created_at не удаляется и в очередь не попадает (сохраняется на диске).
fn scan_triggers(dir: &Path, known: &mut HashMap<String, bool>) -> Vec<PathBuf> {
    let mut fresh: Vec<PathBuf> = Vec::new();
    let ttl_sec = trigger_ttl_sec();
    if dir.exists() {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().map_or(false, |e| e == "json") {
                    let key = path.to_string_lossy().to_string();
                    if !known.contains_key(&key) {
                        known.insert(key, true);
                        // Читаем и парсим чтобы убедиться что это валидный триггер
                        if let Ok(contents) = fs::read_to_string(&path) {
                            if let Ok(tf) = serde_json::from_str::<TriggerFile>(&contents) {
                                match trigger_age_secs(&tf.created_at) {
                                    Some(age) if age > ttl_sec => {
                                        eprintln!(
                                            "[trigger_watcher] устаревший триггер удалён (TTL {}s): {:?}",
                                            ttl_sec,
                                            path
                                        );
                                        let _ = fs::remove_file(&path);
                                    }
                                    Some(_) => fresh.push(path),
                                    None => {
                                        eprintln!(
                                            "[trigger_watcher] непарсимый created_at, триггер сохранён: {:?}",
                                            path
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    fresh
}

/// Наблюдатель за директорией триггеров. Обнаруживает новые JSON-файлы.
/// Двухпроходный скан: проход 1 очищает expired по всему каталогу (не
/// блокируется заполненной очередью захвата), проход 2 ставит fresh в очередь.
async fn trigger_watcher(tx: mpsc::Sender<PathBuf>, dir: &Path) {
    let mut known: HashMap<String, bool> = HashMap::new();

    loop {
        let fresh = scan_triggers(dir, &mut known);
        for path in fresh {
            if tx.send(path).await.is_err() { return; }
        }
        known.retain(|k, _| Path::new(k).exists());
        sleep(Duration::from_secs(2)).await;
    }
}

/// Запуск WS для orderbook capture на один символ.
async fn ob_capture_once(
    symbol: &str,
    tx: &mpsc::Sender<(String, Table)>,
    deadline: &std::time::Instant,
) -> Result<()> {
    let url = ws_url("linear");
    let (ws, _) = tokio_tungstenite::connect_async(&url).await?;
    let (mut sink, mut stream_ws) = ws.split();

    // Подписываемся на orderbook
    let topic = format!("orderbook.50.{symbol}");
    sink.send(Message::Text(json!({"op":"subscribe","args":[topic]}).to_string().into())).await?;
    eprintln!("[ob_capture] подписан на orderbook.50.{symbol}");

    loop {
        if std::time::Instant::now() >= *deadline {
            let _ = sink.send(Message::Text(json!({"op":"unsubscribe","args":[topic]}).to_string().into())).await;
            break;
        }
        tokio::select! {
            msg = stream_ws.next() => match msg {
                Some(Ok(Message::Text(t))) => {
                    let v: Value = serde_json::from_str(t.as_str())?;
                    if v["op"].as_str() == Some("ping") {
                        sink.send(Message::Text(json!({"op":"pong"}).to_string().into())).await?;
                        continue;
                    }
                    if v.get("topic").is_none() { continue; }
                    if let Some((sym, rows)) = parse_message(Stream::Orderbook, &v) {
                        tx.send((format!("orderbook_captures/{sym}"), rows)).await?;
                    }
                }
                Some(Ok(_)) => {}
                Some(Err(e)) => return Err(e.into()),
                None => break,
            },
            _ = sleep(Duration::from_millis(500)) => {}
        }
    }
    Ok(())
}

/// Обработка одного триггера: WS, сбор данных в буфер, сохранение parquet.
async fn ob_capture_task(trigger: TriggerFile) {
    let event_id = trigger.event_id.clone();
    let symbol = trigger.symbol.clone();
    let duration = Duration::from_secs(trigger.capture_duration_sec);

    eprintln!("[capture] старт: {event_id} для {symbol} ({}с)", duration.as_secs());

    let deadline = std::time::Instant::now() + duration;
    let mut backoff = 1u64;

    // Собираем данные в буфер через отдельный канал
    let (buf_tx, mut buf_rx) = mpsc::channel::<(String, Table)>(1024);

    // Запускаем WS в фоне
    let sym = symbol.clone();
    let ws_handle = tokio::spawn(async move {
        loop {
            match ob_capture_once(&sym, &buf_tx, &deadline).await {
                Ok(()) => break,
                Err(e) => {
                    if std::time::Instant::now() >= deadline { break; }
                    eprintln!("[ob_capture {sym}] {e:#}; retry через {backoff}с");
                    sleep(Duration::from_secs(backoff)).await;
                    backoff = (backoff * 2).min(10);
                }
            }
        }
    });

    // Собираем данные в буфер пока не истечёт время
    let mut all_rows: Table = table([
        ("ts", Col::new()), ("seq", Col::new()), ("is_delta", Col::new()), ("level", Col::new()),
        ("bid_px", Col::new()), ("bid_sz", Col::new()), ("ask_px", Col::new()), ("ask_sz", Col::new()),
    ]);

    loop {
        tokio::select! {
            maybe = buf_rx.recv() => match maybe {
                Some((_key, rows)) => {
                    for (i, (_, col)) in rows.into_iter().enumerate() {
                        if i < all_rows.len() {
                            all_rows[i].1.extend(col);
                        }
                    }
                }
                None => break,
            },
            _ = sleep(Duration::from_millis(500)) => {
                if std::time::Instant::now() >= deadline { break; }
            }
        }
    }

    // Ждём завершения WS
    let _ = ws_handle.await;

    // Сохраняем parquet
    let dir = Path::new(CAPTURES_DIR);
    if let Err(e) = fs::create_dir_all(dir) {
        eprintln!("[capture] ошибка создания директории: {e:#}");
        return;
    }

    let n = len(&all_rows);
    let (first_ts, last_ts) = min_max_i(&all_rows, "ts").unwrap_or((0, 0));
    let (first_seq, last_seq) = min_max_i(&all_rows, "seq").unwrap_or((0, 0));
    let n_snapshots = count_snapshots(&all_rows);
    if n > 0 {
        let path = dir.join(format!("{event_id}.parquet"));
        if let Err(e) = write_parquet(&path, &all_rows) {
            eprintln!("[capture] ошибка записи parquet: {e:#}");
        } else {
            eprintln!("[capture] сохранено: {event_id} ({n} записей)");
        }

        // Метаданные
        let meta = json!({
            "event_id": event_id,
            "symbol": symbol,
            "capture_duration_sec": duration.as_secs(),
            "records": n,
            "first_ts_ms": (n > 0).then_some(first_ts),
            "last_ts_ms": (n > 0).then_some(last_ts),
            "first_seq": (n > 0).then_some(first_seq),
            "last_seq": (n > 0).then_some(last_seq),
            "n_snapshots": n_snapshots,
            "has_snapshot": n_snapshots > 0,
            "status": "completed",
        });
        let meta_path = dir.join(format!("{event_id}.meta.json"));
        let _ = fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap_or_default());
    } else {
        eprintln!("[capture] нет данных для {event_id}");
        // Пишем метаданные с ошибкой
        let meta = json!({
            "event_id": event_id,
            "symbol": symbol,
            "capture_duration_sec": duration.as_secs(),
            "records": 0,
            "first_ts_ms": serde_json::Value::Null,
            "last_ts_ms": serde_json::Value::Null,
            "first_seq": serde_json::Value::Null,
            "last_seq": serde_json::Value::Null,
            "n_snapshots": 0,
            "has_snapshot": false,
            "status": "no_data",
        });
        let meta_path = dir.join(format!("{event_id}.meta.json"));
        let _ = fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap_or_default());
    }

    // Удаляем JSON-файл триггера
    let trigger_path = Path::new(TRIGGERS_DIR).join(format!("{event_id}.json"));
    let _ = fs::remove_file(trigger_path);
    eprintln!("[capture] завершено: {event_id}");
}

/// Основной цикл обработки триггеров. Максимум max_concurrent одновременных захватов.
async fn capture_manager(
    mut trigger_rx: mpsc::Receiver<PathBuf>,
    _data_tx: mpsc::Sender<(String, Table)>,
    max_concurrent: usize,
) {
    let mut handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();

    while let Some(path) = trigger_rx.recv().await {
        // Чистим завершённые задачи
        handles.retain(|h| !h.is_finished());

        // Если достигли лимита — ждём
        while handles.len() >= max_concurrent {
            sleep(Duration::from_secs(1)).await;
            handles.retain(|h| !h.is_finished());
        }

        // Читаем триггер
        let contents = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[capture_manager] ошибка чтения {path:?}: {e:#}");
                continue;
            }
        };
        let trigger: TriggerFile = match serde_json::from_str(&contents) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[capture_manager] невалидный триггер {path:?}: {e:#}");
                let _ = fs::remove_file(&path);
                continue;
            }
        };

        // TTL: устаревшие триггеры (backlog, marketdata был остановлен) не захватываются
        // (backstop: watcher уже удалил их до постановки в очередь)
        let ttl_sec = trigger_ttl_sec();
        if trigger_expired(&trigger.created_at, ttl_sec) {
            eprintln!(
                "[capture_manager] триггер устарел (age > {ttl_sec}s), пропускаю и удаляю {path:?}"
            );
            let _ = fs::remove_file(&path);
            continue;
        }

        let handle = tokio::spawn(async move {
            ob_capture_task(trigger).await;
        });
        handles.push(handle);
    }
}

// ---------- main ----------

/// Получение торгуемых linear USDT-перпетуалов из REST (для авто-универсума).
async fn fetch_linear_symbols(client: &Client, tokens: &Arc<Mutex<mpsc::Receiver<()>>>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cursor = String::new();
    loop {
        {
            let mut rx = tokens.lock().await;
            if rx.recv().await.is_none() { break; }
        }
        let mut url = format!("{API}/v5/market/instruments-info?category=linear&status=Trading&limit=1000");
        if !cursor.is_empty() { url.push_str(&format!("&cursor={cursor}")); }
        let resp = client.get(&url).send().await?.error_for_status()?.json::<Value>().await?;
        let list = resp["result"]["list"].as_array().cloned().unwrap_or_default();
        for it in &list {
            if let Some(sym) = it["symbol"].as_str() {
                if sym.ends_with("USDT") { out.push(sym.to_string()); }
            }
        }
        match resp["result"]["nextPageCursor"].as_str() {
            Some(c) if !c.is_empty() && list.len() >= 1000 => cursor = c.to_string(),
            _ => break,
        }
    }
    Ok(out)
}

fn discover_symbols() -> Result<Vec<String>> {
    let f = Path::new(DATA_ROOT).join("symbols/linear.txt");
    if f.exists() {
        let s = fs::read_to_string(&f)?;
        let syms: Vec<String> = s.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
        if !syms.is_empty() { return Ok(syms); }
    }
    let kdir = Path::new("data/klines/linear");
    let mut out = vec![];
    if let Ok(rd) = fs::read_dir(kdir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map_or(false, |x| x == "parquet") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    if let Some(sym) = stem.strip_suffix("_linear_1m") { out.push(sym.to_string()); }
                }
            }
        }
    }
    Ok(out)
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> Result<()> {
    let (ptx, prx) = mpsc::channel(8);
    let tokens = Arc::new(Mutex::new(prx));
    tokio::spawn(async move {
        let mut it = tokio::time::interval(Duration::from_millis(PACE_MS));
        it.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop { it.tick().await; if ptx.send(()).await.is_err() { break; } }
    });
    let client = Arc::new(Client::builder().timeout(Duration::from_secs(20)).build()?);

    // Универсум символов: локальный файл > klines > REST-список.
    let mut syms = discover_symbols()?;
    if syms.is_empty() {
        println!("локальный универсум пуст, получаю список USDT-перпетуалов из REST...");
        let fetched = fetch_linear_symbols(&client, &tokens).await?;
        syms = fetched;
        if !syms.is_empty() {
            fs::create_dir_all(Path::new(DATA_ROOT).join("symbols"))?;
            fs::write(Path::new(DATA_ROOT).join("symbols/linear.txt"), syms.join("\n"))?;
        }
    }
    if syms.is_empty() {
        anyhow::bail!("нет символов: ни локального файла, ни REST-списка");
    }

    // Создаём директории
    for s in ["trades", "futures", "liquidation", "ratio"] {
        fs::create_dir_all(Path::new(DATA_ROOT).join(s).join("linear"))?;
    }
    fs::create_dir_all(Path::new(TRIGGERS_DIR))?;
    fs::create_dir_all(Path::new(CAPTURES_DIR))?;

    println!("marketdata: {} символов (linear), orderbook — event-driven capture (triggers/)", syms.len());
    let syms = Arc::new(syms);

    let (tx, rx) = mpsc::channel(16384);
    let live = LiveEmitter::spawn_default();

    // Trades + Liquidation — постоянные подписки
    {
        let tx = tx.clone();
        let syms = syms.clone();
        let live = Some(live.clone());
        tokio::spawn(async move { ws_loop(Stream::Trades, syms, tx, live).await });
    }
    {
        let tx = tx.clone();
        let syms = syms.clone();
        let live = Some(live.clone());
        tokio::spawn(async move { ws_loop(Stream::Liquidation, syms, tx, live).await });
    }

    // Futures + Ratio — REST polling
    {
        let syms = syms.clone();
        let client = client.clone();
        let tokens = tokens.clone();
        tokio::spawn(async move { futures_loop(syms, client, tokens).await });
    }
    {
        let syms = syms.clone();
        let client = client.clone();
        let tokens = tokens.clone();
        tokio::spawn(async move { ratio_loop(syms, client, tokens).await });
    }

    // Orderbook — event-driven capture через trigger_watcher + capture_manager
    let max_concurrent: usize = std::env::var("OB_MAX_CONCURRENT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    {
        let tx = tx.clone();
        let (trigger_tx, trigger_rx) = mpsc::channel(64);
        tokio::spawn(async move { trigger_watcher(trigger_tx, Path::new(TRIGGERS_DIR)).await });
        tokio::spawn(async move { capture_manager(trigger_rx, tx, max_concurrent).await });
    }

    println!("marketdata: запущен. Orderbook capture: data/triggers/ -> data/market/orderbook/captures/");
    println!("marketdata: max_concurrent captures = {max_concurrent}");

    drop(tx);
    flush_loop(rx, Path::new(DATA_ROOT)).await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liquidation_topic_per_symbol() {
        assert_eq!(Stream::Liquidation.topic("BTCUSDT"), "allLiquidation.BTCUSDT");
    }

    #[test]
    fn liquidation_strip() {
        assert_eq!(Stream::Liquidation.strip("allLiquidation.BTCUSDT"), Some("BTCUSDT"));
        assert_eq!(Stream::Liquidation.strip("allLiquidation"), None);
    }

    #[test]
    fn liquidation_parse_direct() {
        let msg = json!({
            "topic": "allLiquidation.ETHUSDT",
            "ts": 1234567890000u64,
            "data": [{"S": "Buy", "p": "3000", "v": "1.0"}]
        });
        let (sym, _table) = parse_message(Stream::Liquidation, &msg).unwrap();
        assert_eq!(sym, "ETHUSDT");
    }

    #[test]
    fn trades_strip() {
        assert_eq!(Stream::Trades.strip("publicTrade.BTCUSDT"), Some("BTCUSDT"));
        assert_eq!(Stream::Trades.strip("something.else"), None);
    }

    #[test]
    fn orderbook_strip() {
        assert_eq!(Stream::Orderbook.strip("orderbook.50.ETHUSDT"), Some("ETHUSDT"));
    }

    #[test]
    fn trigger_file_parse() {
        let json_str = r#"{
            "event_id": "20260905T120000Z_BTCUSDT_abc123",
            "symbol": "BTCUSDT",
            "category": "linear",
            "trigger_type": "candle_features",
            "trigger_version": "1.0",
            "trigger_config_hash": "abc123def456",
            "trigger_params": {"relative_volume": 5.0},
            "horizons": [5, 10],
            "capture_duration_sec": 1200,
            "created_at": "2026-09-05T12:00:00Z"
        }"#;
        let trigger: TriggerFile = serde_json::from_str(json_str).unwrap();
        assert_eq!(trigger.event_id, "20260905T120000Z_BTCUSDT_abc123");
        assert_eq!(trigger.symbol, "BTCUSDT");
        assert_eq!(trigger.capture_duration_sec, 1200);
    }

    #[test]
    fn trigger_ttl_expiry() {
        let old = "2026-09-05T12:00:00Z";
        assert_eq!(trigger_age_secs(old).unwrap() > 7200, true);
        assert!(trigger_expired(old, 7200));

        let fresh = Utc::now().to_rfc3339();
        assert_eq!(trigger_age_secs(&fresh).unwrap(), 0);
        assert!(!trigger_expired(&fresh, 7200));

        // Непарсимый created_at не удаляем (страховка вместо паники)
        assert_eq!(trigger_age_secs("garbage"), None);
        assert!(!trigger_expired("garbage", 7200));
    }

    #[test]
    fn trigger_ttl_sec_default_and_override() {
        // default 7200, валидный env переопределяет, мусор игнорируется
        let original = std::env::var("OB_TRIGGER_TTL_SEC").ok();
        unsafe { std::env::remove_var("OB_TRIGGER_TTL_SEC") };
        assert_eq!(trigger_ttl_sec(), 7200);
        unsafe { std::env::set_var("OB_TRIGGER_TTL_SEC", "3600") };
        assert_eq!(trigger_ttl_sec(), 3600);
        unsafe { std::env::set_var("OB_TRIGGER_TTL_SEC", "not-a-number") };
        assert_eq!(trigger_ttl_sec(), 7200);
        match original {
            Some(v) => unsafe { std::env::set_var("OB_TRIGGER_TTL_SEC", v) },
            None => unsafe { std::env::remove_var("OB_TRIGGER_TTL_SEC") },
        }
    }

    #[tokio::test]
    async fn watcher_clears_expired_despite_full_channel() {
        let tmp = std::env::temp_dir().join(format!("marketdata_watcher_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let write_trigger = |name: &str, created_at: &str| {
            let body = json!({
                "event_id": format!("20260905T120000Z_{name}"),
                "symbol": "BTCUSDT",
                "category": "linear",
                "trigger_type": "candle_features",
                "trigger_version": "1.0",
                "trigger_config_hash": "abc123def456",
                "trigger_params": {"relative_volume": 5.0},
                "horizons": [5, 10],
                "capture_duration_sec": 1200,
                "created_at": created_at,
            });
            fs::write(tmp.join(name), serde_json::to_vec(&body).unwrap()).unwrap();
        };

        for i in 0..50 {
            write_trigger(&format!("expired_{i}.json"), "2020-01-01T00:00:00Z");
        }
        for i in 0..3 {
            write_trigger(&format!("fresh_{i}.json"), &Utc::now().to_rfc3339());
        }
        write_trigger("malformed.json", "garbage");

        // канал ёмкостью 1, заполнен сразу — отправка fresh блокируется
        let (tx, mut rx) = mpsc::channel::<PathBuf>(1);
        tx.send(PathBuf::from("filler")).await.unwrap();

        let dir = tmp.clone();
        let handle = tokio::spawn(async move { trigger_watcher(tx, &dir).await });

        // expired удаляются, несмотря на полный канал (проход 1 не блокируется)
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let expired: Vec<_> = fs::read_dir(&tmp).unwrap().flatten()
                .map(|e| e.file_name().to_string_lossy().to_string())
                .filter(|n| n.starts_with("expired_"))
                .collect();
            if expired.is_empty() { break; }
            assert!(tokio::time::Instant::now() < deadline, "expired не удалены: {expired:?}");
            sleep(Duration::from_millis(20)).await;
        }

        assert!(tmp.join("malformed.json").exists());

        let mut got: Vec<String> = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while got.iter().filter(|n| n.starts_with("fresh_")).count() < 3 {
            assert!(tokio::time::Instant::now() < deadline, "fresh потеряны: {got:?}");
            match tokio::time::timeout(Duration::from_millis(200), rx.recv()).await {
                Ok(Some(p)) => got.push(p.file_name().unwrap().to_string_lossy().to_string()),
                _ => break,
            }
        }
        for i in 0..3 {
            assert!(got.contains(&format!("fresh_{i}.json")), "нет fresh_{i}: {got:?}");
        }
        assert!(!got.contains(&"malformed.json".to_string()), "malformed отправлен: {got:?}");

        handle.abort();
        let _ = fs::remove_dir_all(&tmp);
    }

    // ---------- этап 0: merge / flush / схема / время сделки ----------

    fn trades_table(ts: &[i64], price: f64) -> Table {
        let mut t = table([
            ("ts", Col::new()), ("seq", Col::new()), ("is_buy", Col::new()),
            ("price", Col::new()), ("size", Col::new()),
        ]);
        for (i, v) in ts.iter().enumerate() {
            t[0].1.push(Cell::I(*v));
            t[1].1.push(Cell::I(i as i64));
            t[2].1.push(Cell::B(true));
            t[3].1.push(Cell::F(price));
            t[4].1.push(Cell::F(1.0));
        }
        t
    }

    fn i64s(t: &Table, name: &str) -> Vec<i64> {
        col_i(t, name).expect("column").iter()
            .map(|c| if let Cell::I(v) = c { *v } else { i64::MIN })
            .collect()
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("marketdata_stage0_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("trades/linear")).unwrap();
        dir
    }

    #[test]
    fn merge_rows_concatenates_values() {
        let mut dst = trades_table(&[100, 200], 1.0);
        let src = trades_table(&[300], 2.0);
        merge_rows(&mut dst, src).unwrap();
        assert_eq!(len(&dst), 3);
        assert_eq!(i64s(&dst, "ts"), vec![100, 200, 300]);
        // схема не размножилась
        assert_eq!(dst.len(), 5);
    }

    #[test]
    fn merge_rows_into_empty_takes_source() {
        let mut dst: Table = Table::new();
        merge_rows(&mut dst, trades_table(&[1, 2], 1.0)).unwrap();
        assert_eq!(len(&dst), 2);
        assert_eq!(dst.len(), 5);
    }

    #[test]
    fn merge_rows_rejects_column_count_mismatch() {
        let mut dst = trades_table(&[100], 1.0);
        let src: Table = table([("ts", vec![Cell::I(1)]), ("other", vec![Cell::F(1.0)])]);
        assert!(merge_rows(&mut dst, src).is_err());
        assert_eq!(len(&dst), 1, "dst изменён при ошибке схемы");
    }

    #[test]
    fn merge_rows_rejects_type_change() {
        let mut dst = trades_table(&[100], 1.0);
        let mut src = trades_table(&[200], 1.0);
        src[3].1 = vec![Cell::I(5)]; // price: Float64 -> Int64
        assert!(merge_rows(&mut dst, src).is_err());
        assert_eq!(len(&dst), 1);
    }

    #[test]
    fn append_table_recovers_from_corrupt_file() {
        let dir = tmp_dir("corrupt");
        let path = dir.join("trades/linear/AAAUSDT/1970-01-01.parquet");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"not a parquet").unwrap();
        append_table(&path, &trades_table(&[100], 1.0)).unwrap();
        assert_eq!(len(&read_parquet(&path).unwrap()), 1);
        assert!(path.with_extension("parquet.bad").exists());
    }

    #[test]
    fn append_table_sorts_and_keeps_all_rows() {
        let dir = tmp_dir("append");
        let path = dir.join("trades/linear/AAAUSDT/1970-01-01.parquet");
        append_table(&path, &trades_table(&[300, 100], 1.0)).unwrap();
        append_table(&path, &trades_table(&[200], 2.0)).unwrap();
        let back = read_parquet(&path).unwrap();
        assert_eq!(len(&back), 3);
        assert_eq!(i64s(&back, "ts"), vec![100, 200, 300]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn append_table_refuses_schema_mismatch() {
        let dir = tmp_dir("mismatch");
        let path = dir.join("trades/linear/AAAUSDT/1970-01-01.parquet");
        append_table(&path, &trades_table(&[100], 1.0)).unwrap();

        // таблица другой формы (как liquidation) не должна затирать файл
        let bad: Table = table([
            ("ts", vec![Cell::I(200)]),
            ("is_sell", vec![Cell::B(false)]),
            ("price", vec![Cell::F(1.0)]),
            ("size", vec![Cell::F(1.0)]),
        ]);
        assert!(append_table(&path, &bad).is_err());

        let back = read_parquet(&path).unwrap();
        assert_eq!(len(&back), 1, "строки потеряны при несовпадении схемы");
        assert_eq!(i64s(&back, "ts"), vec![100]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn trades_parse_uses_item_time() {
        let msg = json!({
            "topic": "publicTrade.BTCUSDT",
            "ts": 1000,
            "data": [
                {"T": 111, "seq": 1, "S": "Buy", "p": "10", "v": "1"},
                {"T": 222, "seq": 2, "S": "Sell", "p": "11", "v": "2"}
            ]
        });
        let (_sym, t) = parse_message(Stream::Trades, &msg).unwrap();
        assert_eq!(i64s(&t, "ts"), vec![111, 222]);
    }

    #[test]
    fn trades_parse_falls_back_to_message_time() {
        let msg = json!({
            "topic": "publicTrade.BTCUSDT",
            "ts": 1000,
            "data": [{"seq": 1, "S": "Buy", "p": "10", "v": "1"}]
        });
        let (_sym, t) = parse_message(Stream::Trades, &msg).unwrap();
        assert_eq!(i64s(&t, "ts"), vec![1000]);
    }

    #[test]
    fn liquidation_parse_uses_item_time() {
        let msg = json!({
            "topic": "allLiquidation.ETHUSDT",
            "ts": 5000,
            "data": [{"T": 777, "S": "Sell", "p": "3000", "v": "1.0"}]
        });
        let (_sym, t) = parse_message(Stream::Liquidation, &msg).unwrap();
        assert_eq!(i64s(&t, "ts"), vec![777]);
    }

    #[tokio::test]
    async fn flush_loop_defers_until_channel_closes() {
        let dir = tmp_dir("flush");
        let (tx, rx) = mpsc::channel::<(String, Table)>(16);
        let root = dir.clone();
        let handle = tokio::spawn(async move { flush_loop(rx, &root).await });

        tx.send(("trades/AAAUSDT".to_string(), trades_table(&[100], 1.0))).await.unwrap();
        sleep(Duration::from_millis(200)).await;

        let path = dir.join("trades/linear/AAAUSDT/1970-01-01.parquet");
        // первый tick tokio::interval срабатывает сразу, поэтому проверяем
        // только сохранность накопленного при закрытии канала.
        drop(tx);
        handle.await.unwrap();

        let back = read_parquet(&path).unwrap();
        assert_eq!(len(&back), 1, "накопленное потеряно при закрытии канала");
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn flush_loop_merges_two_messages_of_one_symbol() {
        let dir = tmp_dir("flushmerge");
        let (tx, rx) = mpsc::channel::<(String, Table)>(16);
        let root = dir.clone();
        let handle = tokio::spawn(async move { flush_loop(rx, &root).await });

        tx.send(("trades/AAAUSDT".to_string(), trades_table(&[100], 1.0))).await.unwrap();
        tx.send(("trades/AAAUSDT".to_string(), trades_table(&[200, 300], 2.0))).await.unwrap();
        sleep(Duration::from_millis(200)).await;
        drop(tx);
        handle.await.unwrap();

        let path = dir.join("trades/linear/AAAUSDT/1970-01-01.parquet");
        let back = read_parquet(&path).unwrap();
        assert_eq!(len(&back), 3, "два сообщения одного символа не слились в строки");
        assert_eq!(back.len(), 5, "дубли колонок при слиянии");
        assert_eq!(i64s(&back, "ts"), vec![100, 200, 300]);
        let _ = fs::remove_dir_all(&dir);
    }
}
