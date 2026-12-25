//! Лёгкая трансляция live-событий из коллекторов в Python по Unix-сокету.
//!
//! Формат: одна JSON-строка на сообщение. Если Python-приёмник не запущен,
//! сообщения молча отбрасываются; коллекторы и parquet-запись не страдают.

use std::env;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::sync::mpsc::{sync_channel, RecvTimeoutError, SyncSender};
use std::thread;
use std::time::Duration;

#[derive(Clone)]
pub struct LiveEmitter {
    tx: Option<SyncSender<String>>,
}

impl LiveEmitter {
    pub fn disabled() -> Self {
        Self { tx: None }
    }

    pub fn spawn_default() -> Self {
        if env::var("SCALP_LIVE_DISABLE").ok().as_deref() == Some("1") {
            return Self::disabled();
        }
        let path = env::var("SCALP_LIVE_SOCK").unwrap_or_else(|_| "/tmp/scalp_live.sock".to_string());
        let (tx, rx) = sync_channel::<String>(4096);
        let spawned = thread::Builder::new()
            .name("scalp-live".to_string())
            .spawn(move || {
                let mut stream: Option<UnixStream> = None;
                loop {
                    if stream.is_none() {
                        match UnixStream::connect(&path) {
                            Ok(s) => {
                                let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
                                stream = Some(s);
                            }
                            Err(_) => {
                                // нет приёмника: дренируем очередь, чтобы не копить старьё
                                while rx.try_recv().is_ok() {}
                                thread::sleep(Duration::from_millis(200));
                                continue;
                            }
                        }
                    }
                    match rx.recv_timeout(Duration::from_millis(200)) {
                        Ok(line) => {
                            if let Some(s) = stream.as_mut() {
                                let ok = s
                                    .write_all(line.as_bytes())
                                    .and_then(|_| s.write_all(b"\n"))
                                    .and_then(|_| s.flush());
                                if ok.is_err() {
                                    stream = None;
                                }
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
            });
        if spawned.is_err() {
            return Self::disabled();
        }
        Self { tx: Some(tx) }
    }

    pub fn emit(&self, line: String) {
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(line);
        }
    }
}
