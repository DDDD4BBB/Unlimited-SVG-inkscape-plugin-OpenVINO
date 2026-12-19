use std::{
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};

use crate::native::Adapter;

pub type Sample = (f64, String, u64, u64);

pub struct Monitor {
    stage: Arc<Mutex<String>>,
    stop: mpsc::Sender<()>,
    thread: JoinHandle<Result<Vec<Sample>>>,
}

impl Monitor {
    pub fn new() -> Result<Self> {
        let stage = Arc::new(Mutex::new("init".to_owned()));
        let thread_stage = stage.clone();
        let (stop, receiver) = mpsc::channel();
        let (ready, initialized) = mpsc::sync_channel(0);
        let thread = thread::spawn(move || {
            let adapter = Adapter::open();
            ready.send(adapter.as_ref().map(|_| ()).map_err(ToString::to_string))?;
            let adapter = adapter?;
            let start = Instant::now();
            let mut samples = Vec::new();
            loop {
                let stage = thread_stage
                    .lock()
                    .map_err(|_| anyhow!("DXGI stage lock"))?
                    .clone();
                let (local, nonlocal) = adapter.sample()?;
                samples.push((start.elapsed().as_secs_f64(), stage, local, nonlocal));
                if !matches!(
                    receiver.recv_timeout(Duration::from_millis(50)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
            Ok(samples)
        });
        initialized.recv()?.map_err(|e| anyhow!(e))?;
        Ok(Self {
            stage,
            stop,
            thread,
        })
    }

    pub fn stage(&self, name: &str) -> Result<()> {
        *self.stage.lock().map_err(|_| anyhow!("DXGI stage lock"))? = name.to_owned();
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<Sample>> {
        let _ = self.stop.send(());
        self.thread
            .join()
            .map_err(|_| anyhow!("DXGI sampling thread panicked"))?
    }
}
