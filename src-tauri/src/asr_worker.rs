//! Meeting inference runs outside the UI process so cancellation can terminate
//! native inference even while a backend is blocked inside a kernel.

use crate::asr::{self, Caches, Engine, PiecePart};
use crate::{parakeet, stt};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

const FLAG: &str = "--meeting-asr-worker";
const RESPONSE_PREFIX: &str = "meeting-asr-result:";
const CANCEL_POLL: Duration = Duration::from_millis(10);
const CANCELLED: &str = "transcription paused";

#[derive(Serialize, Deserialize)]
enum Model {
    Whisper(PathBuf),
    Parakeet(PathBuf),
    Qwen3Asr(PathBuf),
    Cohere(PathBuf),
    Moonshine(PathBuf),
    LocalLlm(PathBuf),
    Diarizer(PathBuf),
    Embedder(PathBuf),
}

impl Model {
    fn from_engine(engine: &Engine) -> Self {
        match engine {
            Engine::Whisper(path) => Self::Whisper(path.clone()),
            Engine::Parakeet(path) => Self::Parakeet(path.clone()),
            Engine::Qwen3Asr(path) => Self::Qwen3Asr(path.clone()),
            Engine::Cohere(path) => Self::Cohere(path.clone()),
            Engine::Moonshine(model) => Self::Moonshine(model.dir.clone()),
            #[cfg(feature = "automation")]
            Engine::Fixture(_) => unreachable!("fixtures are handled in process"),
        }
    }
}

#[derive(Serialize, Deserialize)]
enum Job {
    Pieces(Vec<Vec<f32>>),
    Preview(Vec<f32>),
    Words(Vec<f32>),
    Detect(Vec<f32>),
    Polish(Vec<(String, String)>, serde_json::Value),
    Embed(Option<Vec<f32>>),
    Speakers {
        wav: PathBuf,
        end_ms: i64,
        embedding: Option<PathBuf>,
        identity: Option<PathBuf>,
        count: Option<usize>,
    },
}

#[derive(Serialize, Deserialize)]
struct Request {
    model: Model,
    job: Job,
    language: Option<String>,
    prompt: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Word(i64, i64, String);

impl From<parakeet::Word> for Word {
    fn from(word: parakeet::Word) -> Self {
        Self(word.start_ms, word.end_ms, word.text)
    }
}

impl From<Word> for parakeet::Word {
    fn from(Word(start_ms, end_ms, text): Word) -> Self {
        Self {
            start_ms,
            end_ms,
            text,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Part {
    piece: usize,
    start_ms: i64,
    end_ms: i64,
    text: String,
    words: Vec<Word>,
}

impl From<PiecePart> for Part {
    fn from(part: PiecePart) -> Self {
        Self {
            piece: part.piece,
            start_ms: part.start_ms,
            end_ms: part.end_ms,
            text: part.text,
            words: part.words.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<Part> for PiecePart {
    fn from(part: Part) -> Self {
        Self {
            piece: part.piece,
            start_ms: part.start_ms,
            end_ms: part.end_ms,
            text: part.text,
            words: part.words.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(Serialize, Deserialize)]
enum Output {
    Pieces(Vec<Part>),
    Preview(String),
    Words(Vec<Word>),
    Language(Option<String>),
    Edits(serde_json::Value),
    Turns(Vec<crate::speakers::SpeakerTurn>),
    Embedding(Option<Vec<f32>>),
}

type Response = Result<Output, String>;
type ExchangeResult = Result<Response, String>;
type PendingRequest = (Request, mpsc::Sender<ExchangeResult>);

fn exchange(
    input: &mut impl Write,
    output: &mut impl BufRead,
    request: &Request,
) -> ExchangeResult {
    serde_json::to_writer(&mut *input, request).map_err(|err| err.to_string())?;
    writeln!(input)
        .and_then(|_| input.flush())
        .map_err(|err| err.to_string())?;
    let mut line = String::new();
    loop {
        if output.read_line(&mut line).map_err(|err| err.to_string())? == 0 {
            return Err("meeting speech worker exited".into());
        }
        // Some native backends log to stdout. Match our frame marker even
        // when a native log message omitted its terminating newline.
        if let Some((_, payload)) = line.split_once(RESPONSE_PREFIX) {
            return serde_json::from_str(payload).map_err(|err| err.to_string());
        }
        line.clear();
    }
}

struct Process {
    child: Child,
    requests: mpsc::Sender<PendingRequest>,
}

impl Process {
    fn spawn(mut command: Command) -> Result<Self, String> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|err| err.to_string())?;
        let mut input = io::BufWriter::new(child.stdin.take().unwrap());
        let mut output = BufReader::new(child.stdout.take().unwrap());
        let (requests, queue) = mpsc::channel::<PendingRequest>();
        let process = Self { child, requests };
        // Pipe reads and writes can both block. Keep them off the thread
        // observing cancellation, which retains sole ownership of Child.
        thread::Builder::new()
            .name("meeting-asr-io".into())
            .spawn(move || {
                for (request, reply) in queue {
                    let result = exchange(&mut input, &mut output, &request);
                    let broken = result.is_err();
                    if reply.send(result).is_err() || broken {
                        break;
                    }
                }
            })
            .map_err(|err| err.to_string())?;
        Ok(process)
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
pub(crate) struct Worker {
    process: Option<Process>,
}

fn samples_for_wire(samples: &[f32]) -> Vec<f32> {
    // JSON has no representation for non-finite samples. Treat them as silence.
    samples
        .iter()
        .map(|&sample| if sample.is_finite() { sample } else { 0.0 })
        .collect()
}

impl Worker {
    fn request(&mut self, request: Request, cancel: &AtomicBool) -> Response {
        // Optional stages have their own deadlines. The meeting watchdog
        // supervises speech calls; it cannot cancel this independent queue.
        let limit = match &request.job {
            Job::Embed(_) => Some(Duration::from_secs(15)),
            Job::Polish(..) => Some(Duration::from_secs(180)),
            Job::Speakers { end_ms, .. } => {
                Some(Duration::from_secs(120 + end_ms.unsigned_abs() / 10000))
            }
            _ => None,
        };
        self.request_with_deadline(request, cancel, limit)
    }

    fn request_with_deadline(
        &mut self,
        request: Request,
        cancel: &AtomicBool,
        limit: Option<Duration>,
    ) -> Response {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.into());
        }
        let result = self.request_inner(request, cancel, limit);
        match result {
            Ok(response) => response,
            Err(err) => {
                self.process = None;
                Err(err)
            }
        }
    }

    fn request_inner(
        &mut self,
        request: Request,
        cancel: &AtomicBool,
        limit: Option<Duration>,
    ) -> ExchangeResult {
        if self.process.is_none() {
            let mut command = Command::new(std::env::current_exe().map_err(|err| err.to_string())?);
            command.arg(FLAG);
            self.process = Some(Process::spawn(command)?);
        }
        let started = std::time::Instant::now();
        let (reply, response) = mpsc::channel();
        self.process
            .as_ref()
            .unwrap()
            .requests
            .send((request, reply))
            .map_err(|_| "meeting speech worker disconnected".to_string())?;
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.into());
            }
            if limit.is_some_and(|limit| started.elapsed() > limit) {
                return Err("Model did not finish within the stage deadline.".into());
            }
            match response.recv_timeout(CANCEL_POLL) {
                Ok(result) if !cancel.load(Ordering::Relaxed) => return result,
                Ok(_) => return Err(CANCELLED.into()),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("meeting speech worker disconnected".into());
                }
            }
        }
    }

    pub fn polish(
        &mut self,
        path: &std::path::Path,
        messages: &[(&str, String)],
        schema: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let request = Request {
            model: Model::LocalLlm(path.to_owned()),
            job: Job::Polish(
                messages
                    .iter()
                    .map(|(role, text)| (role.to_string(), text.clone()))
                    .collect(),
                schema,
            ),
            language: None,
            prompt: None,
        };
        match self.request(request, &AtomicBool::new(false))? {
            Output::Edits(value) => Ok(value),
            _ => Err("Invalid polish result".into()),
        }
    }

    pub fn embedding(
        &mut self,
        path: &Path,
        samples: Option<&[f32]>,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<f32>>, String> {
        let request = Request {
            model: Model::Embedder(path.to_owned()),
            job: Job::Embed(samples.map(samples_for_wire)),
            language: None,
            prompt: None,
        };
        match self.request(request, cancel)? {
            Output::Embedding(value) => Ok(value),
            _ => Err("Invalid embedding result".into()),
        }
    }

    pub fn speakers(
        &mut self,
        path: &std::path::Path,
        wav: &std::path::Path,
        end_ms: i64,
        embedding: Option<&std::path::Path>,
        identity: Option<&Path>,
        count: Option<usize>,
    ) -> Result<Vec<crate::speakers::SpeakerTurn>, String> {
        let request = Request {
            model: Model::Diarizer(path.to_owned()),
            job: Job::Speakers {
                wav: wav.to_owned(),
                end_ms,
                embedding: embedding.map(Into::into),
                identity: identity.map(Into::into),
                count,
            },
            language: None,
            prompt: None,
        };
        match self.request(request, &AtomicBool::new(false))? {
            Output::Turns(turns) => Ok(turns),
            _ => Err("Invalid speaker result".into()),
        }
    }

    pub fn transcribe_pieces(
        &mut self,
        engine: &mut Engine,
        pieces: &[&[f32]],
        language: Option<&str>,
        prompt: Option<&str>,
        cancel: Arc<AtomicBool>,
    ) -> Result<Vec<PiecePart>, String> {
        #[cfg(feature = "automation")]
        if matches!(engine, Engine::Fixture(_)) {
            return asr::transcribe_pieces(
                LocalCaches::default().borrow(),
                engine,
                pieces,
                language,
                prompt,
                cancel,
            );
        }
        if pieces.is_empty() {
            return Ok(Vec::new());
        }
        let request = Request {
            model: Model::from_engine(engine),
            job: Job::Pieces(pieces.iter().map(|piece| samples_for_wire(piece)).collect()),
            language: language.map(str::to_owned),
            prompt: prompt.map(str::to_owned),
        };
        match self.request(request, &cancel)? {
            Output::Pieces(parts) => Ok(parts.into_iter().map(Into::into).collect()),
            _ => Err("unexpected meeting speech worker response".into()),
        }
    }

    pub fn transcribe_preview(
        &mut self,
        engine: &mut Engine,
        samples: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
        stop: Arc<AtomicBool>,
    ) -> Result<String, String> {
        #[cfg(feature = "automation")]
        if matches!(engine, Engine::Fixture(_)) {
            return asr::transcribe_preview(
                LocalCaches::default().borrow(),
                engine,
                samples,
                language,
                initial_prompt,
                stop,
            );
        }
        let request = Request {
            model: Model::from_engine(engine),
            job: Job::Preview(samples_for_wire(samples)),
            language: language.map(str::to_owned),
            prompt: initial_prompt.map(str::to_owned),
        };
        match self.request(request, &stop)? {
            Output::Preview(text) => Ok(text),
            _ => Err("unexpected meeting speech worker response".into()),
        }
    }

    pub fn preview_words(
        &mut self,
        engine: &mut Engine,
        samples: &[f32],
        stop: Arc<AtomicBool>,
    ) -> Result<Vec<parakeet::Word>, String> {
        if !engine.times_words() {
            return Err("this speech model does not time its words".into());
        }
        let request = Request {
            model: Model::from_engine(engine),
            job: Job::Words(samples_for_wire(samples)),
            language: None,
            prompt: None,
        };
        match self.request(request, &stop)? {
            Output::Words(words) => Ok(words.into_iter().map(Into::into).collect()),
            _ => Err("unexpected meeting speech worker response".into()),
        }
    }

    pub fn detect_language(
        &mut self,
        path: &Path,
        qwen: bool,
        samples: &[f32],
        cancel: Arc<AtomicBool>,
    ) -> Result<Option<String>, String> {
        let model = if qwen {
            Model::Qwen3Asr(path.to_owned())
        } else {
            Model::Whisper(path.to_owned())
        };
        let request = Request {
            model,
            job: Job::Detect(samples_for_wire(samples)),
            language: None,
            prompt: None,
        };
        match self.request(request, &cancel)? {
            Output::Language(language) => Ok(language),
            _ => Err("unexpected meeting speech worker response".into()),
        }
    }
}

#[derive(Default)]
struct LocalCaches {
    stt: stt::SttState,
    parakeet: parakeet::ParakeetState,
}

impl LocalCaches {
    fn borrow(&self) -> Caches<'_> {
        Caches {
            stt: &self.stt,
            parakeet: &self.parakeet,
        }
    }
}

#[derive(Default)]
struct Inference {
    caches: LocalCaches,
    moonshine: Option<Engine>,
    embedder: Option<(PathBuf, crate::speakers::Embedder)>,
    llm: crate::llm::LlmState,
}

impl Inference {
    fn run(&mut self, request: Request) -> Response {
        let Request {
            model,
            job,
            language,
            prompt,
        } = request;
        if let Job::Polish(messages, schema) = job {
            let Model::LocalLlm(path) = model else {
                return Err("Expected local model".into());
            };
            let borrowed = messages
                .iter()
                .map(|(role, text)| (role.as_str(), text.clone()))
                .collect::<Vec<_>>();
            return crate::llm::chat_json(
                &self.llm,
                &crate::llm::Model::Local(path),
                &borrowed,
                &schema,
                2500,
            )
            .map(Output::Edits);
        }
        if let Job::Embed(samples) = job {
            let Model::Embedder(path) = model else {
                return Err("Expected embedding model".into());
            };
            if !matches!(&self.embedder, Some((loaded, _)) if *loaded == path) {
                self.embedder = Some((path.clone(), crate::speakers::Embedder::new(&path)?));
            }
            let (_, embedder) = self.embedder.as_mut().unwrap();
            return Ok(Output::Embedding(
                samples.and_then(|samples| embedder.embed(&samples)),
            ));
        }
        if let Job::Speakers {
            wav,
            end_ms,
            embedding,
            identity,
            count,
        } = job
        {
            let Model::Diarizer(path) = model else {
                return Err("Expected speaker model".into());
            };
            use crate::speakers;
            if end_ms <= speakers::DIARIZATION_WINDOW_MS {
                let samples = crate::audio_store::read_range(&wav, 0, end_ms)?;
                return match embedding {
                    Some(ep) => speakers::diarize_pyannote(&path, &ep, &samples, count),
                    None => speakers::diarize_sortformer(&path, &samples),
                }
                .map(Output::Turns);
            }
            let mut identity = identity
                .as_deref()
                .and_then(|path| speakers::Embedder::new(path).ok());
            let threshold = identity
                .as_ref()
                .map(|model| model.params().offline)
                .unwrap_or(1.0);
            let read = |start, end| crate::audio_store::read_range(&wav, start, end);
            let embed = |samples: &[f32]| identity.as_mut().and_then(|model| model.embed(samples));
            let turns = if let Some(ep) = embedding {
                // A window can contain only a subset of the meeting's speakers.
                let mut model = speakers::load_pyannote(&path, &ep, None)?;
                speakers::diarize_windows(
                    end_ms,
                    read,
                    |pcm| speakers::run_pyannote(&mut model, pcm),
                    embed,
                    threshold,
                )
                .and_then(|turns| {
                    let actual = turns.iter().map(|turn| turn.speaker + 1).max().unwrap_or(0);
                    if count.is_some_and(|requested| requested > 0 && requested != actual) {
                        return Err(
                            "Windowed Pyannote did not find the requested speaker count".into()
                        );
                    }
                    Ok(turns)
                })
            } else {
                let model = speakers::load_sortformer(&path)?;
                speakers::diarize_windows(
                    end_ms,
                    read,
                    |pcm| speakers::run_sortformer(&model, pcm),
                    embed,
                    threshold,
                )
            };
            return turns.map(Output::Turns);
        }
        let caches = self.caches.borrow();
        if let Job::Detect(samples) = job {
            return match model {
                Model::Whisper(path) => stt::detect_language(caches.stt, &path, &samples),
                Model::Qwen3Asr(path) => caches
                    .parakeet
                    .transcribe_with(&path, &samples, None, None, None)
                    .map(|output| output.language),
                _ => Err("unsupported meeting language detector".into()),
            }
            .map(Output::Language);
        }
        let mut engine;
        let engine = match model {
            Model::Moonshine(path) => {
                if !matches!(&self.moonshine, Some(Engine::Moonshine(model)) if model.dir == path) {
                    self.moonshine = Some(Engine::Moonshine(asr::Moonshine::new(&path)));
                }
                self.moonshine.as_mut().unwrap()
            }
            model => {
                engine = match model {
                    Model::Whisper(path) => Engine::Whisper(path),
                    Model::Parakeet(path) => Engine::Parakeet(path),
                    Model::Qwen3Asr(path) => Engine::Qwen3Asr(path),
                    Model::Cohere(path) => Engine::Cohere(path),
                    Model::LocalLlm(_) | Model::Diarizer(_) | Model::Embedder(_) => {
                        return Err("Expected speech model".into())
                    }
                    Model::Moonshine(_) => unreachable!(),
                };
                &mut engine
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        match job {
            Job::Pieces(pieces) => {
                let pieces: Vec<_> = pieces.iter().map(Vec::as_slice).collect();
                asr::transcribe_pieces(
                    caches,
                    engine,
                    &pieces,
                    language.as_deref(),
                    prompt.as_deref(),
                    stop,
                )
                .map(|parts| Output::Pieces(parts.into_iter().map(Into::into).collect()))
            }
            Job::Preview(samples) => asr::transcribe_preview(
                caches,
                engine,
                &samples,
                language.as_deref(),
                prompt.as_deref(),
                stop,
            )
            .map(Output::Preview),
            Job::Words(samples) => asr::preview_words(caches, engine, &samples, stop)
                .map(|words| Output::Words(words.into_iter().map(Into::into).collect())),
            Job::Detect(_) | Job::Polish(..) | Job::Speakers { .. } | Job::Embed(_) => {
                unreachable!()
            }
        }
    }
}

fn serve() -> io::Result<()> {
    let mut inference = Inference::default();
    for line in io::stdin().lock().lines() {
        let response = match serde_json::from_str(&line?) {
            Ok(request) => inference.run(request),
            Err(err) => Err(err.to_string()),
        };
        // Buffer the whole response before locking stdout so that slow
        // inference and serialization never hold the global stdout lock.
        let mut frame = RESPONSE_PREFIX.as_bytes().to_vec();
        serde_json::to_writer(&mut frame, &response)?;
        frame.push(b'\n');
        let mut output = io::stdout().lock();
        output.write_all(&frame)?;
        output.flush()?;
    }
    Ok(())
}

pub fn dispatch() -> Option<i32> {
    if std::env::args_os().nth(1).as_deref() != Some(std::ffi::OsStr::new(FLAG)) {
        return None;
    }
    Some(match serve() {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("meeting speech worker: {err}");
            1
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words_request() -> Request {
        Request {
            model: Model::Parakeet("unused-model".into()),
            job: Job::Words(vec![0.0; 1600]),
            language: None,
            prompt: None,
        }
    }

    #[test]
    fn silent_words_round_trip_without_model() {
        let request = serde_json::to_vec(&words_request()).unwrap();
        let response = Inference::default().run(serde_json::from_slice(&request).unwrap());
        let response = serde_json::to_vec(&response).unwrap();
        assert!(
            matches!(serde_json::from_slice::<Response>(&response).unwrap(),
            Ok(Output::Words(words)) if words.is_empty())
        );
    }

    #[cfg(unix)]
    #[test]
    fn timed_out_embedding_discards_worker() {
        let mut blocked = Command::new("sh");
        blocked.args(["-c", "exec sleep 30"]);
        let mut worker = Worker {
            process: Some(Process::spawn(blocked).unwrap()),
        };
        let request = Request {
            model: Model::Embedder("unused-model".into()),
            job: Job::Embed(None),
            language: None,
            prompt: None,
        };
        let result = worker.request_with_deadline(
            request,
            &AtomicBool::new(false),
            Some(Duration::from_millis(50)),
        );
        assert!(matches!(result, Err(error) if error.contains("deadline")));
        assert!(worker.process.is_none());
    }

    #[cfg(unix)]
    #[test]
    fn cancels_blocked_child_and_uses_replacement() {
        let mut blocked = Command::new("sh");
        blocked.args(["-c", "exec sleep 30"]);
        let mut worker = Worker {
            process: Some(Process::spawn(blocked).unwrap()),
        };
        let pid = worker.process.as_ref().unwrap().child.id();
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = cancel.clone();
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            signal.store(true, Ordering::Relaxed);
        });
        let start = std::time::Instant::now();
        assert!(matches!(worker.request(words_request(), &cancel), Err(err) if err == CANCELLED));
        trigger.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(3));
        assert!(worker.process.is_none());
        assert!(!Command::new("sh")
            .args(["-c", &format!("kill -0 {pid} 2>/dev/null")])
            .status()
            .unwrap()
            .success());

        let mut replacement = Command::new("sh");
        replacement.args(["-c", r#"while IFS= read -r line; do printf '%s\n' 'meeting-asr-result:{"Ok":{"Words":[]}}'; done"#]);
        worker.process = Some(Process::spawn(replacement).unwrap());
        let cancel = AtomicBool::new(false);
        let pid = worker.process.as_ref().unwrap().child.id();
        for _ in 0..2 {
            assert!(
                matches!(worker.request(words_request(), &cancel), Ok(Output::Words(words)) if words.is_empty())
            );
            assert_eq!(worker.process.as_ref().unwrap().child.id(), pid);
        }
    }
}
