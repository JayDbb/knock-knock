const recordButton = document.querySelector("#record");
const statusLine = document.querySelector("#status");
const result = document.querySelector("#result");
const label = document.querySelector("#label");
const detail = document.querySelector("#detail");

const MAX_SECONDS = 30;

let ready = false;
let recording = false;
let chunks = [];
let startedAt = 0;
let timerId = 0;
let audioContext = null;
let sourceNode = null;
let processor = null;
let mute = null;
let stream = null;

function setState(state) {
  recordButton.dataset.state = state;
  recordButton.setAttribute("aria-pressed", state === "recording" ? "true" : "false");
  recordButton.disabled = state === "waiting" || state === "working" || !ready;
}

function setStatus(text) {
  statusLine.textContent = text;
}

function hideResult() {
  result.hidden = true;
}

function showResult(body) {
  label.textContent = body.label;
  const probability = Number(body.probability ?? body.score);
  const cutoff = Number(body.threshold);
  const percent = (value) => `${(value * 100).toFixed(1)}%`;
  detail.textContent = `${percent(probability)}`;
  result.hidden = false;
}

function formatTime(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(whole / 60);
  const remain = String(whole % 60).padStart(2, "0");
  return `${minutes}:${remain}`;
}

async function refreshStatus() {
  if (recording || recordButton.dataset.state === "working") return;
  try {
    const response = await fetch("/api/status");
    const body = await response.json();
    if (!body.ready) {
      ready = false;
      setState("waiting");
      setStatus(body.message);
      return;
    }
    const woke = !ready;
    ready = true;
    recordButton.disabled = false;
    if (woke) {
      setState("idle");
      if (result.hidden) setStatus("Tap to listen");
    }
  } catch {
    ready = false;
    setState("waiting");
    setStatus("The server is not responding.");
  }
}

function mergeSamples(parts) {
  const length = parts.reduce((total, part) => total + part.length, 0);
  const samples = new Float32Array(length);
  let offset = 0;
  for (const part of parts) {
    samples.set(part, offset);
    offset += part.length;
  }
  return samples;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const write = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };

  write(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1, offset += 2) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function stopTracks() {
  if (processor) processor.onaudioprocess = null;
  if (sourceNode) sourceNode.disconnect();
  if (processor) processor.disconnect();
  if (mute) mute.disconnect();
  if (stream) stream.getTracks().forEach((track) => track.stop());
  if (audioContext) audioContext.close();
  processor = null;
  sourceNode = null;
  mute = null;
  stream = null;
  audioContext = null;
}

async function startRecording() {
  hideResult();
  chunks = [];
  stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  audioContext = new AudioContext();
  await audioContext.resume();
  sourceNode = audioContext.createMediaStreamSource(stream);
  processor = audioContext.createScriptProcessor(4096, 1, 1);
  mute = audioContext.createGain();
  mute.gain.value = 0;
  processor.onaudioprocess = (event) => {
    if (!recording) return;
    chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
  };
  sourceNode.connect(processor);
  processor.connect(mute);
  mute.connect(audioContext.destination);

  recording = true;
  startedAt = performance.now();
  setState("recording");
  setStatus(formatTime(0));
  timerId = window.setInterval(() => {
    const elapsed = (performance.now() - startedAt) / 1000;
    setStatus(formatTime(elapsed));
    if (elapsed >= MAX_SECONDS) finishRecording();
  }, 200);
}

async function finishRecording() {
  if (!recording) return;
  recording = false;
  window.clearInterval(timerId);
  setState("working");
  setStatus("Checking");
  const sampleRate = audioContext ? audioContext.sampleRate : 48000;
  const samples = mergeSamples(chunks);
  stopTracks();
  chunks = [];

  if (samples.length < sampleRate * 0.3) {
    setState("idle");
    setStatus("Hold it a little longer, then tap again.");
    return;
  }

  setState("working");
  setStatus("Checking");

  const body = new FormData();
  body.append("audio", encodeWav(samples, sampleRate), "recording.wav");

  try {
    const response = await fetch("/api/classify", { method: "POST", body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Could not classify that recording.");
    showResult(payload);
    setState("idle");
    setStatus("Tap to try another");
  } catch (error) {
    setState(ready ? "idle" : "waiting");
    setStatus(error.message || "Could not classify that recording.");
  }
}

recordButton.addEventListener("click", async () => {
  if (!ready || recordButton.dataset.state === "working") return;
  if (recording) {
    finishRecording();
    return;
  }
  try {
    await startRecording();
  } catch {
    setState(ready ? "idle" : "waiting");
    setStatus("The microphone is unavailable.");
  }
});

refreshStatus();
window.setInterval(refreshStatus, 2000);
