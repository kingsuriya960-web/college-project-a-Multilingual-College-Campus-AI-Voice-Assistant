const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const store = {
  voice: localStorage.getItem('campus-voice') || 'Female',
  state: 'idle',
};

/* ---------------- views ---------------- */
function showView(name) {
  $$('.view').forEach((view) => view.classList.toggle('is-active', view.id === `view-${name}`));
  $$('.nav-item').forEach((item) => item.classList.toggle('is-active', item.dataset.view === name));
  if (name === 'settings') refreshStatus();
  if (name === 'voice') requestAnimationFrame(() => window.CampusOrb?.resize());
  if (name !== 'voice') stopRecording({ silent: true });
}

$$('[data-view]').forEach((btn) => btn.addEventListener('click', () => showView(btn.dataset.view)));

/* ---------------- toast ---------------- */
let toastTimer;
function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.classList.add('is-on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('is-on'), 3200);
}

/* ---------------- chat ---------------- */
const thread = $('#thread');
const composer = $('.composer');
const input = $('#composer-input');

function bubble(role, text, meta) {
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;
  const body = document.createElement('div');
  body.className = 'bubble';
  body.textContent = text;
  if (meta) {
    const span = document.createElement('span');
    span.className = 'meta';
    span.textContent = meta;
    body.appendChild(span);
  }
  if (role === 'assistant') {
    const avatar = document.createElement('span');
    avatar.className = 'avatar assistant-avatar';
    wrap.append(avatar, body);
  } else {
    wrap.append(body);
  }
  thread.appendChild(wrap);
  thread.scrollTop = thread.scrollHeight;
  return body;
}

function typingBubble() {
  const body = bubble('assistant', '');
  body.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  return body.parentElement;
}

async function sendText(text) {
  if (!text.trim()) return;
  bubble('user', text);
  input.value = '';
  composer.classList.remove('has-text');
  const pending = typingBubble();

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, voice: store.voice }),
    });
    const data = await response.json();
    pending.remove();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    bubble('assistant', data.reply, `${data.language} · ${data.latency}s`);
    playReply(data.audio_url);
  } catch (error) {
    pending.remove();
    bubble('assistant', `I could not answer that: ${error.message}`);
  }
}

$('#composer-send').addEventListener('click', () => sendText(input.value));
input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter') sendText(input.value);
});
input.addEventListener('input', () => composer.classList.toggle('has-text', input.value.length > 0));
$('#composer-mic').addEventListener('click', () => { showView('voice'); startRecording(); });
$('#attach').addEventListener('click', () => { showView('voice'); startRecording(); });
$('#new-chat').addEventListener('click', () => {
  thread.innerHTML = '';
  bubble('assistant', "Fresh start. What would you like to know?");
});

/* ---------------- audio playback ---------------- */
const audioEl = $('#voice-audio');
let outputCtx = null;
let outputAnalyser = null;
let outputData = null;
let outputLoop = 0;

function playReply(url) {
  if (!url) return;
  audioEl.src = url;
  audioEl.play().catch(() => {});
}

audioEl.addEventListener('play', () => {
  if (!outputCtx) {
    outputCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = outputCtx.createMediaElementSource(audioEl);
    outputAnalyser = outputCtx.createAnalyser();
    outputAnalyser.fftSize = 512;
    outputData = new Uint8Array(outputAnalyser.frequencyBinCount);
    source.connect(outputAnalyser);
    outputAnalyser.connect(outputCtx.destination);
  }
  if (outputCtx.state === 'suspended') outputCtx.resume();
  cancelAnimationFrame(outputLoop);
  const tick = () => {
    outputAnalyser.getByteTimeDomainData(outputData);
    let sum = 0;
    for (let i = 0; i < outputData.length; i += 1) {
      const v = (outputData[i] - 128) / 128;
      sum += v * v;
    }
    window.CampusOrb?.setOutputLevel(Math.sqrt(sum / outputData.length) * 2.6);
    outputLoop = requestAnimationFrame(tick);
  };
  tick();
});

audioEl.addEventListener('ended', () => {
  cancelAnimationFrame(outputLoop);
  window.CampusOrb?.setOutputLevel(0);
  if (store.state === 'speaking') setVoiceState('answer');
});

/* ---------------- voice recording ---------------- */
const voiceState = $('#voice-state');
const voiceHint = $('#voice-hint');
const voiceTranscript = $('#voice-transcript');
const voiceAction = $('#voice-action');
const voiceLabel = $('#voice-action-label');

const COPY = {
  idle: ['Tap to speak', 'Speak naturally in Bengali, Hindi or English.'],
  listening: ['Listening…', 'Tap stop when you finish speaking.'],
  thinking: ['Thinking…', 'Turning your words into an answer.'],
  speaking: ['Here’s your answer', 'Playing the reply out loud.'],
  answer: ['Here’s your answer', 'Tap to keep talking or go back to chat.'],
};

function setVoiceState(state) {
  store.state = state;
  const [title, hint] = COPY[state] || COPY.idle;
  voiceState.textContent = title;
  voiceHint.textContent = hint;
  voiceAction.dataset.state = state === 'answer' ? 'idle' : state;
  voiceLabel.textContent = state === 'listening' ? 'Stop' : state === 'idle' ? 'Start talking' : state === 'answer' ? 'Continue talking' : 'Please wait';
  window.CampusOrb?.setState(state === 'answer' ? 'idle' : state);
}

let mediaRecorder = null;
let mediaStream = null;
let chunks = [];
let inputCtx = null;
let inputAnalyser = null;
let inputLoop = 0;

async function startRecording() {
  if (store.state === 'listening' || store.state === 'thinking') return;
  voiceTranscript.textContent = '';
  setVoiceState('listening');
  voiceHint.textContent = 'Waiting for the microphone…';

  try {
    mediaStream = await Promise.race([
      navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } }),
      new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), 12000)),
    ]);
  } catch (error) {
    setVoiceState('idle');
    voiceHint.textContent = error.message === 'timeout'
      ? 'The microphone did not respond. Check the browser permission and try again.'
      : 'Microphone access is blocked. Allow it in the browser and try again.';
    toast('Microphone unavailable — you can still type in Chat.');
    return;
  }

  inputCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = inputCtx.createMediaStreamSource(mediaStream);
  inputAnalyser = inputCtx.createAnalyser();
  inputAnalyser.fftSize = 512;
  const data = new Uint8Array(inputAnalyser.frequencyBinCount);
  source.connect(inputAnalyser);

  const tick = () => {
    inputAnalyser.getByteTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i += 1) {
      const v = (data[i] - 128) / 128;
      sum += v * v;
    }
    window.CampusOrb?.setInputLevel(Math.sqrt(sum / data.length) * 3.2);
    inputLoop = requestAnimationFrame(tick);
  };
  tick();

  chunks = [];
  const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : '';
  mediaRecorder = new MediaRecorder(mediaStream, mime ? { mimeType: mime } : undefined);
  mediaRecorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
  mediaRecorder.onstop = sendRecording;
  mediaRecorder.start();
  setVoiceState('listening');
  voiceHint.textContent = 'Tap stop when you finish speaking.';
}

function stopRecording({ silent = false } = {}) {
  cancelAnimationFrame(inputLoop);
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
  } else if (silent) {
    setVoiceState('idle');
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  if (inputCtx) {
    inputCtx.close().catch(() => {});
    inputCtx = null;
  }
  window.CampusOrb?.setInputLevel(0);
}

async function sendRecording() {
  if (!chunks.length) {
    setVoiceState('idle');
    toast('I did not catch any audio. Please try again.');
    return;
  }
  setVoiceState('thinking');
  const blob = new Blob(chunks, { type: chunks[0].type || 'audio/webm' });
  const form = new FormData();
  form.append('audio', blob, 'recording.webm');
  form.append('voice', store.voice);

  try {
    const response = await fetch('/api/voice', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not process the recording');
    voiceTranscript.textContent = `You: ${data.transcript}\n${data.reply}`;
    bubble('user', data.transcript);
    bubble('assistant', data.reply, `${data.language} · ${data.latency}s`);
    setVoiceState('speaking');
    audioEl.src = data.audio_url;
    audioEl.play().catch(() => setVoiceState('answer'));
  } catch (error) {
    setVoiceState('idle');
    voiceHint.textContent = error.message;
  }
}

voiceAction.addEventListener('click', () => {
  if (store.state === 'listening') stopRecording();
  else startRecording();
});

/* ---------------- voice settings ---------------- */
const pop = $('#voice-settings');
$('#voice-settings-btn').addEventListener('click', () => pop.classList.toggle('is-open'));
$('#voice-settings-close').addEventListener('click', () => pop.classList.remove('is-open'));

function syncVoiceControls() {
  $$('input[name="voice"]').forEach((radio) => { radio.checked = radio.value === store.voice; });
  $$('#voice-seg button').forEach((btn) => btn.classList.toggle('is-on', btn.dataset.voice === store.voice));
}

$$('input[name="voice"]').forEach((radio) => radio.addEventListener('change', () => {
  store.voice = radio.value;
  localStorage.setItem('campus-voice', store.voice);
  syncVoiceControls();
}));

$$('#voice-seg button').forEach((btn) => btn.addEventListener('click', () => {
  store.voice = btn.dataset.voice;
  localStorage.setItem('campus-voice', store.voice);
  syncVoiceControls();
}));

/* ---------------- teach ---------------- */
$('#teach-save').addEventListener('click', async () => {
  const question = $('#teach-q').value.trim();
  const answer = $('#teach-a').value.trim();
  const status = $('#teach-status');
  status.classList.remove('error');

  if (!question || !answer) {
    status.textContent = 'Fill in both the question and the answer.';
    status.classList.add('error');
    return;
  }

  const button = $('#teach-save');
  button.disabled = true;
  status.textContent = 'Saving…';
  try {
    const response = await fetch('/api/teach', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, answer }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Could not save');
    status.textContent = 'Saved. Ask me about it in any language.';
    $('#teach-q').value = '';
    $('#teach-a').value = '';
  } catch (error) {
    status.textContent = error.message;
    status.classList.add('error');
  } finally {
    button.disabled = false;
  }
});

/* ---------------- settings ---------------- */
async function refreshStatus() {
  try {
    const response = await fetch('/api/status');
    const data = await response.json();
    $('#status-line').textContent = `${data.notes} notes in the vault · ${data.turns} turns remembered`;
    const chip = $('#status-chip');
    chip.textContent = data.mode === 'online' ? 'Online' : 'Vault mode';
  } catch {
    $('#status-line').textContent = 'Status unavailable';
  }
}

$('#clear-chat').addEventListener('click', async () => {
  await fetch('/api/reset', { method: 'POST' });
  thread.innerHTML = '';
  bubble('assistant', "Conversation memory cleared. Ask me anything.");
  toast('Conversation memory cleared');
});

/* ---------------- boot ---------------- */
syncVoiceControls();
setVoiceState('idle');
refreshStatus();
