'use strict';

const get = (id) => document.getElementById(id);
const state = { phase: 'waiting', document: null, reference: null, evaluation: null, result: null, metrics: null, busy: false };
const outcomes = { typical: 'No suspicious signs detected', review: 'Suspicious certificate', unscorable: 'Unable to screen' };
const verdictDetails = {
  typical: 'The anomaly score is within the range of the local references. Use e-District to verify authenticity.',
  review: 'The anomaly score is above the review cutoff. Check the highlighted areas and verify the certificate through e-District.',
  unscorable: 'The app could not read this page as a Community Certificate. Try a clearer scan or the original PDF.',
};
const featureNames = { vision: 'Visual features (ViT)', layout: 'Document layout', text: 'OCR text patterns', authentication: 'Authentication cues', reference: 'Reference consistency' };
const modelNames = { full: 'Full model', vision_only: 'Vision only', ocr_only: 'OCR only', without_authentication: 'Without authentication', without_reference: 'Without reference' };

function selectPage() {
  const id = ['check', 'reference', 'evaluation'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'check';
  document.querySelectorAll('.page').forEach((page) => { page.hidden = page.id !== id; });
  document.querySelectorAll('[data-page]').forEach((link) => {
    const selected = link.dataset.page === id;
    link.classList.toggle('active', selected);
    if (selected) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
}

function controls() {
  get('analyze').disabled = !state.document || state.phase !== 'ready' || state.busy;
  get('evaluate').disabled = !state.evaluation || state.phase !== 'ready' || state.busy;
  get('train').disabled = !state.reference || state.phase === 'training' || state.busy;
}

function error(id, message = '') {
  get(id).textContent = message;
  get(id).hidden = !message;
}

function selectDocument(file) {
  state.document = file || null;
  state.result = null;
  get('empty-state').hidden = false;
  get('result').hidden = get('evidence').hidden = true;
  get('preview').removeAttribute('src');
  const indicator = get('result-indicator');
  indicator.hidden = false;
  indicator.className = 'pill';
  indicator.textContent = 'Awaiting document';
  get('file-name').textContent = file ? file.name : 'Drop your certificate here';
  get('file-detail').textContent = file ? `${(file.size / 1024 ** 2).toFixed(2)} MB · Ready to analyze` : 'PDF, JPG, PNG or WebP · up to 20 MB';
  error('screen-error');
  controls();
}

async function request(path, file) {
  const response = await fetch(path, file ? { method: 'POST', headers: { 'X-CertScope': 'local', 'Content-Type': 'application/octet-stream' }, body: file } : {});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Local request failed.');
  return data;
}

function appendStat(node, title, value) {
  const card = document.createElement('div');
  card.className = 'stat';
  const label = document.createElement('span');
  label.textContent = title;
  const number = document.createElement('strong');
  number.textContent = value;
  card.append(label, number);
  node.append(card);
}

async function refreshStatus() {
  try {
    const data = await request('/api/status');
    state.phase = data.phase;
    const details = {
      waiting: ['References needed', 'Choose a ZIP in Reference set'],
      training: ['Preparing references', data.total ? `Processing file ${data.current} of ${data.total}` : 'Loading local OCR and Vision Transformer'],
      ready: ['Screening model ready', `${data.counts.training} training · ${data.counts.calibration} calibration · ${data.counts.held_out} held out`],
      error: ['Reference preparation stopped', data.error],
    };
    const [title, detail] = details[data.phase];
    get('model-state').textContent = title;
    get('model-detail').textContent = detail;
    const inventory = get('inventory');
    inventory.replaceChildren();
    if (data.phase === 'ready') {
      const counts = data.counts;
      for (const [label, key] of Object.entries({'Archive files': 'files', 'Recognized files': 'candidate_files', 'Candidate pages': 'candidate_pages', 'Distinct groups': 'groups', 'Unsupported': 'unsupported', 'Unrecognized or unreadable': 'unrecognized'})) {
        appendStat(inventory, label, (counts[key] || 0) + (key === 'unrecognized' ? (counts.unreadable || 0) : 0));
      }
      get('pilot').textContent = `${data.pilot.flagged} flagged out of ${data.pilot.held_out} held-out reference documents treated as genuine.`;
    } else {
      inventory.textContent = detail;
      get('pilot').textContent = 'Waiting for the reference set.';
    }
  } catch {
    state.phase = 'offline';
    get('model-state').textContent = 'Local server unavailable';
    get('model-detail').textContent = 'Open the CertScope launcher to reconnect.';
  }
  controls();
}

function displayRow(container, style, key, value) {
  const line = document.createElement('div');
  line.className = style;
  const label = document.createElement('span');
  label.textContent = key;
  const valueNode = document.createElement('strong');
  valueNode.textContent = value;
  line.append(label, valueNode);
  container.append(line);
}

function showPage() {
  const page = state.result.pages[Number(get('page-picker').value || 0)];
  const valid = page.outcome !== 'unscorable';
  const indicator = get('result-indicator');
  indicator.hidden = true;
  const verdict = get('verdict');
  verdict.className = `verdict ${page.outcome}`;
  verdict.textContent = outcomes[page.outcome];
  get('result-note').textContent = verdictDetails[page.outcome] + (state.result.included_in_reference_archive ? ' This file is in the reference archive.' : '');
  get('score-value').textContent = valid ? page.score.toFixed(3) : '—';
  get('threshold-value').textContent = valid ? page.threshold.toFixed(3) : '—';
  get('duration-value').textContent = `${state.result.seconds.toFixed(2)} s`;
  get('score-bar').parentElement.hidden = !valid;
  const scale = Math.max(page.threshold * 1.5, page.score * 1.05, .1);
  get('score-bar').style.width = `${100 * page.score / scale}%`;
  get('threshold-bar').style.left = `${100 * page.threshold / scale}%`;
  get('preview').src = page.preview;
  const regions = get('regions');
  regions.replaceChildren();
  if (valid) for (const region of page.regions) {
    if (region.strength < .5) continue;
    const overlay = document.createElement('i');
    for (const [attr, value] of Object.entries({left: region.x, top: region.y, width: region.w, height: region.h})) overlay.style[attr] = `${value * 100}%`;
    regions.append(overlay);
  }
  const signals = get('signals');
  signals.replaceChildren();
  const rankedSignals = Object.entries(page.features).sort((left, right) => right[1] - left[1]);
  const strongest = get('strongest-signal');
  strongest.hidden = !valid || rankedSignals[0]?.[1] === 0;
  if (valid) {
    if (!strongest.hidden) strongest.textContent = `Largest difference from references: ${featureNames[rankedSignals[0][0]]}.`;
    for (const [key, value] of rankedSignals) displayRow(signals, 'signal', featureNames[key], value.toFixed(3));
  } else {
    signals.textContent = 'A score requires a readable Community Certificate.';
  }
  get('labels').textContent = `${page.ocr_lines} OCR lines read.` + (valid && page.missing.length ? ` Expected labels not detected: ${page.missing.join(', ')}.` : '');
  const auth = get('auth');
  auth.replaceChildren();
  displayRow(auth, 'fact', 'QR code', page.qr ? 'Detected' : 'Not detected');
  displayRow(auth, 'fact', 'PDF signature field', page.signature_field ? 'Present' : 'Not found');
  displayRow(auth, 'fact', 'Signature wording', page.signature_text ? 'Detected' : 'Not detected');
  const refs = get('references');
  refs.replaceChildren();
  for (const record of page.references) {
    const item = document.createElement('div');
    item.className = 'ref-item';
    const link = document.createElement('a');
    link.href = record.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = record.title + ' ↗';
    const detail = document.createElement('p');
    detail.textContent = record.detail;
    item.append(link, detail);
    refs.append(item);
  }
}

function renderResult(result) {
  state.result = result;
  const picker = get('page-picker');
  picker.replaceChildren();
  result.pages.forEach((page, index) => picker.add(new Option(`${page.page} · ${outcomes[page.outcome]}`, index)));
  picker.value = String(Math.max(0, result.pages.findIndex((page) => page.outcome === result.outcome)));
  get('page-control').hidden = result.pages.length < 2;
  get('empty-state').hidden = true;
  get('result').hidden = get('evidence').hidden = false;
  showPage();
}

async function run(button, label, progress, errorId, action) {
  state.busy = true;
  button.textContent = progress;
  controls();
  error(errorId);
  try { await action(); }
  catch (err) { error(errorId, err.message); }
  finally { state.busy = false; button.textContent = label; controls(); }
}

function download(name, content) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(content, null, 2)], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderMetrics(data) {
  state.metrics = data;
  const excluded = Object.values(data.excluded).reduce((sum, value) => sum + value, 0);
  get('eval-summary').textContent = `${data.genuine} genuine · ${data.altered} altered · ${excluded} excluded · ${data.seconds}s`;
  const rows = get('metric-rows');
  rows.replaceChildren();
  for (const model of data.models) {
    const row = rows.insertRow();
    row.insertCell().textContent = modelNames[model.model];
    for (const key of ['TP', 'FP', 'FN', 'TN', 'accuracy', 'precision', 'recall', 'f1', 'auc']) {
      const value = model[key];
      row.insertCell().textContent = value === null ? '—' : key.length === 2 && key !== 'f1' ? value : (value * 100).toFixed(1) + '%';
    }
  }
  get('evaluation-result').hidden = false;
}

window.addEventListener('hashchange', selectPage);
get('document').addEventListener('change', (ev) => selectDocument(ev.target.files[0]));
get('drop').addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); get('document').click(); } });
for (const event of ['dragover', 'dragleave', 'drop']) get('drop').addEventListener(event, (ev) => {
  ev.preventDefault();
  get('drop').classList.toggle('dragging', event === 'dragover');
  if (event === 'drop' && !state.busy) selectDocument(ev.dataTransfer.files[0]);
});
get('page-picker').addEventListener('change', showPage);
get('view-explanation').addEventListener('click', () => {
  const heading = get('explanation-heading');
  heading.focus({ preventScroll: true });
  heading.scrollIntoView({ block: 'start' });
});
get('overlays').addEventListener('change', (ev) => { get('regions').hidden = !ev.target.checked; });
get('analyze').addEventListener('click', (ev) => run(ev.currentTarget, 'Analyze certificate ↗', 'Analyzing…', 'screen-error', async () => renderResult(await request('/api/check', state.document))));
get('export-screen').addEventListener('click', () => download('certscope-screening.json', { ...state.result, pages: state.result.pages.map(({ preview, ...summary }) => summary) }));
for (const kind of ['reference', 'evaluation']) get(`${kind}-file`).addEventListener('change', (ev) => {
  state[kind] = ev.target.files[0];
  get(`${kind}-name`).textContent = state[kind]?.name || 'Choose a ZIP archive.';
  controls();
});
get('train').addEventListener('click', (ev) => run(ev.currentTarget, 'Prepare references', 'Starting…', 'reference-error', async () => {
  await request('/api/references', state.reference);
  state.metrics = null;
  get('evaluation-result').hidden = true;
  selectDocument(null);
  await refreshStatus();
}));
get('evaluate').addEventListener('click', (ev) => run(ev.currentTarget, 'Run evaluation', 'Evaluating…', 'evaluation-error', async () => renderMetrics(await request('/api/evaluate', state.evaluation))));
get('export-evaluation').addEventListener('click', () => download('certscope-evaluation.json', state.metrics));
selectPage();
refreshStatus();
setInterval(refreshStatus, 1800);
