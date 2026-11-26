const $ = s => document.querySelector(s);
const cv = $('#pad'), ctx = cv.getContext('2d');
const LOGICAL_W = 900, LOGICAL_H = 480;
const DPR = Math.min(2, window.devicePixelRatio || 1);
cv.width = LOGICAL_W * DPR;
cv.height = LOGICAL_H * DPR;
ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

const BASE_STROKE_W = 7;
let tool = 'pen', drawing = false, last = null, scale = 1.1, hist = [];
let uploadedFiles = [], previewUrl = null, lastResult = null;

function snap() {
  hist.push(ctx.getImageData(0, 0, cv.width, cv.height));
  if (hist.length > 25) hist.shift();
}

function pos(e) {
  const r = cv.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * LOGICAL_W / r.width,
    y: (e.clientY - r.top) * LOGICAL_H / r.height
  };
}

function paint(a, b) {
  ctx.globalCompositeOperation = tool === 'pen' ? 'source-over' : 'destination-out';
  ctx.lineCap = ctx.lineJoin = 'round';
  ctx.strokeStyle = ctx.fillStyle = '#16161a';
  ctx.lineWidth = BASE_STROKE_W * scale * (tool === 'pen' ? 1 : 2.5);
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x + .01, b.y + .01);
  ctx.stroke();
}

cv.addEventListener('pointerdown', e => {
  snap();
  drawing = true;
  last = pos(e);
  cv.setPointerCapture(e.pointerId);
  paint(last, last);
});
cv.addEventListener('pointermove', e => {
  if (!drawing) return;
  const p = pos(e);
  paint(last, p);
  last = p;
});
['pointerup', 'pointercancel'].forEach(t => cv.addEventListener(t, () => drawing = false));

function clearUpload() {
  uploadedFiles = [];
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  $('#previewBox').hidden = true;
  $('#padBox').hidden = false;
  $('#pen').disabled = $('#eraser').disabled = $('#undo').disabled = false;
}

function resetOutput() {
  lastResult = null;
  $('#noteActions').hidden = true;
  $('#pageTabs').hidden = true;
  $('#suggestedBox').hidden = true;
  $('#res').className = 'hint';
  $('#res').textContent = 'nothing yet.';
  $('#shot').hidden = true;
}

function clearPad() {
  clearUpload();
  snap();
  ctx.globalCompositeOperation = 'source-over';
  ctx.clearRect(0, 0, LOGICAL_W, LOGICAL_H);
  resetOutput();
}

$('#clear').onclick = clearPad;
$('#backToCanvas').onclick = clearUpload;
$('#undo').onclick = () => { if (!uploadedFiles.length && hist.length) ctx.putImageData(hist.pop(), 0, 0); };
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); $('#undo').click(); }
});
$('#size').oninput = e => scale = parseFloat(e.target.value);

function theme(t) {
  document.documentElement.dataset.theme = t;
  $('#theme').textContent = t === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('ss-theme', t); } catch (_) {}
}
$('#theme').onclick = () => theme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
let saved = null; try { saved = localStorage.getItem('ss-theme'); } catch (_) {}
theme(saved || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));

$('#pen').onclick = () => { tool = 'pen'; $('#pen').classList.add('on'); $('#eraser').classList.remove('on'); };
$('#eraser').onclick = () => { tool = 'eraser'; $('#eraser').classList.add('on'); $('#pen').classList.remove('on'); };
$('#up').onclick = () => $('#file').click();

$('#file').onchange = e => {
  const files = Array.from(e.target.files || []);
  e.target.value = '';
  if (!files.length) return;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  uploadedFiles = files;
  const first = files[0];
  const isPdf = first.name.toLowerCase().endsWith('.pdf');
  const totalKb = files.reduce((acc, f) => acc + f.size, 0) / 1024;

  if (isPdf) {
    $('#previewImg').hidden = true;
    $('#previewMeta').textContent = `${files.map(f => f.name).join(', ')} (${totalKb.toFixed(0)} KB — all pages processed locally)`;
    $('#padBox').hidden = true;
    $('#previewBox').hidden = false;
    $('#pen').disabled = $('#eraser').disabled = $('#undo').disabled = true;
    resetOutput();
    return;
  }

  previewUrl = URL.createObjectURL(first);
  const img = new Image();
  img.onload = () => {
    $('#previewImg').hidden = false;
    $('#previewImg').src = previewUrl;
    const extra = files.length > 1 ? ` + ${files.length - 1} more page(s)` : '';
    $('#previewMeta').textContent = `${first.name}${extra} (${img.naturalWidth}×${img.naturalHeight}px, ${totalKb.toFixed(0)} KB — full resolution sent)`;
    $('#padBox').hidden = true;
    $('#previewBox').hidden = false;
    $('#pen').disabled = $('#eraser').disabled = $('#undo').disabled = true;
    resetOutput();
  };
  img.onerror = () => {
    clearUpload();
    $('#res').className = 'err';
    $('#res').textContent = 'Could not preview that file. Try JPG, PNG, WEBP, BMP, or PDF.';
  };
  img.src = previewUrl;
};

$('#copyBtn').onclick = async () => {
  if (!lastResult || !lastResult.text) return;
  try {
    await navigator.clipboard.writeText(lastResult.text);
    $('#copyBtn').textContent = 'copied!';
    setTimeout(() => $('#copyBtn').textContent = 'copy', 1200);
  } catch (_) {}
};

$('#dlBtn').onclick = () => {
  if (!lastResult || !lastResult.text) return;
  const blob = new Blob([lastResult.text], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'scriptsense-output.txt';
  a.click();
  URL.revokeObjectURL(a.href);
};

function renderPage(idx) {
  if (!lastResult || !lastResult.pages || !lastResult.pages[idx]) return;
  const p = lastResult.pages[idx];
  const box = $('#res');
  box.className = '';
  box.innerHTML = '';

  document.querySelectorAll('.page-tabs button').forEach((b, bi) => b.classList.toggle('on', bi === idx));

  if (!p.lines || !p.lines.length) {
    box.className = 'hint';
    box.textContent = 'No readable ink or text found on this page.';
  } else {
    p.lines.forEach(l => {
      const row = document.createElement('div');
      row.className = 'ln';
      (l.chars || []).forEach(c => {
        const s = document.createElement('span');
        s.textContent = c.c;
        if (c.c !== ' ' && c.p < 0.70) {
          s.className = 'low';
          s.title = `uncertain (${Math.round(c.p * 100)}% confidence)`;
        }
        row.appendChild(s);
      });
      box.appendChild(row);
    });
  }

  const m = document.createElement('div');
  m.className = 'meta';
  const pgTag = lastResult.page_count > 1 ? `page ${p.page}/${lastResult.page_count} • ` : '';
  m.textContent = `${pgTag}avg confidence ${Math.round((p.confidence || 0) * 100)}% • model: ${p.model_id} (${p.device}) • ${p.processing_time_s}s`;
  box.appendChild(m);

  if (p.uncertain) {
    const w = document.createElement('div');
    w.className = 'warn';
    const uw = (p.uncertain_words || []).map(x => `"${x.word}" (${Math.round(x.confidence * 100)}%)`).slice(0, 6).join(', ');
    w.textContent = `Uncertain tokens flagged: ${uw || (p.low_conf_count + ' characters below 70% confidence')}.`;
    box.appendChild(w);
  }

  if (p.suggested_text) {
    $('#suggestedBox').hidden = false;
    $('#suggestedBox').textContent = 'Suggested corrected version (original above is untouched):\n' + p.suggested_text;
  } else {
    $('#suggestedBox').hidden = true;
  }

  if (p.annotated) {
    $('#img').src = p.annotated;
    $('#shot').hidden = false;
  } else {
    $('#shot').hidden = true;
  }
}

function buildRequestInit() {
  const suggest = $('#suggestChk').checked;
  if (uploadedFiles.length) {
    const fd = new FormData();
    uploadedFiles.forEach(f => fd.append('file', f));
    fd.append('suggest_correction', suggest ? 'true' : 'false');
    return { method: 'POST', body: fd };
  }
  const flat = document.createElement('canvas');
  flat.width = cv.width; flat.height = cv.height;
  const f = flat.getContext('2d');
  f.fillStyle = '#fff'; f.fillRect(0, 0, flat.width, flat.height);
  f.drawImage(cv, 0, 0);
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: flat.toDataURL('image/png'), suggest_correction: suggest })
  };
}

$('#go').onclick = async () => {
  const goBtn = $('#go');
  const box = $('#res');
  goBtn.disabled = true;
  goBtn.textContent = 'reading...';
  box.className = 'hint';
  box.textContent = uploadedFiles.length ? 'processing full-resolution page(s) locally...' : 'analyzing drawing...';
  $('#noteActions').hidden = true;
  $('#pageTabs').hidden = true;
  $('#suggestedBox').hidden = true;

  try {
    const r = await fetch('/api/recognize', buildRequestInit());
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Recognition failed.');
    lastResult = d;
    $('#noteActions').hidden = !d.text;

    const pt = $('#pageTabs');
    pt.innerHTML = '';
    if (d.pages && d.pages.length > 1) {
      pt.hidden = false;
      d.pages.forEach((pg, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'b sm';
        btn.textContent = `page ${pg.page}`;
        btn.onclick = () => renderPage(idx);
        pt.appendChild(btn);
      });
    } else {
      pt.hidden = true;
    }
    renderPage(0);
  } catch (e) {
    box.className = 'err';
    box.textContent = e.message;
  } finally {
    goBtn.disabled = false;
    goBtn.textContent = 'read it →';
  }
};

$('#evalBtn').onclick = async () => {
  const ref = $('#refInput').value.trim();
  const out = $('#evalOut');
  if (!ref) { out.className = 'err'; out.textContent = 'Enter the exact reference transcription first.'; return; }
  out.className = 'hint';
  out.textContent = 'Evaluating sample against reference...';
  try {
    const req = buildRequestInit();
    if (req.body instanceof FormData) {
      req.body.append('reference', ref);
    } else {
      const obj = JSON.parse(req.body);
      obj.reference = ref;
      req.body = JSON.stringify(obj);
    }
    const r = await fetch('/api/eval_samples', req);
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'Evaluation failed.');
    const rec = d.record;
    out.className = '';
    out.textContent = `Saved ${rec.id} | CER=${(rec.cer * 100).toFixed(1)}% | WER=${(rec.wer * 100).toFixed(1)}% | CharAcc=${rec.char_accuracy_pct}% | WordAcc=${rec.word_accuracy_pct}% | Model=${rec.model_id}`;
  } catch (e) {
    out.className = 'err';
    out.textContent = e.message;
  }
};

hist = [];
