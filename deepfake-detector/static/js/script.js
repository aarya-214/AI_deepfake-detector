(() => {
  const dropzone = document.getElementById('dropzone');
  const dropzoneInner = document.getElementById('dropzoneInner');
  const fileInput = document.getElementById('fileInput');
  const scanPreview = document.getElementById('scanPreview');
  const previewImg = document.getElementById('previewImg');
  const previewVid = document.getElementById('previewVid');
  const scanline = document.getElementById('scanline');
  const runBtn = document.getElementById('runBtn');
  const clearBtn = document.getElementById('clearBtn');
  const results = document.getElementById('results');
  const errorBox = document.getElementById('errorBox');
  const pipelineTrack = document.getElementById('pipelineTrack');

  let selectedFile = null;
  let pipelineTimer = null;

  // ---------- Upload interactions ----------
  dropzone.addEventListener('click', () => fileInput.click());

  ['dragenter', 'dragover'].forEach(evt =>
    dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add('drag'); })
  );
  ['dragleave', 'drop'].forEach(evt =>
    dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove('drag'); })
  );
  dropzone.addEventListener('drop', e => {
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', e => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });

  function handleFile(file) {
    const isImage = file.type.startsWith('image/');
    const isVideo = file.type.startsWith('video/');
    if (!isImage && !isVideo) {
      showError('Unsupported file type. Please upload an image or video.');
      return;
    }
    selectedFile = file;
    hideError();
    results.hidden = true;

    dropzoneInner.hidden = true;
    scanPreview.hidden = false;
    const url = URL.createObjectURL(file);

    if (isImage) {
      previewImg.src = url;
      previewImg.hidden = false;
      previewVid.hidden = true;
    } else {
      previewVid.src = url;
      previewVid.hidden = false;
      previewVid.autoplay = true;
      previewVid.loop = true;
      previewImg.hidden = true;
    }
    scanline.hidden = true;
    runBtn.disabled = false;
    clearBtn.disabled = false;
  }

  clearBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    dropzoneInner.hidden = false;
    scanPreview.hidden = true;
    previewImg.src = '';
    previewVid.src = '';
    runBtn.disabled = true;
    clearBtn.disabled = true;
    results.hidden = true;
    hideError();
    resetPipeline();
  });

  // ---------- Pipeline step animation (purely visual, mirrors backend stages) ----------
  const steps = () => Array.from(pipelineTrack.querySelectorAll('.step'));
  function resetPipeline() {
    steps().forEach(s => s.classList.remove('active'));
    if (pipelineTimer) clearInterval(pipelineTimer);
  }
  function animatePipeline() {
    resetPipeline();
    let i = 0;
    const s = steps();
    pipelineTimer = setInterval(() => {
      s.forEach(el => el.classList.remove('active'));
      if (i < s.length) {
        s[i].classList.add('active');
        s[i].scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
        i++;
      } else {
        i = 0;
      }
    }, 260);
  }

  // ---------- Run analysis ----------
  runBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    hideError();
    runBtn.classList.add('loading');
    runBtn.disabled = true;
    clearBtn.disabled = true;
    scanline.hidden = false;
    animatePipeline();

    const formData = new FormData();
    formData.append('media', selectedFile);

    try {
      const res = await fetch('/api/analyze', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Analysis failed.');
      renderResults(data);
    } catch (err) {
      showError(err.message);
    } finally {
      runBtn.classList.remove('loading');
      runBtn.disabled = false;
      clearBtn.disabled = false;
      scanline.hidden = true;
      resetPipeline();
      steps()[8].classList.add('active'); // land on "Result Display"
    }
  });

  // ---------- Render ----------
  function renderResults(data) {
    results.hidden = false;

    const verdictLabel = document.getElementById('verdictLabel');
    const verdictConf = document.getElementById('verdictConf');
    const gaugeFg = document.getElementById('gaugeFg');
    const gaugeNum = document.getElementById('gaugeNum');

    const isFake = data.label === 'DEEPFAKE';
    verdictLabel.textContent = isFake ? '⚠ DEEPFAKE DETECTED' : '✓ LIKELY REAL';
    verdictLabel.className = 'verdict-label ' + (isFake ? 'fake' : 'real');
    verdictConf.textContent = `confidence ${data.confidence}% · manipulation score ${data.manipulation_score}/100`;

    const circumference = 326.7;
    const offset = circumference - (data.confidence / 100) * circumference;
    gaugeFg.style.stroke = isFake ? 'var(--red)' : 'var(--cyan)';
    gaugeFg.style.strokeDashoffset = offset;
    gaugeNum.textContent = `${Math.round(data.confidence)}%`;

    const metaRow = document.getElementById('metaRow');
    const chips = [];
    chips.push(`<div class="meta-chip">media: <b>${data.media_type}</b></div>`);
    if (data.media_type === 'video') {
      chips.push(`<div class="meta-chip">frames analyzed: <b>${data.frames_analyzed}</b></div>`);
    }
    chips.push(`<div class="meta-chip">face detected: <b>${data.face_detected ? 'yes' : 'no'}</b></div>`);
    chips.push(`<div class="meta-chip">processed in: <b>${data.processing_time_ms} ms</b></div>`);
    metaRow.innerHTML = chips.join('');

    document.getElementById('origImg').src = data.annotated_original;
    document.getElementById('heatImg').src = data.heatmap;

    const scoreBars = document.getElementById('scoreBars');
    scoreBars.innerHTML = '';
    Object.entries(data.feature_scores).forEach(([name, val]) => {
      const row = document.createElement('div');
      row.className = 'score-row';
      const tier = val >= 60 ? 'high' : val >= 30 ? 'mid' : '';
      row.innerHTML = `
        <div class="score-row-top"><span>${name}</span><b>${val}</b></div>
        <div class="score-track"><div class="score-fill ${tier}" style="width:${val}%"></div></div>
      `;
      scoreBars.appendChild(row);
    });

    document.getElementById('rawMetrics').textContent = JSON.stringify(data.raw_metrics, null, 2);

    results.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function showError(msg) {
    errorBox.hidden = false;
    errorBox.textContent = `✕ ${msg}`;
  }
  function hideError() {
    errorBox.hidden = true;
    errorBox.textContent = '';
  }
})();
