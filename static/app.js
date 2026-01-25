(function () {
  'use strict';

  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const uploadSection = document.getElementById('uploadSection');
  const previewSection = document.getElementById('previewSection');
  const previewImg = document.getElementById('previewImg');
  const btnChange = document.getElementById('btnChange');
  const btnPredict = document.getElementById('btnPredict');
  const resultSection = document.getElementById('resultSection');
  const resultAnimal = document.getElementById('resultAnimal');
  const confFill = document.getElementById('confFill');
  const confPct = document.getElementById('confPct');
  const btnReset = document.getElementById('btnReset');
  const loadingSection = document.getElementById('loadingSection');
  const errorSection = document.getElementById('errorSection');
  const errorMsg = document.getElementById('errorMsg');
  const btnErrorReset = document.getElementById('btnErrorReset');

  let selectedFile = null;

  function show(elt) { elt.classList.remove('hidden'); }
  function hide(elt) { elt.classList.add('hidden'); }
  function showOnly(elt) {
    [uploadSection, previewSection, resultSection, loadingSection, errorSection].forEach(hide);
    show(elt);
  }

  function onFile(f) {
    if (!f || !f.type.startsWith('image/')) return;
    selectedFile = f;
    previewImg.src = URL.createObjectURL(f);
    showOnly(previewSection);
  }

  dropZone.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', (e) => onFile(e.target.files[0]));

  dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    onFile(e.dataTransfer.files[0]);
  });

  btnChange.addEventListener('click', () => {
    if (previewImg.src) URL.revokeObjectURL(previewImg.src);
    previewImg.src = '';
    selectedFile = null;
    fileInput.value = '';
    showOnly(uploadSection);
  });

  btnPredict.addEventListener('click', async () => {
    if (!selectedFile) return;
    showOnly(loadingSection);
    const fd = new FormData();
    fd.append('file', selectedFile);
    try {
      const r = await fetch('/predict', { method: 'POST', body: fd });
      const j = await r.json();
      if (!r.ok) {
        const d = j.detail;
        const msg = typeof d === 'string' ? d : (Array.isArray(d) && d[0] && d[0].msg) ? d[0].msg : 'Request failed';
        throw new Error(msg);
      }
      resultAnimal.textContent = j.animal || '—';
      const pct = Math.round((j.confidence || 0) * 100);
      confFill.style.width = pct + '%';
      confPct.textContent = pct + '%';
      showOnly(resultSection);
    } catch (e) {
      errorMsg.textContent = e.message || 'Something went wrong.';
      showOnly(errorSection);
    }
  });

  btnReset.addEventListener('click', () => {
    if (previewImg.src) URL.revokeObjectURL(previewImg.src);
    previewImg.src = '';
    selectedFile = null;
    fileInput.value = '';
    confFill.style.width = '0%';
    confPct.textContent = '0%';
    showOnly(uploadSection);
  });

  btnErrorReset.addEventListener('click', () => {
    if (previewImg.src) URL.revokeObjectURL(previewImg.src);
    previewImg.src = '';
    selectedFile = null;
    fileInput.value = '';
    showOnly(uploadSection);
  });
})();
