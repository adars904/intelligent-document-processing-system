// upload.js - the Upload page: choose a type (or leave it on automatic), add files,
// and watch each file go through the steps.

var STEP_NAMES = ["Identify", "Read", "Fill in", "Check"];
var MAX_FILE_BYTES = 10 * 1024 * 1024;
var ALLOWED_ENDINGS = [".pdf", ".png", ".jpg", ".jpeg"];

var uploadType = "";        // "" means "detect automatically"
var uploadItems = [];       // one entry for every file the person added
var queueIsRunning = false;
var stepTimer = null;

// ---------------------------------------------------------------- checks before sending

function fileEnding(name) {
  var lower = name.toLowerCase();
  var position = lower.lastIndexOf(".");
  if (position === -1) {
    return "";
  }
  return lower.slice(position);
}

// Return a message if the file cannot be used, or "" if it is fine.
function problemWithFile(file) {
  if (ALLOWED_ENDINGS.indexOf(fileEnding(file.name)) === -1) {
    return "Only PDF, JPG or PNG files can be read.";
  }
  if (file.size === 0) {
    return "This file is empty.";
  }
  if (file.size > MAX_FILE_BYTES) {
    return "This file is bigger than 10 MB.";
  }
  return "";
}

function niceSize(bytes) {
  if (bytes < 1024 * 1024) {
    return Math.round(bytes / 1024) + " KB";
  }
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

// ---------------------------------------------------------------- drawing the list of files

function stepsHtml(item) {
  var html = '<div class="steps">';
  for (var i = 0; i < STEP_NAMES.length; i++) {
    var cls = "step";
    if (item.state === "done" || i < item.step) {
      cls = "step done";
    } else if (i === item.step) {
      cls = "step now";
    }
    html += '<span class="' + cls + '">' + STEP_NAMES[i] + '</span>';
  }
  html += '</div>';
  return html;
}

// The line shown right after the "Identify" step: what kind of document the model thinks this is.
function identifiedLineHtml(item) {
  if (item.identified === "") {
    return "";                                   // not known yet
  }
  var text = "";
  if (item.identified === "chosen") {
    text = 'You chose: <b>' + typeName(uploadType) + '</b>';
  } else if (item.identified === "none") {
    text = 'The type will be worked out from the words on the page.';
  } else {
    var percent = Math.round(item.identifiedConfidence * 100);
    var name = typeName(item.identifiedType);
    text = 'Looks like ' + articleFor(name) + ' <b>' + name + '</b> (' + percent + '% sure)';
    if (percent < 70) {
      text = text + ' · not very sure, so the words on the page are checked too';
    }
  }
  return '<div class="identified">' + text + '</div>';
}

function itemStatusHtml(item) {
  if (item.state === "waiting") {
    return '<span class="muted">Waiting…</span>';
  }
  if (item.state === "reading") {
    return '<span class="muted">Reading…</span>';
  }
  if (item.state === "error") {
    return '<span class="pill pill-failed">Not uploaded</span>';
  }

  var result = item.result;
  var link = '<a class="link" href="#/check/' + result.id + '">Open →</a>';
  if (result.status !== "success" && !result.reviewed) {
    link = '<a class="link" href="#/check/' + result.id + '">Check it →</a>';
  }
  return statusPill(result) + ' &nbsp; ' + link;
}

function itemHtml(item) {
  var html = '<div class="upload-item">';
  html += '<div class="upload-top">';
  html += '<div><b>' + escapeHtml(item.name) + '</b><div class="muted small">' + niceSize(item.size);
  if (item.result) {
    html += ' · ' + typeName(item.result.document_type);
  }
  html += '</div></div>';
  html += '<div>' + itemStatusHtml(item) + '</div>';
  html += '</div>';

  if (item.state === "reading" || item.state === "done") {
    html += stepsHtml(item);
    html += identifiedLineHtml(item);
  }
  if (item.state === "error") {
    html += '<div class="error-box">' + escapeHtml(item.error) + '</div>';
  }
  if (item.result && item.result.already_uploaded) {
    html += '<div class="muted small" style="margin-top:10px">You already uploaded this file, so we are showing the saved result instead of reading it again.</div>';
  }
  html += '</div>';
  return html;
}

function drawUploads() {
  var box = el("upload-list");
  if (box === null) {
    return;       // the person has left this page
  }
  var html = "";
  for (var i = 0; i < uploadItems.length; i++) {
    html += itemHtml(uploadItems[i]);
  }
  box.innerHTML = html;
}

// ---------------------------------------------------------------- sending the files

// While a file is being read, move its highlighted step along every 1.5 seconds.
// The API gives one answer at the end, so these steps show roughly where things are.
function tickSteps() {
  for (var i = 0; i < uploadItems.length; i++) {
    var item = uploadItems[i];
    if (item.state === "reading" && item.identified !== "" && item.step < 2) {
      item.step = item.step + 1;
    }
  }
  drawUploads();
}

async function sendOneFile(item) {
  var problem = problemWithFile(item.file);
  if (problem !== "") {
    item.state = "error";
    item.error = problem;
    drawUploads();
    return;
  }

  item.state = "reading";
  item.step = 0;
  item.identified = "";
  drawUploads();

  // Phase 1: Identify. If the person chose a type there is nothing to ask the model.
  if (uploadType !== "") {
    item.identified = "chosen";
    item.step = 1;
    drawUploads();
  } else {
    try {
      var identifyForm = new FormData();
      identifyForm.append("file", item.file);
      var guess = await callApi("/identify", { method: "POST", body: identifyForm });
      if (guess.document_type === null) {
        item.identified = "none";
      } else {
        item.identified = "model";
        item.identifiedType = guess.document_type;
        item.identifiedConfidence = guess.confidence;
      }
      item.step = 1;
      drawUploads();
    } catch (error) {
      item.state = "error";
      item.error = error.message;
      drawUploads();
      return;
    }
  }

  // Phase 2: Read, Fill in and Check (the full reading).
  var form = new FormData();
  form.append("file", item.file);
  form.append("uploaded_by", nameForApi());
  if (uploadType !== "") {
    form.append("document_type", uploadType);
  }

  try {
    var result = await callApi("/process", { method: "POST", body: form });
    item.result = result;
    item.state = "done";
    item.step = 4;
  } catch (error) {
    item.state = "error";
    item.error = error.message;
  }
  drawUploads();
}

// Files are read one after another, so the server is never overloaded.
async function runQueue() {
  if (queueIsRunning) {
    return;
  }
  queueIsRunning = true;
  stepTimer = setInterval(tickSteps, 1500);

  var next = findWaitingItem();
  while (next !== null) {
    await sendOneFile(next);
    next = findWaitingItem();
  }

  clearInterval(stepTimer);
  queueIsRunning = false;
  refreshBadge();
}

function findWaitingItem() {
  for (var i = 0; i < uploadItems.length; i++) {
    if (uploadItems[i].state === "waiting") {
      return uploadItems[i];
    }
  }
  return null;
}

function addFiles(fileList) {
  for (var i = 0; i < fileList.length; i++) {
    uploadItems.push({
      file: fileList[i],
      name: fileList[i].name,
      size: fileList[i].size,
      state: "waiting",
      step: 0,
      identified: "",            // "", "chosen", "model" or "none"
      identifiedType: null,
      identifiedConfidence: 0,
      result: null,
      error: ""
    });
  }
  drawUploads();
  runQueue();
}

// ---------------------------------------------------------------- the page itself

function typeChipsHtml() {
  var html = '<div class="chips" id="type-chips">';
  html += '<button class="chip on" data-type="">Detect automatically</button>';
  for (var i = 0; i < TYPE_ORDER.length; i++) {
    html += '<button class="chip" data-type="' + TYPE_ORDER[i] + '">' + typeName(TYPE_ORDER[i]) + 's</button>';
  }
  html += '</div>';
  return html;
}

function onTypeChosen() {
  uploadType = this.getAttribute("data-type");
  var chips = document.querySelectorAll("#type-chips .chip");
  for (var i = 0; i < chips.length; i++) {
    if (chips[i].getAttribute("data-type") === uploadType) {
      chips[i].classList.add("on");
    } else {
      chips[i].classList.remove("on");
    }
  }
}

function onDragOver(event) {
  event.preventDefault();
  el("dropzone").classList.add("over");
}

function onDragLeave() {
  el("dropzone").classList.remove("over");
}

function onDrop(event) {
  event.preventDefault();
  el("dropzone").classList.remove("over");
  addFiles(event.dataTransfer.files);
}

function onFilesChosen() {
  addFiles(el("file-input").files);
  el("file-input").value = "";
}

function onChooseClicked() {
  el("file-input").click();
}

function showUpload() {
  uploadType = "";
  uploadItems = [];

  var html = '<h1 class="page-title">Upload documents</h1>';
  html += '<p class="page-sub">Add scans or PDFs and we will read them for you. It usually takes a few seconds per document.</p>';

  html += '<div class="grid" style="grid-template-columns:minmax(0,2fr) minmax(0,1fr);margin-top:24px">';
  html += '<div>';

  html += '<div class="card"><h3>1. What are you uploading?</h3>';
  html += '<p class="muted small" style="margin-bottom:12px">Not sure? Leave it on automatic and we will work it out.</p>';
  html += typeChipsHtml() + '</div>';

  html += '<div class="card mt"><h3>2. Add your files</h3>';
  html += '<div class="dropzone" id="dropzone"><div class="dropzone-title">Drag files here</div>';
  html += '<p class="muted" style="margin:6px 0 16px">PDF, JPG or PNG · up to 10 MB each</p>';
  html += '<button class="btn btn-primary" id="choose-button">Choose files</button>';
  html += '<input type="file" id="file-input" class="hidden" multiple accept=".pdf,.png,.jpg,.jpeg"></div></div>';

  html += '<div class="card mt"><h3>3. Progress</h3><div id="upload-list"><p class="muted">Files you add will appear here.</p></div></div>';
  html += '</div>';

  html += '<div>';
  html += '<div class="card"><h3>For the best results</h3><ul class="tips muted" style="padding-left:18px;margin:0">';
  html += '<li><b>Lay it flat.</b> No folds or shadows across the text.</li>';
  html += '<li><b>Show all four corners.</b> Nothing cut off at the edges.</li>';
  html += '<li><b>Use good light.</b> Photos should be sharp, not blurry.</li>';
  html += '<li><b>One document per file.</b> Or one multi-page PDF per document.</li></ul></div>';
  html += '<div class="card mt"><h3>What happens next</h3><ul class="tips muted" style="padding-left:18px;margin:0">';
  html += '<li><b>Identify</b> what kind of document it is.</li>';
  html += '<li><b>Read</b> the text, twice, to catch mistakes.</li>';
  html += '<li><b>Fill in</b> the details for that document type.</li>';
  html += '<li><b>Check</b> the numbers add up. Anything unsure goes to a person.</li></ul>';
  html += '<p class="small muted" style="margin-top:12px">Your data stays private. Results are saved to your own database. Aadhaar numbers are hidden except the last four digits.</p></div>';
  html += '</div></div>';

  renderApp("upload", html);

  var chips = document.querySelectorAll("#type-chips .chip");
  for (var i = 0; i < chips.length; i++) {
    chips[i].onclick = onTypeChosen;
  }
  var zone = el("dropzone");
  zone.ondragover = onDragOver;
  zone.ondragleave = onDragLeave;
  zone.ondrop = onDrop;
  el("choose-button").onclick = onChooseClicked;
  el("file-input").onchange = onFilesChosen;
}
