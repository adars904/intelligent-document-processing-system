// home.js - the Home page: two big actions, three numbers, two charts and the latest documents.

// One bar per document type. The bar length shows the count; the number is written beside it.
function typeBarsHtml(stats) {
  var biggest = 1;
  for (var i = 0; i < TYPE_ORDER.length; i++) {
    var count = stats.by_type[TYPE_ORDER[i]] || 0;
    if (count > biggest) {
      biggest = count;
    }
  }

  var html = "";
  for (var j = 0; j < TYPE_ORDER.length; j++) {
    var type = TYPE_ORDER[j];
    var amount = stats.by_type[type] || 0;
    var percent = Math.round((amount / biggest) * 100);
    html += '<div class="bar-row" title="' + typeName(type) + ': ' + amount + '">';
    html += '<div class="bar-name">' + typeName(type) + '</div>';
    html += '<div class="bar-track"><div class="bar-fill" style="width:' + percent + '%"></div></div>';
    html += '<div class="bar-count">' + amount + '</div>';
    html += '</div>';
  }
  return html;
}

// One long bar split into Ready and Needs a check.
function readySplitHtml(stats) {
  if (stats.total === 0) {
    return '<p class="muted">Nothing to show yet.</p>';
  }
  var readyPercent = Math.round((stats.ready / stats.total) * 100);
  var checkPercent = 100 - readyPercent;

  var html = '<div class="split-bar">';
  if (stats.ready > 0) {
    html += '<div class="split-ready" style="width:' + readyPercent + '%" title="Ready: ' + stats.ready + '"></div>';
  }
  if (stats.needs_check > 0) {
    html += '<div class="split-check" style="width:' + checkPercent + '%" title="Needs a check: ' + stats.needs_check + '"></div>';
  }
  html += '</div>';
  html += '<div class="legend">';
  html += '<span><span class="dot" style="background:#22A559"></span>Ready · ' + stats.ready + ' (' + readyPercent + '%)</span>';
  html += '<span><span class="dot" style="background:#F59E0B"></span>Needs a check · ' + stats.needs_check + ' (' + checkPercent + '%)</span>';
  html += '</div>';
  return html;
}

function recentRowsHtml(documents) {
  if (documents.length === 0) {
    return '<div class="empty">No documents yet. <a class="link" href="#/upload">Upload your first one</a>.</div>';
  }
  var html = '<table><thead><tr><th>Document</th><th>Type</th><th>Status</th><th>Uploaded by</th><th>When</th><th></th><th></th></tr></thead><tbody>';
  for (var i = 0; i < documents.length; i++) {
    var doc = documents[i];
    var action = "View";
    if (doc.status !== "success" && !doc.reviewed) {
      action = "Check";
    }
    html += '<tr>';
    html += '<td><b>' + escapeHtml(doc.filename) + '</b></td>';
    html += '<td>' + typeName(doc.document_type) + '</td>';
    html += '<td>' + statusPill(doc) + '</td>';
    html += '<td>' + escapeHtml(doc.uploaded_by) + '</td>';
    html += '<td class="muted">' + timeAgo(doc.created_at) + '</td>';
    html += '<td><a class="link" href="#/check/' + doc.id + '">' + action + ' →</a></td>';
    html += '<td><button class="btn btn-danger btn-small delete-row" data-id="' + doc.id + '" data-name="' + escapeHtml(doc.filename) + '">Delete</button></td>';
    html += '</tr>';
  }
  html += '</tbody></table>';
  return html;
}

async function showHome() {
  var stats;
  var recent;
  try {
    stats = await callApi("/stats");
    recent = await callApi("/documents?limit=8");
  } catch (error) {
    renderApp("home", errorBox(error.message));
    return;
  }

  var html = '<h1 class="page-title">Home</h1>';
  html += '<p class="page-sub">What has been read, and what still needs a person.</p>';

  html += '<div class="grid grid-2 mt">';
  html += '<a class="action-card primary" href="#/upload"><div class="action-icon">↑</div><div><div class="action-title">Upload documents</div><div class="action-sub">Add scans, photos or PDFs to read.</div></div></a>';
  html += '<a class="action-card" href="#/attention"><div class="action-icon">!</div><div><div class="action-title">' + stats.needs_check + ' need a quick check</div><div class="action-sub">Confirm the details the system was unsure about.</div></div></a>';
  html += '</div>';

  html += '<div class="grid grid-3 mt">';
  html += '<div class="card"><div class="stat-label">Documents read</div><div class="stat-number">' + stats.total + '</div></div>';
  html += '<div class="card"><div class="stat-label">Ready to use</div><div class="stat-number">' + stats.ready + '</div></div>';
  html += '<div class="card"><div class="stat-label">Need a check</div><div class="stat-number">' + stats.needs_check + '</div></div>';
  html += '</div>';

  html += '<div class="grid grid-2 mt">';
  html += '<div class="card"><h3>Documents by type</h3>' + typeBarsHtml(stats) + '</div>';
  html += '<div class="card"><h3>Ready and needs a check</h3>' + readySplitHtml(stats) + '</div>';
  html += '</div>';

  html += '<div class="card mt"><h3>Recent documents</h3>' + recentRowsHtml(recent.items) + '</div>';

  renderApp("home", html);

  var deleteButtons = document.querySelectorAll(".delete-row");
  for (var i = 0; i < deleteButtons.length; i++) {
    deleteButtons[i].onclick = onHomeDeleteClicked;
  }
}

async function onHomeDeleteClicked() {
  var id = this.getAttribute("data-id");
  var name = this.getAttribute("data-name");
  var deleted = await deleteDocumentAfterAsking(id, name);
  if (deleted) {
    showHome();             // load the page again so the numbers are right
  }
}
