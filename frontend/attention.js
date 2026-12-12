// attention.js - the "Needs attention" page: documents waiting for a person,
// each with one plain sentence that explains why.

var attentionFilter = "all";     // "all" or one document type
var attentionQueue = [];         // the documents that wait for a check
var attentionStats = null;

function attentionTabsHtml() {
  var html = '<div class="tabs">';
  var allClass = "tab";
  if (attentionFilter === "all") {
    allClass = "tab on";
  }
  html += '<button class="' + allClass + '" data-filter="all">All · ' + attentionStats.needs_check + '</button>';

  for (var i = 0; i < TYPE_ORDER.length; i++) {
    var type = TYPE_ORDER[i];
    var count = attentionStats.needs_check_by_type[type] || 0;
    if (count === 0) {
      continue;
    }
    var cls = "tab";
    if (attentionFilter === type) {
      cls = "tab on";
    }
    html += '<button class="' + cls + '" data-filter="' + type + '">' + typeName(type) + ' · ' + count + '</button>';
  }
  html += '</div>';
  return html;
}

function attentionRowsHtml() {
  var shown = 0;
  var html = "";
  for (var i = 0; i < attentionQueue.length; i++) {
    var doc = attentionQueue[i];
    if (attentionFilter !== "all" && doc.document_type !== attentionFilter) {
      continue;
    }
    shown = shown + 1;
    var technical = technicalText(doc);

    html += '<div class="attn-row">';
    html += '<div class="attn-main">';
    html += '<div class="attn-name">' + escapeHtml(doc.filename) + ' <span class="muted small">· ' + typeName(doc.document_type) + '</span></div>';
    html += '<div class="attn-reason">' + escapeHtml(mainReason(doc)) + '</div>';
    if (technical !== "") {
      html += '<div class="tech">Technical: ' + escapeHtml(technical) + '</div>';
    }
    html += '</div>';
    html += '<div class="attn-time">' + timeAgo(doc.created_at) + '</div>';
    html += '<a class="btn btn-primary" href="#/check/' + doc.id + '">Check now</a>';
    html += '<button class="btn btn-danger delete-row" data-id="' + doc.id + '" data-name="' + escapeHtml(doc.filename) + '">Delete</button>';
    html += '</div>';
  }

  if (shown === 0) {
    return '<div class="empty">Nothing is waiting. Every document has been checked.</div>';
  }
  return html;
}

function drawAttentionList() {
  el("attention-tabs").innerHTML = attentionTabsHtml();
  el("attention-list").innerHTML = attentionRowsHtml();

  var tabs = document.querySelectorAll("#attention-tabs .tab");
  for (var i = 0; i < tabs.length; i++) {
    tabs[i].onclick = onTabClicked;
  }

  var deleteButtons = document.querySelectorAll("#attention-list .delete-row");
  for (var j = 0; j < deleteButtons.length; j++) {
    deleteButtons[j].onclick = onAttentionDeleteClicked;
  }
}

async function onAttentionDeleteClicked() {
  var id = this.getAttribute("data-id");
  var name = this.getAttribute("data-name");
  var deleted = await deleteDocumentAfterAsking(id, name);
  if (deleted) {
    showAttention();        // load the page again so the counts are right
  }
}

function onTabClicked() {
  attentionFilter = this.getAttribute("data-filter");
  drawAttentionList();
}

async function showAttention() {
  try {
    attentionStats = await callApi("/stats");
    var queue = await callApi("/review-queue?limit=100");
    attentionQueue = queue.items;
  } catch (error) {
    renderApp("attention", errorBox(error.message));
    return;
  }
  attentionFilter = "all";

  var oldest = "—";
  if (attentionQueue.length > 0) {
    oldest = timeAgo(attentionQueue[0].created_at);    // the queue is oldest first
  }
  var share = 0;
  if (attentionStats.total > 0) {
    share = Math.round((attentionStats.needs_check / attentionStats.total) * 100);
  }

  var html = '<h1 class="page-title">Needs attention</h1>';
  html += '<p class="page-sub">These documents were read, but the system was not fully sure. A quick human check keeps mistakes out of your records.</p>';
  html += '<div id="attention-tabs"></div>';
  html += '<div class="attn-layout">';
  html += '<div class="card"><div id="attention-list"></div></div>';
  html += '<div class="card"><h3>Queue</h3>';
  html += '<div class="stat-label">Waiting for a check</div><div class="stat-number">' + attentionStats.needs_check + '</div>';
  html += '<div class="stat-label" style="margin-top:12px">Waiting longest</div><div style="font-size:20px;font-weight:700">' + oldest + '</div>';
  html += '<div class="stat-label" style="margin-top:12px">Share of all documents</div><div style="font-size:20px;font-weight:700">' + share + '%</div>';
  html += '<h3 style="margin-top:22px">How checking works</h3>';
  html += '<ol class="tips muted"><li>Open a document.</li><li>Compare the amber details with the original.</li><li>Fix them if needed, then confirm. It is saved and the change is recorded.</li></ol>';
  html += '</div></div>';

  renderApp("attention", html);
  drawAttentionList();
}
