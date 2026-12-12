// check.js - the "Check a document" page.
// Left: the original document. Right: the details the system found.
// Details the system was unsure about are boxed in amber and listed first.

var checkDocument = null;     // the document being checked
var checkRows = [];           // one row for every detail shown on the right

// ---------------------------------------------------------------- turning fields into rows
// A document's "fields" can be simple (invoice_number: "INV-1"), nested
// (personal_information: { email: ... }) or a list (key_values for forms).
// A row is one line on the screen. "path" says where its value lives inside the fields.

function isSimpleValue(value) {
  return value === null || typeof value !== "object";
}

// Turn an object like {a: 1, b: "x"} into the text "1 · x". Used for read-only lists.
function summarizeObject(item) {
  if (isSimpleValue(item)) {
    return String(item);
  }
  var parts = [];
  for (var key in item) {
    var value = item[key];
    if (isSimpleValue(value) && value !== null && value !== "") {
      parts.push(String(value));
    }
  }
  return parts.join(" · ");
}

// A short text for a list or object that is shown read-only.
function describeNested(value) {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return "None found";
    }
    var parts = [];
    for (var i = 0; i < value.length; i++) {
      parts.push(summarizeObject(value[i]));
    }
    return parts.join(", ");
  }
  var text = summarizeObject(value);
  if (text === "") {
    return "None found";
  }
  return text;
}

function addRow(path, label, names, value, editable, text) {
  checkRows.push({ path: path, label: label, names: names, value: value, editable: editable, text: text, reason: "" });
}

// Counts that the system works out by itself. A person should not edit them.
var HIDDEN_KEYS = ["filled_count", "empty_count"];

function buildRows(fields) {
  checkRows = [];

  for (var key in fields) {
    if (HIDDEN_KEYS.indexOf(key) !== -1) {
      continue;
    }
    var value = fields[key];

    if (isSimpleValue(value)) {
      addRow([key], niceName(key), [key], value, true, "");

    } else if (Array.isArray(value)) {
      if (key === "key_values") {
        // forms: every printed label with its value
        for (var i = 0; i < value.length; i++) {
          var entry = value[i];
          var label = entry.label || ("Item " + (i + 1));
          addRow([key, i, "value"], label, [label], entry.value, true, "");
        }
      } else if (value.length === 0) {
        addRow([key], niceName(key), [key], null, false, "None found");
      } else {
        for (var j = 0; j < value.length; j++) {
          var heading = niceName(key);
          if (value.length > 1 && !isSimpleValue(value[j])) {
            heading = heading + " " + (j + 1);
          }
          if (isSimpleValue(value[j])) {
            continue;
          }
          addRow([key, j], heading, [key], null, false, summarizeObject(value[j]));
        }
        // a list of plain words (for example skills) is shown as one line
        if (isSimpleValue(value[0])) {
          addRow([key], niceName(key), [key], null, false, value.join(", "));
        }
      }

    } else {
      // a nested object, for example personal_information
      for (var sub in value) {
        var subValue = value[sub];
        var rowLabel = niceName(key) + " – " + niceName(sub);
        if (isSimpleValue(subValue)) {
          addRow([key, sub], rowLabel, [key + "." + sub], subValue, true, "");
        } else {
          addRow([key, sub], rowLabel, [key + "." + sub], null, false, describeNested(subValue));
        }
      }
    }
  }
}

// ---------------------------------------------------------------- finding the doubtful details

// Does this warning talk about this row? We compare the row's names with the
// word before the colon, and with the words after it (a comma separated list).
function warningMatchesRow(warning, row) {
  var text = String(warning);
  var position = text.indexOf(":");
  if (position === -1) {
    return false;
  }
  var before = text.slice(0, position).trim();
  var afterParts = text.slice(position + 1).split(",");

  for (var i = 0; i < row.names.length; i++) {
    var name = row.names[i];
    if (before === name) {
      return true;
    }
    for (var j = 0; j < afterParts.length; j++) {
      if (afterParts[j].trim() === name) {
        return true;
      }
    }
  }
  return false;
}

// Fill in row.reason for doubtful rows. Return the other warnings, split into
// real problems (amber box) and notes about how the system worked (small grey text).
function markDoubtfulRows(document) {
  var warnings = visibleWarnings(document);
  var used = [];
  for (var w = 0; w < warnings.length; w++) {
    used.push(false);
  }

  var missing = document.missing_required_fields || [];

  for (var i = 0; i < checkRows.length; i++) {
    var row = checkRows[i];
    if (!row.editable) {
      continue;
    }
    for (var j = 0; j < warnings.length; j++) {
      if (warningMatchesRow(warnings[j], row)) {
        row.reason = plainSentence(warnings[j]);
        used[j] = true;
      }
    }
    if (row.reason === "" && row.path.length === 1 && missing.indexOf(row.path[0]) !== -1) {
      row.reason = "This required detail was not found. Please fill it in from the document.";
    }
  }

  var problems = [];
  var notes = [];
  for (var k = 0; k < warnings.length; k++) {
    if (used[k]) {
      continue;
    }
    var sentence = plainSentence(warnings[k]);
    if (isNoteOnly(warnings[k])) {
      if (notes.indexOf(sentence) === -1) {
        notes.push(sentence);
      }
    } else if (problems.indexOf(sentence) === -1) {
      problems.push(sentence);
    }
  }
  return { problems: problems, notes: notes };
}

// ---------------------------------------------------------------- drawing the rows

function inputText(value) {
  if (value === null || value === undefined) {
    return "";
  }
  return String(value);
}

function rowHtml(index) {
  var row = checkRows[index];
  var cls = "field";
  if (row.reason !== "") {
    cls = "field doubt";
  }

  var html = '<div class="' + cls + '"><div class="field-name">' + escapeHtml(row.label) + '</div>';
  if (row.editable) {
    html += '<input id="field-' + index + '" value="' + escapeHtml(inputText(row.value)) + '">';
  } else {
    html += '<div class="readonly">' + escapeHtml(row.text) + '</div>';
  }
  if (row.reason !== "") {
    html += '<div class="why">' + escapeHtml(row.reason) + '</div>';
  }
  html += '</div>';
  return html;
}

function rowsGroupHtml(title, indexes) {
  if (indexes.length === 0) {
    return "";
  }
  var html = '<div class="group-title">' + title + ' <span class="muted small">· ' + indexes.length + '</span></div>';
  for (var i = 0; i < indexes.length; i++) {
    html += rowHtml(indexes[i]);
  }
  return html;
}

// One sentence that says HOW the type was decided.
function typeSourceText(document) {
  var warnings = document.warnings || [];
  for (var w = 0; w < warnings.length; w++) {
    if (String(warnings[w]).indexOf("class_changed_by_text") === 0) {
      return "Type taken from the words on the page (the model was not sure).";
    }
  }
  if (document.classifier_label !== null) {
    var percent = Math.round(document.classifier_confidence * 100);
    return "Type decided by the model (" + percent + "% sure).";
  }
  var warnings = document.warnings || [];
  for (var i = 0; i < warnings.length; i++) {
    if (String(warnings[i]).indexOf("class_guessed_from_text") === 0) {
      return "Type worked out from the words on the page.";
    }
  }
  if (document.document_type !== null) {
    return "Type chosen by a person.";
  }
  return "The type is unknown.";
}

function previewHtml(document) {
  var address = "/documents/" + document.id + "/file";
  if (document.filename.toLowerCase().endsWith(".pdf")) {
    return '<iframe src="' + address + '" title="The uploaded document"></iframe>';
  }
  return '<img src="' + address + '" alt="The uploaded document">';
}

function shortValue(value) {
  if (value === null || value === undefined) {
    return "(empty)";
  }
  var text = typeof value === "object" ? JSON.stringify(value) : String(value);
  if (text.length > 60) {
    return text.slice(0, 57) + "…";
  }
  return text;
}

function historyHtml(entries) {
  var html = '<div class="card history"><h3>History</h3><ul style="padding-left:18px;margin:0">';
  for (var i = 0; i < entries.length; i++) {
    var entry = entries[i];
    var who = escapeHtml(entry.changed_by);
    var when = timeAgo(entry.created_at);
    var line = "";
    if (entry.action === "upload") {
      line = who + " uploaded the document";
    } else if (entry.action === "approve") {
      line = who + " confirmed the details";
    } else if (entry.action === "reprocess") {
      line = who + " read the document again (" + escapeHtml(typeName(entry.new_value.document_type)) + ")";
    } else {
      line = who + " changed <b>" + escapeHtml(niceName(entry.field_name)) + "</b> from " +
             escapeHtml(shortValue(entry.old_value)) + " to " + escapeHtml(shortValue(entry.new_value));
    }
    html += '<li>' + line + ' <span class="muted small">· ' + when + '</span></li>';
  }
  html += '</ul></div>';
  return html;
}

// ---------------------------------------------------------------- saving

// Put a new value into a copy of the fields, following the row's path.
function setValueAtPath(updates, originalFields, path, newValue) {
  var topKey = path[0];
  if (path.length === 1) {
    updates[topKey] = newValue;
    return;
  }
  if (updates[topKey] === undefined) {
    updates[topKey] = JSON.parse(JSON.stringify(originalFields[topKey]));   // a separate copy
  }
  var target = updates[topKey];
  for (var i = 1; i < path.length - 1; i++) {
    target = target[path[i]];
  }
  target[path[path.length - 1]] = newValue;
}

// Compare every input with the original value. Return only what changed.
function collectChanges() {
  var updates = {};
  var count = 0;

  for (var i = 0; i < checkRows.length; i++) {
    var row = checkRows[i];
    if (!row.editable) {
      continue;
    }
    var typed = el("field-" + i).value.trim();
    if (typed === inputText(row.value).trim()) {
      continue;                                  // nothing changed here
    }

    var newValue = typed;
    if (typed === "") {
      newValue = null;
    } else if (typeof row.value === "number" && isFinite(Number(typed))) {
      newValue = Number(typed);                  // keep numbers as numbers
    }
    setValueAtPath(updates, checkDocument.fields, row.path, newValue);
    count = count + 1;
  }
  return { updates: updates, count: count };
}

function showSaveError(message) {
  var box = el("save-error");
  box.textContent = message;
  box.classList.remove("hidden");
}

async function onConfirmClicked() {
  var confirmButton = el("confirm-button");
  confirmButton.disabled = true;
  confirmButton.textContent = "Saving…";
  el("save-error").classList.add("hidden");

  var changes = collectChanges();
  var person = nameForApi();
  var id = checkDocument.id;

  try {
    if (changes.count > 0) {
      await callApi("/documents/" + id, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fields: changes.updates, changed_by: person })
      });
    }
    await callApi("/documents/" + id + "/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved_by: person })
    });
  } catch (error) {
    showSaveError(error.message);
    confirmButton.disabled = false;
    confirmButton.textContent = "Confirm and save";
    return;
  }

  showToast("Saved. The change is recorded.");
  location.hash = "#/attention";
}

// "Read again": run the pipeline again on the saved file, with a type chosen by the person.
async function onReadAgainClicked() {
  var button = el("reread-button");
  button.disabled = true;
  button.textContent = "Reading… this can take a few seconds";

  var chosen = el("reread-type").value;
  var body = { document_type: null, changed_by: nameForApi() };
  if (chosen !== "") {
    body.document_type = chosen;
  }

  try {
    await callApi("/documents/" + checkDocument.id + "/reprocess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
  } catch (error) {
    button.disabled = false;
    button.textContent = "Read again";
    el("reread-error").textContent = error.message;
    el("reread-error").classList.remove("hidden");
    return;
  }

  showToast("The document was read again.");
  refreshBadge();
  showCheck(String(checkDocument.id));
}

function rereadHtml() {
  var html = '<div class="card" style="margin-top:20px"><h3>Wrong type, or nothing found?</h3>';
  html += '<p class="muted small" style="margin-bottom:12px">Choose the document type and read the file again. Details you changed by hand are replaced by the new result.</p>';
  html += '<div style="display:flex;gap:10px;flex-wrap:wrap"><select id="reread-type" class="select">';
  html += '<option value="">Let the system decide</option>';
  for (var i = 0; i < TYPE_ORDER.length; i++) {
    var selected = "";
    if (TYPE_ORDER[i] === checkDocument.document_type) {
      selected = " selected";
    }
    html += '<option value="' + TYPE_ORDER[i] + '"' + selected + '>' + typeName(TYPE_ORDER[i]) + '</option>';
  }
  html += '</select><button class="btn" id="reread-button">Read again</button></div>';
  html += '<div id="reread-error" class="error-box hidden"></div></div>';
  return html;
}

function onSkipClicked() {
  location.hash = "#/attention";
}

// A small card at the bottom of the page for removing the document.
function removeHtml() {
  var html = '<div class="card" style="margin-top:20px"><h3>Remove this document</h3>';
  html += '<p class="muted small" style="margin-bottom:12px">This deletes the details, the history and the saved file. It cannot be undone.</p>';
  html += '<button class="btn btn-danger" id="delete-button">Delete this document</button>';
  html += '<div id="delete-error" class="error-box hidden"></div></div>';
  return html;
}

async function onDeleteClicked() {
  var sure = confirm("Delete " + checkDocument.filename + " for good? This cannot be undone.");
  if (!sure) {
    return;
  }

  var button = el("delete-button");
  button.disabled = true;
  button.textContent = "Deleting…";
  el("delete-error").classList.add("hidden");

  try {
    await callApi("/documents/" + checkDocument.id, { method: "DELETE" });
  } catch (error) {
    el("delete-error").textContent = error.message;
    el("delete-error").classList.remove("hidden");
    button.disabled = false;
    button.textContent = "Delete this document";
    return;
  }

  showToast("The document was deleted.");
  location.hash = "#/home";
}

// ---------------------------------------------------------------- the page

async function showCheck(idText) {
  var id = parseInt(idText, 10);
  if (isNaN(id)) {
    location.hash = "#/attention";
    return;
  }

  var history;
  try {
    checkDocument = await callApi("/documents/" + id);
    history = await callApi("/documents/" + id + "/history");
  } catch (error) {
    renderApp("attention", errorBox(error.message));
    return;
  }

  buildRows(checkDocument.fields);
  var other = markDoubtfulRows(checkDocument);
  var generalProblems = other.problems;
  var generalNotes = other.notes;
  var nothingRead = checkRows.length === 0;

  var doubtful = [];
  var sure = [];
  var empty = [];
  for (var i = 0; i < checkRows.length; i++) {
    var row = checkRows[i];
    if (row.reason !== "") {
      doubtful.push(i);
    } else if (row.editable && inputText(row.value) === "") {
      empty.push(i);
    } else if (!row.editable && row.text === "None found") {
      empty.push(i);
    } else {
      sure.push(i);
    }
  }

  var needsCheck = checkDocument.status !== "success" && !checkDocument.reviewed;

  var html = '<a class="link" href="#/attention">← Back to the list</a>';
  html += '<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:10px">';
  html += '<h1 class="page-title">Check the details</h1>' + statusPill(checkDocument);
  html += '<span class="pill pill-type">' + typeName(checkDocument.document_type) + '</span></div>';
  html += '<p class="page-sub">' + escapeHtml(checkDocument.filename) +
          ' · uploaded by ' + escapeHtml(checkDocument.uploaded_by) + ' ' + timeAgo(checkDocument.created_at) + '<br>' +
          typeSourceText(checkDocument) + '</p>';

  html += '<div class="check-layout">';

  // left side: the original document
  html += '<div class="card"><h3>The document</h3><div class="preview">' + previewHtml(checkDocument) + '</div>';
  html += '<p class="muted small" style="margin-top:10px">Compare the amber details on the right with this original.</p></div>';

  // right side: the details
  html += '<div>';
  html += '<div class="card">';
  if (nothingRead) {
    html += '<div class="notice"><b>Nothing could be read from this document.</b>';
    for (var m = 0; m < generalProblems.length; m++) {
      html += escapeHtml(generalProblems[m]) + '<br>';
    }
    html += 'Try choosing the document type below and reading it again.</div>';
  } else if (needsCheck || generalProblems.length > 0) {
    html += '<div class="notice"><b>This document needs a quick look.</b>';
    if (generalProblems.length === 0 && doubtful.length > 0) {
      html += 'Please check the amber details below.';
    }
    for (var n = 0; n < generalProblems.length; n++) {
      html += escapeHtml(generalProblems[n]) + '<br>';
    }
    html += '</div>';
  }
  for (var q = 0; q < generalNotes.length; q++) {
    html += '<p class="muted small" style="margin-bottom:8px">Note: ' + escapeHtml(generalNotes[q]) + '</p>';
  }
  html += rowsGroupHtml("Please check", doubtful);
  html += rowsGroupHtml("Looks right", sure);
  html += rowsGroupHtml("Not found on the document", empty);
  html += '<div id="save-error" class="error-box hidden"></div>';
  html += '<div class="actions">';
  if (!nothingRead) {
    html += '<button class="btn btn-primary" id="confirm-button">Confirm and save</button>';
  }
  html += '<button class="btn" id="skip-button">Back to the list</button></div>';
  if (!nothingRead) {
    html += '<p class="muted small" style="margin-top:12px">Saved to your database. Every change is recorded: who changed what, and when.</p>';
  }
  html += '</div>';
  html += rereadHtml();
  html += historyHtml(history);
  html += removeHtml();
  html += '</div>';

  html += '</div>';

  renderApp("attention", html);
  if (!nothingRead) {
    el("confirm-button").onclick = onConfirmClicked;
  }
  el("skip-button").onclick = onSkipClicked;
  el("reread-button").onclick = onReadAgainClicked;
  el("delete-button").onclick = onDeleteClicked;
}
