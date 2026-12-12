// text.js - turns the system's technical words into plain English.
// Nothing here talks to the API. These are small, separate helper functions.

var TYPE_NAMES = {
  invoice: "Invoice",
  id_card: "ID document",
  form: "Form",
  resume: "Résumé",
  certificate: "Certificate"
};

var TYPE_ORDER = ["invoice", "id_card", "form", "certificate", "resume"];

function typeName(documentType) {
  if (TYPE_NAMES[documentType]) {
    return TYPE_NAMES[documentType];
  }
  return "Unknown type";
}

// The little word before a name: "an" before a vowel (an Invoice, an ID document), otherwise "a" (a Form).
function articleFor(name) {
  var first = name.charAt(0).toUpperCase();
  if (first === "A" || first === "E" || first === "I" || first === "O" || first === "U") {
    return "an";
  }
  return "a";
}

// A coloured label for the state of a document. It always contains words.
function statusPill(document) {
  if (document.reviewed) {
    return '<span class="pill pill-done">Checked</span>';
  }
  if (document.status === "success") {
    return '<span class="pill pill-ready">Ready</span>';
  }
  if (document.status === "failed") {
    return '<span class="pill pill-failed">Could not read</span>';
  }
  return '<span class="pill pill-check">Needs a check</span>';
}

// "invoice_number" becomes "Invoice number". A few short words stay in capitals.
function niceName(key) {
  var special = { gstin: "GSTIN", pan: "PAN", po_number: "PO number", id_number: "ID number", dob: "Date of birth", url: "Link" };
  if (special[key]) {
    return special[key];
  }
  var words = String(key).split("_").join(" ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

// "5 minutes ago". The API sends the time in UTC; SQLite may leave off the "Z", so we add it.
function timeAgo(isoText) {
  if (!isoText) {
    return "";
  }
  var text = String(isoText);
  var hasZone = text.endsWith("Z") || text.indexOf("+") > 10;
  if (!hasZone) {
    text = text + "Z";
  }
  var seconds = Math.floor((Date.now() - new Date(text).getTime()) / 1000);
  if (seconds < 60) {
    return "just now";
  }
  var minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return minutes + " min ago";
  }
  var hours = Math.floor(minutes / 60);
  if (hours < 24) {
    return hours + " hr ago";
  }
  var days = Math.floor(hours / 24);
  return days + (days === 1 ? " day ago" : " days ago");
}

// Warnings that only describe something the system repaired. People do not need to see them.
function isInfoWarning(warning) {
  return String(warning).indexOf("info:") === 0;
}

// The part of a warning before the first colon, for example "gstin" in "gstin:ocr_disagreement".
function warningTarget(warning) {
  var text = String(warning);
  var position = text.indexOf(":");
  if (position === -1) {
    return "";
  }
  return text.slice(0, position).trim();
}

// One plain sentence for a warning. The sentence says what the problem is.
function plainSentence(warning) {
  var text = String(warning);

  if (text.indexOf("class_guessed_from_text") !== -1) {
    return "The document type was worked out from the words on the page, because the type model gave no answer.";
  }
  if (text.indexOf("class_changed_by_text") !== -1) {
    var pair = text.slice(text.indexOf(":") + 1).split(">");
    var modelName = typeName(pair[0]);
    var textName = typeName(pair[1]);
    return "The model first thought this was " + articleFor(modelName) + " " + modelName +
           ", but the words on the page say " + articleFor(textName) + " " + textName +
           ", so it was read as that. If this is wrong, use Read again below.";
  }
  if (text.indexOf("classifier_failed") !== -1) {
    return "The document-type model could not run on this computer.";
  }
  if (text.indexOf("document_type_undetermined") !== -1) {
    return "The system could not tell what kind of document this is. Choose the type below and read it again.";
  }

  if (text.indexOf("ocr_disagreement") !== -1) {
    return "This was read two different ways, so one character may be wrong.";
  }
  if (text.indexOf("classifier_text_mismatch") !== -1) {
    return "The document looks like a different type from the one first guessed.";
  }
  if (text.indexOf("unstable_ocr") !== -1) {
    return "The scan is too blurry to read reliably. A clearer copy may be needed.";
  }
  if (text.toLowerCase().indexOf("low ocr confidence") !== -1 || text.indexOf("low_ocr_confidence") !== -1) {
    return "The text was hard to read, so please check every detail.";
  }
  if (text.indexOf("values_not_confirmed_by_second_ocr") !== -1) {
    return "Some details could not be confirmed on a second reading.";
  }
  if (text.indexOf("checksum") !== -1) {
    return "The ID number did not pass its built-in check-digit test, so a digit may be misread.";
  }
  if (text.indexOf("inferred") !== -1) {
    return "This was guessed from the page layout, not read directly.";
  }
  if (text.indexOf("low_confidence") !== -1) {
    return "This was read with low confidence.";
  }
  if (text.indexOf("gstin_printed_on_page") !== -1) {
    return "A GSTIN is printed on the page but could not be read.";
  }
  if (text.indexOf("tax_exceeds_total") !== -1 || text.indexOf("subtotal_exceeds_total") !== -1 ||
      text.indexOf("zero_total") !== -1 || text.indexOf("negative_amount") !== -1 ||
      text.indexOf("implausible_tax_ratio") !== -1 || text.indexOf("due_date_before_invoice_date") !== -1) {
    return "The amounts or dates do not add up.";
  }
  if (text.indexOf("not found") !== -1 || text.indexOf("no_") === 0 || text.indexOf("no ") === 0 ||
      text.indexOf("many_empty_fields") !== -1) {
    return "Some expected details were not found on the page.";
  }
  if (text.indexOf("unrecognised") !== -1) {
    return "The system was not sure what kind of document this is.";
  }
  if (text.indexOf("not extracted") !== -1 || text.indexOf("no entries were parsed") !== -1) {
    return "Part of the page could not be turned into details.";
  }
  return "This needs a quick look.";
}

// Like plainSentence, but starts with the name of the detail, so a list of
// documents can say WHICH detail is doubtful: "GSTIN was read two different ways..."
function sentenceWithSubject(warning) {
  var sentence = plainSentence(warning);
  var text = String(warning);
  var position = text.indexOf(":");
  if (position === -1) {
    return sentence;
  }
  var subject = text.slice(0, position).trim();
  if (subject === "low_confidence") {
    subject = text.slice(position + 1).trim();
  }
  var startsWithThis = sentence.indexOf("This was") === 0;
  var looksLikeFieldName = /^[a-z0-9_.]+$/.test(subject) && subject.indexOf("ocr") === -1;
  if (startsWithThis && looksLikeFieldName) {
    var lastPart = subject.split(".").pop();
    return niceName(lastPart) + sentence.slice(4);
  }
  return sentence;
}

// Some warnings are only a note about HOW the system worked, not a problem with the details.
// They are shown in small grey text, never in the amber box.
function isNoteOnly(warning) {
  var text = String(warning);
  return text.indexOf("class_guessed_from_text") === 0 || text.indexOf("classifier_failed") === 0;
}

// The warnings a person should see (without the "info:" ones).
function visibleWarnings(document) {
  var result = [];
  var warnings = document.warnings || [];
  for (var i = 0; i < warnings.length; i++) {
    if (!isInfoWarning(warnings[i])) {
      result.push(warnings[i]);
    }
  }
  return result;
}

// Only the warnings that are real problems (no notes).
function problemWarnings(document) {
  var result = [];
  var warnings = visibleWarnings(document);
  for (var i = 0; i < warnings.length; i++) {
    if (!isNoteOnly(warnings[i])) {
      result.push(warnings[i]);
    }
  }
  return result;
}

// One sentence that explains why a document is waiting for a check.
function mainReason(document) {
  var warnings = problemWarnings(document);
  if (warnings.length > 0) {
    return sentenceWithSubject(warnings[0]);
  }
  var missing = document.missing_required_fields || [];
  if (missing.length > 0) {
    return "Some required details are missing: " + missing.join(", ") + ".";
  }
  return "This needs a quick look.";
}

// The technical text, shown small under the sentence for people who want it.
function technicalText(document) {
  var warnings = problemWarnings(document);
  if (warnings.length > 0) {
    return String(warnings[0]);
  }
  return "";
}
