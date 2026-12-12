// api.js - talks to the Document AI API and holds small helper functions.
// The page and the API are served from the same address, so we only need paths like "/stats".

// Find an element on the page by its id.
function el(id) {
  return document.getElementById(id);
}

// Make text safe to put inside HTML, so a strange file name can never break the page.
function escapeHtml(text) {
  if (text === null || text === undefined) {
    return "";
  }
  var result = String(text);
  result = result.split("&").join("&amp;");
  result = result.split("<").join("&lt;");
  result = result.split(">").join("&gt;");
  result = result.split('"').join("&quot;");
  return result;
}

// Send a request to the API and return the answer as an object.
// If the API says something went wrong, we throw an error that holds its message.
async function callApi(path, options) {
  var response = await fetch(path, options);
  if (!response.ok) {
    var message = "Something went wrong. Please try again.";
    try {
      var body = await response.json();
      if (typeof body.detail === "string") {
        message = body.detail;
      }
    } catch (error) {
      // the answer had no readable message, keep the default one
    }
    throw new Error(message);
  }
  return response.json();
}

// ---------------------------------------------------------------- the person's name
// There is no login yet, so we ask for a name once and keep it in the browser.
// It is written into the audit log as "uploaded by" and "changed by".

function getUserName() {
  try {
    return localStorage.getItem("docai_name") || "";
  } catch (error) {
    return "";
  }
}

function saveUserName(name) {
  try {
    localStorage.setItem("docai_name", name);
  } catch (error) {
    // some browsers block storage; the name then lasts only until the page is reloaded
  }
}

function nameForApi() {
  var name = getUserName().trim();
  if (name === "") {
    return "unknown";
  }
  return name;
}

// ---------------------------------------------------------------- small message at the bottom

var toastTimer = null;

function showToast(message) {
  var box = el("toast");
  box.textContent = message;
  box.classList.remove("hidden");
  if (toastTimer !== null) {
    clearTimeout(toastTimer);
  }
  toastTimer = setTimeout(hideToast, 3500);
}

function hideToast() {
  el("toast").classList.add("hidden");
}

// ---------------------------------------------------------------- deleting a document
// Used by the Check page and by the lists. Asks first, then deletes.
// Returns true when the document was deleted, false when the person said no or it failed.
async function deleteDocumentAfterAsking(id, filename) {
  var sure = confirm("Delete " + filename + " for good? This cannot be undone.");
  if (!sure) {
    return false;
  }
  try {
    await callApi("/documents/" + id, { method: "DELETE" });
  } catch (error) {
    showToast(error.message);
    return false;
  }
  showToast("The document was deleted.");
  return true;
}
