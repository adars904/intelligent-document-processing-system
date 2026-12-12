
function el(id) {
  return document.getElementById(id);
}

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
    }
    throw new Error(message);
  }
  return response.json();
}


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
  }
}

function nameForApi() {
  var name = getUserName().trim();
  if (name === "") {
    return "unknown";
  }
  return name;
}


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
