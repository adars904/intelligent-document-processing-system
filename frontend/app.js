
function route() {
  var hash = location.hash;
  if (hash === "") {
    hash = "#/";
  }
  var parts = hash.slice(2).split("/");   // "#/check/5" becomes ["check", "5"]
  var page = parts[0];

  window.scrollTo(0, 0);

  if (page === "") {
    showOverview();
  } else if (page === "home") {
    showHome();
  } else if (page === "upload") {
    showUpload();
  } else if (page === "attention") {
    showAttention();
  } else if (page === "check") {
    showCheck(parts[1]);
  } else {
    showOverview();
  }
}


function navLink(key, active, address, icon, label, extra) {
  var cls = "";
  if (key === active) {
    cls = "active";
  }
  return '<a class="' + cls + '" href="' + address + '"><span>' + icon + '</span>' + label + extra + '</a>';
}

function appShell(active, bodyHtml) {
  var badge = '<span id="nav-badge" class="badge hidden"></span>';

  var html = '<div class="app">';
  html += '<aside class="sidebar">';
  html += '<a class="brand" href="#/"><div class="brand-logo">D</div><div><div class="brand-name">Document AI</div><div class="brand-tag">Paperwork, made simple</div></div></a>';
  html += '<nav class="nav">';
  html += navLink("home", active, "#/home", "⌂", "Home", "");
  html += navLink("upload", active, "#/upload", "↑", "Upload documents", "");
  html += navLink("attention", active, "#/attention", "!", "Needs attention", badge);
  html += '</nav>';
  html += '<div class="sidebar-foot">Results are saved to your database. Every change is recorded.</div>';
  html += '</aside>';
  html += '<div class="main">';
  html += '<div class="topbar"><label for="user-name">Working as</label><input id="user-name" placeholder="Your name"></div>';
  html += '<div class="content">' + bodyHtml + '</div>';
  html += '</div></div>';
  return html;
}

function renderApp(active, bodyHtml) {
  el("root").innerHTML = appShell(active, bodyHtml);
  el("user-name").value = getUserName();
  el("user-name").onchange = onNameChanged;
  refreshBadge();
}

function onNameChanged() {
  saveUserName(el("user-name").value);
}

async function refreshBadge() {
  try {
    var stats = await callApi("/stats");
    var badge = el("nav-badge");
    if (badge === null) {
      return;
    }
    if (stats.needs_check > 0) {
      badge.textContent = stats.needs_check;
      badge.classList.remove("hidden");
    } else {
      badge.classList.add("hidden");
    }
  } catch (error) {
  }
}

function errorBox(message) {
  return '<div class="error-box"><b>We could not load this page.</b><br>' + escapeHtml(message) +
         '<br><span class="small">Check that the server is running (uvicorn api.main:app --reload).</span></div>';
}

async function showDemoBanner() {
  try {
    var info = await callApi("/app-info");
    if (info.demo_mode) {
      el("demo-banner").classList.remove("hidden");
    }
  } catch (error) {
  }
}

window.addEventListener("hashchange", route);
route();
showDemoBanner();
