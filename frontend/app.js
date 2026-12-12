
function route() {
  var hash = location.hash;
  if (hash === "") {
    hash = "#/";
  }
  var parts = hash.slice(2).split("/");   // "#/check/5" becomes ["check", "5"]
  var page = parts[0];

  window.scrollTo(0, 0);

  if (page === "login") {
    showLogin();
    return;
  }

  if (page === "") {
    showOverview();
    return;
  }

  if (currentUserName === "") {
    location.hash = "#/login";
    return;
  }

  if (page === "home") {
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
  html += navLink("about", active, "#/", "i", "About this project", "");
  html += '</nav>';
  html += '<div class="sidebar-foot">Only you can see your documents. Every change is recorded.</div>';
  html += '</aside>';
  html += '<div class="main">';
  html += '<div class="topbar"><span class="who">Signed in as <b>' + escapeHtml(currentUserName) + '</b></span>';
  html += '<button id="logout-button" class="btn btn-small">Log out</button></div>';
  html += '<div class="content">' + bodyHtml + '</div>';
  html += '</div></div>';
  return html;
}

function renderApp(active, bodyHtml) {
  el("root").innerHTML = appShell(active, bodyHtml);
  el("logout-button").onclick = onLogoutClicked;
  refreshBadge();
}

async function onLogoutClicked() {
  try {
    await callApi("/auth/logout", { method: "POST" });
  } catch (error) {
  }
  currentUserName = "";
  location.hash = "#/login";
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

async function startApp() {
  try {
    var user = await callApi("/auth/me");
    currentUserName = user.username;
  } catch (error) {
    currentUserName = "";
  }

  var hash = location.hash;
  var onPublicPage = hash === "" || hash === "#/" || hash === "#/login";

  if (currentUserName === "" && !onPublicPage) {
    location.hash = "#/login";
  } else {
    route();
  }
}

window.addEventListener("hashchange", route);
startApp();
showDemoBanner();
