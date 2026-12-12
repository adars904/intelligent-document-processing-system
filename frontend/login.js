
var loginMode = "login";

function showLogin() {
  var isSignUp = loginMode === "signup";

  var html = '<div class="login-page"><div class="login-card">';
  html += '<div class="login-brand"><div class="brand-logo">D</div><div class="brand-name">Document AI</div></div>';

  if (isSignUp) {
    html += '<h1>Create your account</h1>';
    html += '<p class="login-sub">You will only see the documents you upload yourself.</p>';
  } else {
    html += '<h1>Sign in</h1>';
    html += '<p class="login-sub">Sign in to see your documents.</p>';
  }

  html += '<form id="login-form">';
  html += '<label for="login-username">Username</label>';
  html += '<input id="login-username" autocomplete="username" autofocus>';
  html += '<label for="login-password">Password</label>';
  if (isSignUp) {
    html += '<input id="login-password" type="password" autocomplete="new-password">';
    html += '<div class="login-hint">At least 8 characters.</div>';
  } else {
    html += '<input id="login-password" type="password" autocomplete="current-password">';
  }
  html += '<div id="login-error" class="login-error hidden"></div>';

  if (isSignUp) {
    html += '<button id="login-button" class="btn btn-primary" type="submit">Create account</button>';
  } else {
    html += '<button id="login-button" class="btn btn-primary" type="submit">Sign in</button>';
  }
  html += '</form>';

  if (isSignUp) {
    html += '<p class="login-switch">Already have an account? <a id="login-switch" href="#/login">Sign in</a></p>';
  } else {
    html += '<p class="login-switch">New here? <a id="login-switch" href="#/login">Create an account</a></p>';
  }
  html += '<p class="login-switch"><a href="#/">What is Document AI, and who can use it?</a></p>';
  html += '</div></div>';

  el("root").innerHTML = html;
  el("login-form").onsubmit = onLoginSubmitted;
  el("login-switch").onclick = onLoginSwitchClicked;
}

function onLoginSwitchClicked(event) {
  event.preventDefault();
  if (loginMode === "login") {
    loginMode = "signup";
  } else {
    loginMode = "login";
  }
  showLogin();
}

function showLoginError(message) {
  var box = el("login-error");
  box.textContent = message;
  box.classList.remove("hidden");
}

async function onLoginSubmitted(event) {
  event.preventDefault();

  var username = el("login-username").value;
  var password = el("login-password").value;
  if (username.trim() === "" || password === "") {
    showLoginError("Please type a username and a password.");
    return;
  }

  var address = "/auth/login";
  if (loginMode === "signup") {
    address = "/auth/signup";
  }

  var button = el("login-button");
  button.disabled = true;

  try {
    var user = await callApi(address, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: username, password: password })
    });
  } catch (error) {
    showLoginError(error.message);
    button.disabled = false;
    return;
  }

  currentUserName = user.username;
  loginMode = "login";
  if (location.hash === "#/home") {
    route();
  } else {
    location.hash = "#/home";
  }
}
