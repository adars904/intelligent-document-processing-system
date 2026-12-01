// overview.js - the public "Overview" page. It explains the product in plain words.
// It does not talk to the API. Everything here is fixed text.

// "works" lists what the system does today. "next" lists what is planned but not built.
var INDUSTRIES = [
  { name: "Banks and financial institutions", text: "Customer onboarding, loan paperwork and invoices.",
    works: ["Invoices", "ID documents", "Forms"], next: ["Loan applications (read as forms today)"] },
  { name: "Insurance companies", text: "Claim forms and customer details.",
    works: ["Claim forms (read as forms)", "ID documents"], next: ["Policy documents"] },
  { name: "HR and recruitment", text: "Résumés turned into organised candidate records.",
    works: ["Résumés", "ID documents"], next: [] },
  { name: "Hospitals", text: "Patient registration and administrative details.",
    works: ["Registration forms", "ID documents"], next: ["Clinical documents (not planned)"] },
  { name: "Universities and colleges", text: "Admission forms, certificates and ID checks.",
    works: ["Forms", "Certificates", "ID documents"], next: [] },
  { name: "Government offices", text: "Certificates, applications and identity documents.",
    works: ["Certificates", "Forms", "ID documents"], next: [] },
  { name: "Accounting firms", text: "Invoice numbers, dates and amounts, ready for your books.",
    works: ["Invoices"], next: ["Line items"] },
  { name: "E-commerce companies", text: "Seller registration and invoices.",
    works: ["Invoices", "ID documents"], next: ["Business verification documents"] },
  { name: "Legal firms", text: "Application forms today. Contracts are the next step.",
    works: ["Forms"], next: ["Contracts"] },
  { name: "Logistics and supply chain", text: "Supplier invoices today. Shipping paperwork next.",
    works: ["Invoices"], next: ["Delivery receipts", "Purchase orders", "Shipping documents"] }
];

var DOCUMENT_TYPE_TEXT = [
  { name: "Invoices", text: "Invoice number, dates, subtotal, tax, total, GSTIN, vendor." },
  { name: "ID documents", text: "Name, ID number, date of birth, address. Aadhaar numbers are masked." },
  { name: "Forms", text: "Every labelled field and its value, plus ticked boxes." },
  { name: "Résumés", text: "Contact details, education, skills and work experience." },
  { name: "Certificates", text: "Holder, institution, roll number, marks, result and subject-wise marks." }
];

// Scroll smoothly to a part of this page. (We cannot use "#how" links, because the
// address after # is used to choose the page.)
function scrollToSection(id) {
  var target = el(id);
  if (target !== null) {
    target.scrollIntoView({ behavior: "smooth" });
  }
}

function industriesHtml() {
  var html = '<div class="grid grid-2">';
  for (var i = 0; i < INDUSTRIES.length; i++) {
    var item = INDUSTRIES[i];
    html += '<div class="card industry"><h3>' + item.name + '</h3><p>' + item.text + '</p><div class="tags">';
    for (var j = 0; j < item.works.length; j++) {
      html += '<span class="tag tag-now">✓ ' + item.works[j] + '</span>';
    }
    for (var k = 0; k < item.next.length; k++) {
      html += '<span class="tag tag-next">Next: ' + item.next[k] + '</span>';
    }
    html += '</div></div>';
  }
  html += '</div>';
  return html;
}

function documentTypesHtml() {
  var html = '<div class="grid grid-5">';
  for (var i = 0; i < DOCUMENT_TYPE_TEXT.length; i++) {
    html += '<div class="card"><h3>' + DOCUMENT_TYPE_TEXT[i].name + '</h3><p class="muted small">' + DOCUMENT_TYPE_TEXT[i].text + '</p></div>';
  }
  html += '</div>';
  return html;
}

function showOverview() {
  var html = "";

  html += '<div class="site-nav">';
  html += '<a class="brand" href="#/"><div class="brand-logo">D</div><div><div class="brand-name">Document AI</div><div class="brand-tag">Paperwork, made simple</div></div></a>';
  html += '<div class="site-links">';
  html += '<a href="javascript:scrollToSection(\'how\')">How it works</a>';
  html += '<a href="javascript:scrollToSection(\'types\')">Document types</a>';
  html += '<a href="javascript:scrollToSection(\'who\')">Who uses it</a>';
  html += '<a href="javascript:scrollToSection(\'trust\')">Security</a>';
  html += '<a class="btn btn-primary" href="#/home">Open the app</a>';
  html += '</div></div>';

  html += '<div class="wrap">';

  // hero
  html += '<div class="hero"><div>';
  html += '<div class="eyebrow">Reads documents. Checks its own work. Asks a person when unsure.</div>';
  html += '<h1>Turn scanned documents into clean, checked data</h1>';
  html += '<p>Upload an invoice, ID, form, résumé or certificate. Document AI reads it, fills in the details, and sends only the uncertain parts to a person to check.</p>';
  html += '<a class="btn btn-primary" href="#/upload">Try the app →</a> &nbsp; <a class="btn" href="javascript:scrollToSection(\'who\')">See who uses it</a>';
  html += '</div>';

  html += '<div class="card example-card">';
  html += '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px"><div><b>invoice_scan_0412.pdf</b><div class="muted small">Example · Invoice</div></div><span class="pill pill-check">Needs a check</span></div>';
  html += '<div class="kv"><span class="muted">Invoice number</span><b>INV-2023-8529</b></div>';
  html += '<div class="kv"><span class="muted">Total</span><b>₹1,06,807.70</b></div>';
  html += '<div class="kv"><span class="muted">Vendor</span><b>Zenith Software Pvt Ltd</b></div>';
  html += '<div class="kv doubt"><span>GSTIN</span><b>07BNDCS7688P1ZK</b></div>';
  html += '<p class="small" style="margin-top:12px;color:var(--amber-text)">One detail needs a quick look before this is saved.</p>';
  html += '</div></div>';

  // facts
  html += '<div class="grid grid-3" style="margin-bottom:8px">';
  html += '<div class="card"><div class="stat-number">5</div><div class="stat-label">document types read</div></div>';
  html += '<div class="card"><div class="stat-number">2×</div><div class="stat-label">text is read twice to catch mistakes</div></div>';
  html += '<div class="card"><div class="stat-number">Masked</div><div class="stat-label">Aadhaar numbers hidden by default</div></div>';
  html += '</div>';

  // how it works
  html += '<div class="section" id="how"><h2>How it works</h2><p class="lead">Three steps. You only spend time on the documents that need it.</p>';
  html += '<div class="grid grid-3">';
  html += '<div class="card"><div class="num">1</div><h3>Upload</h3><p class="muted">Drop in scans, photos or PDFs. One at a time or in batches.</p></div>';
  html += '<div class="card"><div class="num">2</div><h3>We read and fill in</h3><p class="muted">The system identifies the document, reads it twice, and fills in the details. It checks that totals add up and ID numbers are valid.</p></div>';
  html += '<div class="card"><div class="num">3</div><h3>You check what is flagged</h3><p class="muted">Clear documents are ready to use. Uncertain ones wait for a person, who confirms or fixes them and saves to your database.</p></div>';
  html += '</div></div>';

  // document types
  html += '<div class="section" id="types"><h2>Five document types, read today</h2><p class="lead">Each type has a fixed list of details, so the results are always laid out the same way.</p>';
  html += documentTypesHtml() + '</div>';

  // industries
  html += '<div class="section" id="who"><h2>Built for teams that handle paperwork</h2><p class="lead">Where Document AI fits today, and what is planned next. Green means it works now.</p>';
  html += industriesHtml();
  html += '<p class="muted small" style="margin-top:16px">Accuracy depends on scan quality. Important decisions should always have a person in the loop, which is why uncertain results are sent for checking.</p></div>';

  // trust
  html += '<div class="section" id="trust"><h2>Built to be trusted</h2><p class="lead">Mistakes in financial and identity records are costly, so the system is cautious by design.</p>';
  html += '<div class="grid grid-3">';
  html += '<div class="card"><h3>Every result is checked</h3><p class="muted">Totals must add up, marks must match, and ID numbers must pass their own check digits.</p></div>';
  html += '<div class="card"><h3>A person stays in control</h3><p class="muted">Anything the system is unsure about waits for a human to confirm. Every change is recorded.</p></div>';
  html += '<div class="card"><h3>Your data stays yours</h3><p class="muted">Results are saved to your own database. Personal ID numbers are hidden except the last four digits.</p></div>';
  html += '</div></div>';

  html += '<div class="banner"><div><h2 style="font-size:26px;font-weight:800">See it with your own documents</h2><p style="opacity:.85;margin-top:6px">It takes a few seconds per document.</p></div><a class="btn" href="#/upload">Upload a document</a></div>';

  html += '<div class="footer">Document AI · an open project. Source code and documentation are on GitHub.</div>';
  html += '</div>';

  el("root").innerHTML = html;
}
