const $ = (id) => document.getElementById(id);
const NAMES = { GOOG: "Alphabet", MSFT: "Microsoft", NVDA: "NVIDIA" };
const EXAMPLES = [
  "What was NVIDIA's total revenue in fiscal 2024?",
  "Compare R&D spending as a share of revenue across all three companies in 2023",
  "What AI risks does each company describe?",
];

function el(tag, text, props = {}) {
  const node = Object.assign(document.createElement(tag), props);
  if (text) node.textContent = text;
  return node;
}

for (const text of EXAMPLES) {
  const b = el("button", text, { type: "button" });
  b.onclick = () => { $("q").value = text; $("form").requestSubmit(); };
  $("examples").append(b);
}

fetch("/api/health").then((r) => r.json()).then((h) => {
  if (!h.filings.length) return;
  const years = h.filings.map((f) => f.split(" ")[1]).sort();
  $("coverage").textContent =
    `Answers come only from ${h.filings.length} 10-K filings: Alphabet, Microsoft and NVIDIA, ${years[0]} to ${years.at(-1)}.`;
}).catch(() => {});

function step({ agent, message }) {
  const li = el("li");
  li.append(el("b", agent), " " + message);
  $("steps").append(li);
}

function fail(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

// Turn [3] or [1, 4] into links to the excerpt. Everything is inserted as text, never as HTML.
function renderAnswer(text, count) {
  const box = $("answer");
  box.replaceChildren();
  for (const part of text.split(/(\[\d+(?:\s*,\s*\d+)*\])/)) {
    if (!/^\[\d/.test(part)) { box.append(part); continue; }
    for (const n of part.match(/\d+/g).map(Number)) {
      if (n < 1 || n > count) continue;
      const a = el("a", String(n), { href: `#source-${n}`, className: "cite", title: `Excerpt ${n}` });
      a.onclick = () => { $(`source-${n}`).open = true; };
      box.append(a);
    }
  }
}

function renderResult(r) {
  renderAnswer(r.answer, r.sources.length);
  $("reasoning").textContent = r.reasoning;
  $("searches").replaceChildren(...r.sub_queries.map((s) =>
    el("li", s.ticker ? `${s.query} (${NAMES[s.ticker] || s.ticker})` : s.query)));
  const ordered = [...r.sources].sort((a, b) => b.cited - a.cited || a.n - b.n);
  $("sources").replaceChildren(...ordered.map((s) => {
    const d = el("details", "", { id: `source-${s.n}` });
    const section = s.section ? `, Item ${s.section}` : "";
    d.append(el("summary", `${s.n}. ${NAMES[s.company] || s.company} 10-K ${s.year}${section}${s.cited ? "" : " (not cited)"}`));
    d.append(el("div", s.excerpt, { className: "excerpt" }));
    if (s.url.startsWith("https://www.sec.gov/")) {
      d.append(el("a", "Open the filing on sec.gov", { href: s.url, target: "_blank", rel: "noopener" }));
    }
    return d;
  }));
  $("result").hidden = false;
}

async function ask(query) {
  const res = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Please ask a question of 5 to 400 characters.");
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let finished = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const event = block.match(/^event: (.+)$/m)?.[1];
      const data = block.match(/^data: (.+)$/m)?.[1];
      if (!event || !data) continue;
      const payload = JSON.parse(data);
      if (event === "step") step(payload);
      if (event === "answer") { finished = true; renderResult(payload); }
      if (event === "failed") throw new Error(payload.message);
    }
  }
  if (!finished) throw new Error("The connection closed before the answer arrived. Please try again.");
}

$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("form").requestSubmit(); }
});

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if ($("go").disabled) return;
  const query = $("q").value.trim();
  $("asked").textContent = query;
  $("steps").replaceChildren();
  $("steps").classList.add("busy");
  $("error").hidden = $("result").hidden = true;
  $("run").hidden = false;
  $("go").disabled = true;
  try {
    await ask(query);
  } catch (err) {
    fail(err instanceof TypeError ? "Couldn't reach the server. Check your connection and try again." : err.message);
  } finally {
    $("go").disabled = false;
    $("steps").classList.remove("busy");
  }
});
