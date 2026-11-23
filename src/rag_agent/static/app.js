const sessionId = (() => {
  const key = "rag-session-id";
  let id = localStorage.getItem(key);
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem(key, id);
  }
  return id;
})();

const transcript = document.getElementById("transcript");
const form = document.getElementById("chat-form");
const questionEl = document.getElementById("question");
const sendBtn = document.getElementById("send-btn");
const ingestBtn = document.getElementById("ingest-btn");
const resetBtn = document.getElementById("reset-btn");
const fileInput = document.getElementById("file-input");
const naiveToggle = document.getElementById("naive-toggle");
const hint = document.getElementById("status-hint");

function headers(extra = {}) {
  return { "X-Session-Id": sessionId, ...extra };
}

function setHint(text, isError = false) {
  hint.textContent = text || "";
  hint.classList.toggle("error", Boolean(isError));
}

function addBubble(role, text, sources = []) {
  const empty = transcript.querySelector(".empty");
  if (empty) empty.remove();
  const el = document.createElement("article");
  el.className = `bubble ${role}`;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = role === "user" ? "You" : "Assistant";
  el.appendChild(who);
  const body = document.createElement("div");
  body.textContent = text;
  el.appendChild(body);
  if (sources.length) {
    const row = document.createElement("div");
    row.className = "sources";
    const names = [...new Set(sources.map((s) => s.source))];
    for (const name of names) {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = name;
      row.appendChild(chip);
    }
    el.appendChild(row);
  }
  transcript.appendChild(el);
  transcript.scrollTop = transcript.scrollHeight;
}

function ensureEmptyState() {
  if (!transcript.children.length) {
    const p = document.createElement("p");
    p.className = "empty";
    p.textContent = "Ask a question that only your files can answer.";
    transcript.appendChild(p);
  }
}

async function refreshStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  document.getElementById("chat-model").textContent = data.chat_model;
  document.getElementById("embed-model").textContent = data.embed_model;
  document.getElementById("chunk-count").textContent = data.ready
    ? String(data.chunks)
    : "not indexed";
  const list = document.getElementById("file-list");
  list.innerHTML = "";
  for (const name of data.files || []) {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = name;
    list.appendChild(chip);
  }
  if (!data.ready) setHint("Index is empty. Click Re-index.");
  else setHint(`${data.file_count} files · ${data.chunks} chunks`);
  return data;
}

async function parseError(res) {
  try {
    const data = await res.json();
    return data.detail || JSON.stringify(data);
  } catch {
    return res.statusText;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question) return;
  addBubble("user", question);
  questionEl.value = "";
  sendBtn.disabled = true;
  setHint("Thinking…");
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: headers({ "Content-Type": "application/json" }),
      body: JSON.stringify({ question, agent: naiveToggle.checked }),
    });
    if (!res.ok) throw new Error(await parseError(res));
    const data = await res.json();
    addBubble("assistant", data.answer || "(empty)", data.retrieved || []);
    const latency = data.latency_ms != null ? ` · ${data.latency_ms} ms` : "";
    setHint((data.mode === "agent" ? "Agent" : "Production") + latency);
  } catch (err) {
    addBubble("assistant", err.message || "Request failed");
    setHint(err.message, true);
  } finally {
    sendBtn.disabled = false;
    questionEl.focus();
  }
});

ingestBtn.addEventListener("click", async () => {
  ingestBtn.disabled = true;
  setHint("Indexing…");
  try {
    const res = await fetch("/api/ingest", { method: "POST" });
    if (!res.ok) throw new Error(await parseError(res));
    const data = await res.json();
    await refreshStatus();
    setHint(`Indexed ${data.chunks} chunks`);
  } catch (err) {
    setHint(err.message, true);
  } finally {
    ingestBtn.disabled = false;
  }
});

fileInput.addEventListener("change", async () => {
  if (!fileInput.files.length) return;
  const body = new FormData();
  for (const file of fileInput.files) body.append("files", file);
  setHint("Uploading and indexing…");
  try {
    const res = await fetch("/api/upload", { method: "POST", body, headers: headers() });
    if (!res.ok) throw new Error(await parseError(res));
    await refreshStatus();
    setHint("Files indexed");
  } catch (err) {
    setHint(err.message, true);
  } finally {
    fileInput.value = "";
  }
});

resetBtn.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST", headers: headers() });
  transcript.innerHTML = "";
  ensureEmptyState();
  setHint("New chat");
});

questionEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

ensureEmptyState();
refreshStatus().catch((err) => setHint(err.message, true));
