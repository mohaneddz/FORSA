const unavailable = "Information non disponible dans les documents fournis.";
const question = document.querySelector("#question");
const answer = document.querySelector("#answer");
const reply = document.querySelector("#reply");
const status = document.querySelector("#status");
const sources = document.querySelector("#sources");
const history = document.querySelector("#history");

async function post(path, text) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ equipe: "web", question: { web: { q1: text } } }),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail);
  return body;
}

function showSources(passages) {
  sources.replaceChildren(...passages.map(({ source, score, excerpt }) => {
    const item = document.createElement("li");
    const head = document.createElement("header");
    const name = document.createElement("span");
    const value = document.createElement("span");
    const bar = document.createElement("meter");
    const text = document.createElement("p");
    name.textContent = source;
    value.textContent = score.toFixed(2);
    bar.value = score;
    text.dir = "auto";
    text.textContent = excerpt.replace(/^#+\s*/gm, "");
    head.append(name, value);
    item.append(head, bar, text);
    return item;
  }));
}

function remember(text) {
  const item = document.createElement("li");
  const button = document.createElement("button");
  button.dir = "auto";
  button.textContent = text;
  button.addEventListener("click", () => ask(text));
  item.append(button);
  history.prepend(item);
}

async function ask(text) {
  answer.hidden = false;
  document.querySelector("#asked").textContent = text;
  status.hidden = true;
  reply.textContent = "Recherche dans les documents…";
  showSources([]);
  try {
    const retrieved = await post("/api/chat/sources", text);
    showSources(retrieved.passages);
    const result = await post("/api/chat/", text);
    reply.textContent = result.reponses.web.q1;
    const refused = result.reponses.web.q1 === unavailable;
    status.hidden = false;
    status.classList.toggle("refused", refused);
    status.textContent = refused ? "Hors des documents" : `Fondée sur ${retrieved.passages.length} passages`;
  } catch (error) {
    reply.textContent = error.message;
  }
}

document.querySelector("#ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text) return;
  question.value = "";
  remember(text);
  ask(text);
});
