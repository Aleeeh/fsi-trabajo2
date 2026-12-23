const el = id => document.getElementById(id);
if (/Mac|iPhone|iPad/.test(navigator.platform)) document.querySelector("kbd").textContent = "⌘";
const names = {daisy:"Margarita", dandelion:"Diente de león", roses:"Rosa", sunflowers:"Girasol", tulips:"Tulipán"};
const percent = p => p === 0 ? "0 %" : p < .0001 ? "< 0,01 %" :
  p > .9999 ? "> 99,99 %" : (p*100).toLocaleString("es-ES",{minimumFractionDigits:2,maximumFractionDigits:2})+" %";
const rows = Object.keys(names).map(() => {
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = '<div class="pair"><span></span><span></span></div><div class="track"><div></div></div>';
  el("rows").append(row);
  return row;
});
function showScores(data, status) {
  const items = Object.entries(data || names).sort((a,b) => data ? b[1]-a[1] : 0);
  el("winner").textContent = data ? names[items[0][0]] : status;
  el("score").textContent = data ? percent(items[0][1]) : "";
  items.forEach(([key,p],i) => {
    const row = rows[i];
    row.querySelector("span").textContent = names[key];
    row.querySelector("span:last-child").textContent = data ? percent(p) : "—";
    row.querySelector(".track div").style.width = (data ? p*100 : 0)+"%";
  });
}
let request = 0, objectUrl;
function reset(status="Sin foto") {
  request++;
  el("error").hidden = true;
  el("photo").removeAttribute("src");
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  for (const id of ["clear","photo","tag"]) el(id).hidden = true;
  el("empty").hidden = false;
  for (const b of el("examples").children) b.setAttribute("aria-pressed","false");
  showScores(null,status);
}
async function classify(file,example) {
  reset("Analizando…");
  const current = request;
  try {
    if (example) {
      file = await (await fetch("/ejemplos/"+example+".jpg")).blob();
      if (current !== request) return;
    }
    if (!file || !["image/jpeg","image/png","image/webp"].includes(file.type))
      throw new Error("Selecciona una foto JPG, PNG o WebP.");
    if (file.size > 15*1024*1024) throw new Error("La foto supera los 15 MB. Elige otra más pequeña.");
    el("empty").hidden = true;
    el("clear").hidden = false;
    if (example) el(example).setAttribute("aria-pressed","true");
    const response = await fetch("/clasificar",{method:"POST",body:file,headers:{"X-Flora":"1"}});
    const result = await response.json();
    if (current !== request) return;
    if (!response.ok) throw new Error(result.error || "No se pudo analizar la foto.");
    objectUrl = URL.createObjectURL(file);
    el("photo").src = objectUrl;
    el("photo").classList.toggle("sample",!!example);
    el("tag").textContent = example ? "Ejemplo de entrenamiento" : file.name || "Foto pegada";
    el("photo").hidden = el("tag").hidden = false;
    showScores(result);
  } catch (error) {
    if (current !== request) return;
    reset();
    el("error").textContent = error instanceof TypeError || error instanceof SyntaxError ?
      "No se pudo conectar con Flora. Comprueba que la demo sigue abierta." : error.message;
    el("error").hidden = false;
  }
}
for (const [key,label] of Object.entries(names)) {
  const button = document.createElement("button");
  button.id = key;
  button.title = "Probar con "+label.toLowerCase();
  const img = new Image();
  img.src = "/ejemplos/"+key+".jpg";
  img.alt = label;
  button.append(img);
  button.onclick = () => classify(null,key);
  el("examples").append(button);
}
el("open").onclick = el("empty").onclick = () => el("file").click();
el("file").onchange = e => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) classify(file);
};
el("clear").onclick = () => reset();
el("about").onclick = () => el("modal").showModal();
document.addEventListener("paste",e => {
  if (!el("modal").open && e.clipboardData.files.length) classify(e.clipboardData.files[0]);
});
window.addEventListener("dragover",e => { e.preventDefault(); el("drop").hidden = el("modal").open; });
window.addEventListener("dragleave",e => { if (!e.relatedTarget) el("drop").hidden = true; });
window.addEventListener("drop",e => {
  e.preventDefault();
  el("drop").hidden = true;
  if (!el("modal").open) classify(e.dataTransfer.files[0]);
});
classify(null,"sunflowers");
