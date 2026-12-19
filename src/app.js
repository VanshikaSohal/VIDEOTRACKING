(function () {
const {
  assets, trackers, metrics, overview, pipelineData, parameterGroups,
  summaryResults, sequenceResults, curveFigures, glossaryItems, references,
} = window.MOT17Data;

const report = document.querySelector("#report");
const navLinks = [...document.querySelectorAll(".sidebar nav a")];
const esc = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));
const section = (id, number, title, content, intro = "") => `
  <section class="section" id="${id}">
    <p class="section-kicker">${number} / ${title}</p>
    <h2>${title}</h2>
    ${intro ? `<p class="section-intro">${intro}</p>` : ""}
    ${content}
  </section>`;

function figureMarkup({ src, alt, caption, ratio = "16-9", interactive = true }) {
  return `<figure class="figure">
    <div class="figure-media ratio-${ratio}" data-interactive="${interactive}" data-src="${esc(src)}" data-alt="${esc(alt)}" data-caption="${esc(caption)}">
      <img src="public/assets/${esc(src)}" alt="${esc(alt)}" loading="lazy">
      <div class="placeholder"><span>Placeholder: ${esc(src)}</span><small>add to public/assets/</small></div>
    </div>
    ${caption ? `<figcaption>${esc(caption)}</figcaption>` : ""}
  </figure>`;
}

function overviewSection() {
  const seqList = overview.sequences.join(", ");
  return `<section class="section" id="overview">
    <p class="section-kicker">MOT17</p>
    <h1>${esc(overview.title)}</h1>
    <p class="byline">${esc(overview.authors)}</p>
    <p class="abstract">${esc(overview.abstract)}</p>
    <div class="note"><p><strong>Fair comparison:</strong> all three trackers use identical pre-computed YOLOv8n detections, so differences come only from tracking and association.</p></div>
    <h3>Why seven sequences</h3>
    <p class="small-note">MOT17 gives three variants per sequence (FRCNN, DPM, SDP) with identical image frames that differ only in their bundled detector files. Since all trackers use our own YOLOv8n detections, all 21 sequences would give identical results, so seven unique sequences are evaluated: ${esc(seqList)}.</p>
  </section>`;
}

function pipelineSection() {
  const tabs = trackers.map((name, i) => `<button class="tab" role="tab" id="pipe-tab-${i}" aria-controls="pipe-panel" aria-selected="${i === 0}" data-pipeline="${esc(name)}">${esc(name)}</button>`).join("");
  return section("pipelines", "02", "Pipelines", `
    <div class="tabs" role="tablist" aria-label="Tracking pipeline">${tabs}</div>
    <div class="tab-panel" id="pipe-panel" role="tabpanel" aria-labelledby="pipe-tab-0"></div>
    <div class="common-strip" aria-label="Common evaluation pipeline"><span>YOLOv8n</span><span class="arrow">→</span><span>three trackers</span><span class="arrow">→</span><span>TrackEval</span></div>`);
}

function renderPipeline(name) {
  const item = pipelineData[name];
  const flow = item.steps.map(([label, explanation], i) => `
    <span class="flow-item">
      <button class="flow-box${i === 0 ? " selected" : ""}" data-explanation="${esc(explanation)}">${esc(label)}</button>
      ${i < item.steps.length - 1 ? '<span class="flow-arrow" aria-hidden="true">→</span>' : ""}
    </span>`).join("");
  document.querySelector("#pipe-panel").innerHTML = `
    <div class="pipeline-content">
      <div>
        <div class="flow" aria-label="${esc(name)} steps">${flow}</div>
        <p class="step-explanation" aria-live="polite">${esc(item.steps[0][1])}</p>
      </div>
      <div class="uses-panel"><h3>What it uses</h3><dl>${item.uses.map(([term, value]) => `<div><dt>${esc(term)}</dt><dd class="${value.includes("=") || value.includes("[") ? "formula" : ""}">${esc(value)}</dd></div>`).join("")}</dl></div>
      <div class="pipeline-figure">${figureMarkup({ ...item, src: item.image, ratio: item.ratio })}</div>
    </div>`;
  document.querySelectorAll("[data-pipeline]").forEach((tab, i) => {
    tab.setAttribute("aria-selected", String(tab.dataset.pipeline === name));
    tab.tabIndex = tab.dataset.pipeline === name ? 0 : -1;
    tab.id = `pipe-tab-${i}`;
  });
  document.querySelector("#pipe-panel").setAttribute("aria-labelledby", `pipe-tab-${trackers.indexOf(name)}`);
  activateFigures();
}

function parametersSection() {
  const cards = parameterGroups.map((group) => `<article class="parameter-card">
    <h3>${esc(group.title)}</h3>
    <table><tbody>${group.rows.map(([label, value, important]) => `<tr><td>${esc(label)}</td><td>${important ? `<mark class="important">${esc(value)}</mark>` : esc(value)}</td></tr>`).join("")}</tbody></table>
  </article>`).join("");
  return section("parameters", "03", "Parameters", `<div class="parameter-grid">${cards}</div>`);
}

function bestMetricForTracker(metric) {
  return Math.max(...summaryResults[metric].map(Number));
}

function resultsSection() {
  const rows = metrics.map((metric) => {
    const values = summaryResults[metric];
    const best = bestMetricForTracker(metric);
    return `<tr><th scope="row">${metric}</th>${values.map((value) => `<td class="${Number(value) === best ? "best" : ""}">${value}</td>`).join("")}</tr>`;
  }).join("");
  const metricPills = metrics.map((metric, i) => `<button class="pill" data-summary-metric="${metric}" aria-pressed="${i === 0}">${metric}</button>`).join("");
  const trackerTabs = trackers.map((tracker, i) => `<button class="tab" role="tab" aria-selected="${i === 0}" data-sequence-tracker="${esc(tracker)}">${esc(tracker)}</button>`).join("");
  return section("results", "04", "Results", `
    <div class="subsection-heading"><h3>Combined results</h3><span class="eyebrow">Table IV</span></div>
    <div class="table-wrap"><table class="data-table"><thead><tr><th>Metric</th>${trackers.map((t) => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
    <p class="legend">Yellow marks the best value in each row. HOTA = sqrt(DetA x AssA).</p>
    <div class="subsection">
      <div class="subsection-heading"><h3>Metric comparison</h3></div>
      <div class="pills" role="group" aria-label="Select metric">${metricPills}</div>
      <div class="bar-chart" id="summary-chart" aria-label="Selected metric comparison"></div>
    </div>
    <div class="subsection">
      <div class="subsection-heading"><h3>Per-sequence results</h3><span class="eyebrow">Tables I–III</span></div>
      <div class="tabs sequence-table-tabs" role="tablist" aria-label="Per-sequence tracker">${trackerTabs}</div>
      <div id="sequence-table"></div>
    </div>
    <div class="subsection">
      <div class="subsection-heading"><h3>Sequence explorer</h3></div>
      <div class="chart-controls">
        <label for="sequence-metric">Metric</label><select class="select" id="sequence-metric">${metrics.map((m) => `<option>${m}</option>`).join("")}</select>
        <label for="sequence-mode">View</label><select class="select" id="sequence-mode"><option value="all">All three trackers</option><option value="single">One tracker</option></select>
        <label for="sequence-tracker">Tracker</label><select class="select" id="sequence-tracker">${trackers.map((t) => `<option>${esc(t)}</option>`).join("")}</select>
      </div>
      <div class="sequence-chart" id="sequence-chart" role="img" aria-label="Per-sequence metric comparison"></div>
      <div class="chart-legend">${trackers.map((t, i) => `<span style="--swatch:${["#1f6f6b", "#4b9990", "#91bdb4"][i]}">${esc(t)}</span>`).join("")}</div>
      <div class="tooltip" id="chart-tooltip" role="status"></div>
    </div>`);
}

function renderSummaryChart(metric) {
  const values = summaryResults[metric].map(Number);
  const max = Math.max(...values);
  document.querySelector("#summary-chart").innerHTML = trackers.map((tracker, i) => `
    <div class="bar-row"><span>${esc(tracker)}</span><div class="bar-track"><div class="bar-fill" style="--width:${values[i]}%"></div></div><strong>${summaryResults[metric][i]}</strong></div>`).join("");
}

function renderSequenceTable(tracker) {
  const rows = sequenceResults[tracker];
  const maxima = metrics.map((_, column) => Math.max(...rows.slice(0, 7).map((row) => Number(row[column + 1]))));
  document.querySelector("#sequence-table").innerHTML = `<div class="table-wrap"><table class="data-table">
    <thead><tr><th>Seq</th>${metrics.map((metric) => `<th>${metric}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((row) => `<tr class="${row[0] === "Avg" ? "avg-row" : ""}"><th scope="row">${row[0] === "Avg" ? "Avg" : `MOT17-${row[0]}`}</th>${row.slice(1).map((value, i) => `<td class="${row[0] !== "Avg" && Number(value) === maxima[i] ? "best" : ""}">${value}</td>`).join("")}</tr>`).join("")}</tbody>
  </table></div>`;
  document.querySelectorAll("[data-sequence-tracker]").forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.sequenceTracker === tracker)));
}

function renderSequenceChart() {
  const metric = document.querySelector("#sequence-metric").value;
  const mode = document.querySelector("#sequence-mode").value;
  const chosen = document.querySelector("#sequence-tracker").value;
  const trackersShown = mode === "all" ? trackers : [chosen];
  const col = metrics.indexOf(metric) + 1;
  const values = trackersShown.flatMap((tracker) => sequenceResults[tracker].slice(0, 7).map((row) => Number(row[col])));
  const max = Math.max(...values);
  const classes = ["", "tracker-1", "tracker-2"];
  const chart = document.querySelector("#sequence-chart");
  chart.innerHTML = overview.sequences.map((sequence, seqIndex) => {
    const bars = trackersShown.map((tracker) => {
      const trackerIndex = trackers.indexOf(tracker);
      const value = Number(sequenceResults[tracker][seqIndex][col]);
      return `<button class="sequence-bar ${classes[trackerIndex]}" style="height:${value / max * 100}%" aria-label="${esc(tracker)}, ${sequence}, ${metric}: ${value.toFixed(2)}" data-tracker="${esc(tracker)}" data-sequence="${sequence}" data-metric="${metric}" data-value="${value.toFixed(2)}"></button>`;
    }).join("");
    return `<div class="sequence-group">${bars}<span class="sequence-label">${sequence.slice(-2)}</span></div>`;
  }).join("");
  chart.setAttribute("aria-label", `${metric} by sequence for ${trackersShown.join(", ")}`);
}

function curvesSection() {
  const figures = curveFigures.map((figure) => figureMarkup({ ...figure, ratio: "4-3" })).join("");
  const options = curveFigures.map(({ tracker }) => `<option>${esc(tracker)}</option>`).join("");
  return section("curves", "05", "Curves", `
    <label class="chart-controls curve-selector" for="curve-select">Tracker <select class="select" id="curve-select">${options}</select></label>
    <div class="curve-grid">${figures}</div><div class="large-curve" id="large-curve"></div>
    <p class="curve-note">Curves generated by TrackEval over alpha thresholds 0 to 1: HOTA, DetA, AssA, DetRe, DetPr, AssRe, AssPr, LocA.</p>`);
}

function discussionSection() {
  const disclosures = [
    ["Key findings", `<p>BoTSORT+FastReID is best on HOTA, DetA, AssA, and IDF1. Kalman Filter is best on LocA, MOTA, and MOTP. DiffMOT has the lowest AssA (29.07) and IDF1 (37.74).</p><p>MOT17-11 is the strongest sequence for all three trackers (HOTA 51.91, 48.46, 49.68); MOT17-02 and MOT17-13 are the weakest. DiffMOT's AssA drops to the 22–27 range on sequences 02, 04, and 05.</p>`],
    ["Association drives the difference", `<p>The detection gap is narrow (DetA 38.60–40.11), while the association gap is larger (AssA 29.07–47.92), so association strategy is the dominant factor.</p><p>The Hungarian algorithm is optimal for its input cost matrix; it cannot correct a poor cost. In crowded scenes, overlapping boxes can produce near-equal IoU scores. IoU-only matching can then select the wrong track and cause ID switches, while ReID embeddings can remain discriminative.</p>`],
    ["Trade-off", `<p>BoTSORT+FastReID needs an extra ReID forward pass per detection, so it is more expensive than the Kalman Filter.</p>`],
    ["Limitations and future work", `<p>This evaluation covers seven unique sequences. Future work: extend to all MOT17 sequences and MOT20, try larger YOLO variants, and investigate a hybrid of diffusion motion modeling and ReID.</p>`],
  ].map(([title, body]) => `<details class="disclosure"><summary>${title}</summary><div class="disclosure-body">${body}</div></details>`).join("");
  return section("discussion", "06", "Discussion", disclosures);
}

function glossarySection() {
  return section("glossary", "07", "Glossary", `<div class="glossary-grid">${glossaryItems.map(([term, definition]) => `<details class="disclosure"><summary>${esc(term)}</summary><div class="disclosure-body"><p>${esc(definition)}</p></div></details>`).join("")}</div>`);
}

function addQualitativeExamples() {
  const examples = [
    { src: assets.kalmanExample, alt: "Qualitative tracking example for Kalman Filter", caption: "" },
    { src: assets.botsortExample, alt: "Qualitative tracking example for BoTSORT+FastReID", caption: "" },
  ];
  Promise.all(examples.map((figure) => new Promise((resolve) => {
    const image = new Image();
    image.onload = () => resolve(figure);
    image.onerror = () => resolve(null);
    image.src = `public/assets/${figure.src}`;
  }))).then((loaded) => {
    const available = loaded.filter(Boolean);
    if (!available.length) return;
    const markup = section("qualitative", "05a", "Qualitative example", `
      <p class="section-intro">Same sequence and frame. No tracking video exists for DiffMOT.</p>
      <div class="curve-grid">${available.map((figure) => figureMarkup({ ...figure, ratio: "16-9" })).join("")}</div>`);
    document.querySelector("#curves").insertAdjacentHTML("afterend", markup);
    activateFigures();
    document.querySelectorAll(".section").forEach((element) => observer.observe(element));
  });
}

function repositorySection() {
  const tree = `VIDEOTRACKING/
├── KALMAN-YOLO/
├── DiffMOT-main/
└── BOTSORT-FASTREID/`;
  const commands = [
    ["Kalman Filter", "cd KALMAN-YOLO<br>python yolomot.py"],
    ["DiffMOT", "cd DiffMOT-main<br>python main.py --config configs/mot17_test.yaml"],
    ["BoTSORT+FastReID", "cd BOTSORT-FASTREID<br>python botsort_mot.py"],
  ].map(([title, command]) => `<article class="command"><h3>${title}</h3><code>${command}</code></article>`).join("");
  const refs = references.map((reference) => `<li>${esc(reference)}</li>`).join("");
  return section("repository", "08", "Repository", `
    <pre class="repo-tree">${tree}</pre>
    <div class="subsection-heading"><h3>Run commands</h3></div><div class="repo-commands">${commands}</div>
    <div class="link-list"><a href="https://github.com/VanshikaSohal/VIDEOTRACKING">Project repository</a></div>
    <div class="subsection"><h3>References</h3><p class="small-note">Selected references cited by this project.</p><ol class="references">${refs}</ol></div>`);
}

function activateFigures() {
  document.querySelectorAll(".figure-media").forEach((media) => {
    if (media.dataset.bound) return;
    media.dataset.bound = "true";
    const img = media.querySelector("img");
    const placeholder = media.querySelector(".placeholder");
    img.addEventListener("error", () => {
      img.style.display = "none";
      placeholder.hidden = false;
      media.classList.remove("has-image");
      media.classList.remove("figure-clickable");
    });
    img.addEventListener("load", () => {
      img.classList.add("is-loaded");
      placeholder.hidden = true;
      media.classList.add("has-image");
      if (media.dataset.interactive === "true") media.classList.add("figure-clickable");
    });
    if (img.complete) {
      if (img.naturalWidth) {
        img.classList.add("is-loaded");
        placeholder.hidden = true;
        media.classList.add("has-image");
        if (media.dataset.interactive === "true") media.classList.add("figure-clickable");
      }
      else {
        img.style.display = "none";
        placeholder.hidden = false;
        media.classList.remove("has-image");
        media.classList.remove("figure-clickable");
      }
    }
  });
}

report.innerHTML = [
  overviewSection(), pipelineSection(), parametersSection(), resultsSection(),
  curvesSection(), discussionSection(), glossarySection(), repositorySection(),
].join("");

renderPipeline(trackers[0]);
renderSummaryChart(metrics[0]);
renderSequenceTable(trackers[0]);
renderSequenceChart();
activateFigures();
addQualitativeExamples();

document.addEventListener("click", (event) => {
  const pipelineTab = event.target.closest("[data-pipeline]");
  if (pipelineTab) renderPipeline(pipelineTab.dataset.pipeline);
  const flowBox = event.target.closest(".flow-box");
  if (flowBox) {
    document.querySelectorAll(".flow-box").forEach((box) => box.classList.remove("selected"));
    flowBox.classList.add("selected");
    document.querySelector(".step-explanation").textContent = flowBox.dataset.explanation;
  }
  const metricButton = event.target.closest("[data-summary-metric]");
  if (metricButton) {
    document.querySelectorAll("[data-summary-metric]").forEach((button) => button.setAttribute("aria-pressed", String(button === metricButton)));
    renderSummaryChart(metricButton.dataset.summaryMetric);
  }
  const sequenceTab = event.target.closest("[data-sequence-tracker]");
  if (sequenceTab) renderSequenceTable(sequenceTab.dataset.sequenceTracker);
  const media = event.target.closest(".figure-media.figure-clickable");
  if (media) openLightbox(media.dataset.src, media.dataset.alt, media.dataset.caption);
});

document.querySelectorAll("#sequence-metric, #sequence-mode, #sequence-tracker").forEach((select) => select.addEventListener("change", renderSequenceChart));
document.querySelector("#sequence-mode").addEventListener("change", () => {
  document.querySelector("#sequence-tracker").disabled = document.querySelector("#sequence-mode").value === "all";
});
document.querySelector("#curve-select").addEventListener("change", (event) => {
  const selected = curveFigures.find((figure) => figure.tracker === event.target.value);
  const large = document.querySelector("#large-curve");
  large.innerHTML = figureMarkup({ ...selected, ratio: "4-3" });
  activateFigures();
});
document.querySelector("#curve-select").dispatchEvent(new Event("change"));

const lightbox = document.querySelector("#lightbox");
function openLightbox(src, alt, caption) {
  const image = lightbox.querySelector("img");
  image.src = `public/assets/${src}`;
  image.alt = alt;
  lightbox.querySelector("p").textContent = caption;
  lightbox.hidden = false;
  lightbox.querySelector("button").focus();
}
function closeLightbox() {
  lightbox.hidden = true;
  lightbox.querySelector("img").removeAttribute("src");
}
lightbox.querySelector("button").addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (event) => { if (event.target === lightbox) closeLightbox(); });
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !lightbox.hidden) closeLightbox();
  if (event.key === "Tab" && !lightbox.hidden) {
    event.preventDefault();
    lightbox.querySelector("button").focus();
  }
});

const menuButton = document.querySelector(".menu-toggle");
menuButton.addEventListener("click", () => {
  const sidebar = document.querySelector(".sidebar");
  const open = sidebar.classList.toggle("open");
  menuButton.setAttribute("aria-expanded", String(open));
});
navLinks.forEach((link) => link.addEventListener("click", () => {
  document.querySelector(".sidebar").classList.remove("open");
  menuButton.setAttribute("aria-expanded", "false");
}));

const observer = new IntersectionObserver((entries) => {
  const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
  if (!visible) return;
  navLinks.forEach((link) => {
    const active = link.hash === `#${visible.target.id}`;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}, { rootMargin: "-15% 0px -65% 0px", threshold: [0, .1, .3, .6] });
document.querySelectorAll(".section").forEach((element) => observer.observe(element));

const tooltip = document.querySelector("#chart-tooltip");
document.querySelector("#sequence-chart").addEventListener("pointerover", (event) => {
  const bar = event.target.closest(".sequence-bar");
  if (!bar) return;
  tooltip.textContent = `${bar.dataset.tracker} · ${bar.dataset.sequence} · ${bar.dataset.metric}: ${bar.dataset.value}`;
  tooltip.style.display = "block";
});
document.querySelector("#sequence-chart").addEventListener("pointermove", (event) => {
  tooltip.style.left = `${event.clientX + 12}px`;
  tooltip.style.top = `${event.clientY + 12}px`;
});
document.querySelector("#sequence-chart").addEventListener("pointerout", (event) => {
  if (event.target.closest(".sequence-bar")) tooltip.style.display = "none";
});
})();
