"use strict";

// Every string that comes from the server goes into the page through textContent,
// never innerHTML, so nothing the server (or a filename) says can become markup.

const POLL_MS = 2000;
const MAX_POLL_FAILURES = 3;

const SIDE_LABELS = { near: "Jugador cercano", far: "Jugador lejano" };
const SIDE_SHORT = { near: "Cercano", far: "Lejano" };
const STATS_ROWS = [
    { label: "Distancia recorrida", key: "distance_m", unit: "m", decimals: 1 },
    { label: "Velocidad máxima", key: "max_speed_kmh", unit: "km/h", decimals: 1 },
    { label: "Velocidad media", key: "avg_speed_kmh", unit: "km/h", decimals: 1 },
    { label: "Golpes", key: "shots", unit: "", decimals: 0 },
    { label: "Velocidad media de golpe", key: "avg_shot_speed_kmh", unit: "km/h", decimals: 1 },
];

const form = document.getElementById("upload-form");
const fileInput = document.getElementById("video-file");
const fileName = document.getElementById("file-name");
const analyzeBtn = document.getElementById("analyze-btn");
const progress = document.getElementById("upload-progress");
const statusBox = document.getElementById("status");
const results = document.getElementById("results");
const player = document.getElementById("video-player");
const statsTable = document.getElementById("stats-table");
const shotsBox = document.getElementById("shots");

const jobsUrl = form.dataset.jobsUrl;
const maxBytes = Number(form.dataset.maxBytes);
const allowedExtensions = fileInput.accept.split(",");

function el(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
}

function setStatus(text, kind) {
    statusBox.textContent = text;
    statusBox.className = "status" + (kind ? " " + kind : "");
}

function formatMegabytes(bytes) {
    return Math.round(bytes / (1024 * 1024)) + " MB";
}

// The analysis can produce NaN, which the API sends as null.
function formatNumber(value, decimals, unit) {
    if (value === null || value === undefined) return "—";
    const text = value.toFixed(decimals);
    return unit ? text + " " + unit : text;
}

function formatTime(seconds) {
    // Round to tenths first, or 59.96 would print as "0:60.0".
    const tenths = Math.round(seconds * 10);
    const minutes = Math.floor(tenths / 600);
    return minutes + ":" + ((tenths - minutes * 600) / 10).toFixed(1).padStart(4, "0");
}

function validate(file) {
    const dot = file.name.lastIndexOf(".");
    const extension = dot === -1 ? "" : file.name.slice(dot).toLowerCase();
    if (!allowedExtensions.includes(extension)) {
        return "Formato no admitido. Usa uno de: " + allowedExtensions.join(", ");
    }
    if (file.size > maxBytes) {
        return "El video pesa más de " + formatMegabytes(maxBytes) + ".";
    }
    return null;
}

fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    results.hidden = true;
    progress.hidden = true;
    if (!file) {
        fileName.textContent = "Archivo no seleccionado";
        analyzeBtn.disabled = true;
        setStatus("");
        return;
    }
    fileName.textContent = file.name;
    const problem = validate(file);
    analyzeBtn.disabled = problem !== null;
    setStatus(problem || "", problem ? "error" : "");
});

// XMLHttpRequest, not fetch: fetch cannot report upload progress.
function upload(file) {
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("POST", jobsUrl);
        request.responseType = "json";
        request.upload.onprogress = (event) => {
            if (event.lengthComputable) progress.value = (event.loaded / event.total) * 100;
        };
        request.onload = () => {
            if (request.status === 202) {
                resolve(request.response);
                return;
            }
            if (request.status === 413) {
                // The size limiter answers in plain text, not JSON.
                reject(new Error("El video pesa más de " + formatMegabytes(maxBytes) + "."));
                return;
            }
            const detail = request.response && request.response.detail;
            reject(new Error(typeof detail === "string" ? detail : "Error al subir el video (HTTP " + request.status + ")."));
        };
        request.onerror = () => reject(new Error("No se pudo conectar con el servidor."));
        const body = new FormData();
        body.append("file", file);
        request.send(body);
    });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitForJob(jobId) {
    const url = jobsUrl + "/" + encodeURIComponent(jobId);
    let failures = 0;
    for (;;) {
        await sleep(POLL_MS);
        let job;
        try {
            const response = await fetch(url);
            if (!response.ok) throw new Error("HTTP " + response.status);
            job = await response.json();
            failures = 0;
        } catch (error) {
            failures += 1;
            if (failures >= MAX_POLL_FAILURES) {
                throw new Error("Se perdió la conexión con el servidor.");
            }
            continue;
        }
        if (job.status === "done") return job;
        if (job.status === "failed") throw new Error(job.error || "El análisis falló.");
        setStatus(job.status === "queued" ? "En cola, esperando su turno…" : "Analizando el punto…", "busy");
    }
}

function renderStats(stats) {
    const sides = Object.keys(SIDE_LABELS);
    const head = el("tr");
    head.append(el("th"));
    for (const side of sides) {
        const cell = el("th", SIDE_LABELS[side]);
        cell.scope = "col";
        head.append(cell);
    }
    const body = el("tbody");
    for (const row of STATS_ROWS) {
        const tr = el("tr");
        const label = el("th", row.label);
        label.scope = "row";
        tr.append(label);
        for (const side of sides) {
            const value = stats[side] ? stats[side][row.key] : null;
            tr.append(el("td", formatNumber(value, row.decimals, row.unit)));
        }
        body.append(tr);
    }
    const thead = el("thead");
    thead.append(head);
    statsTable.replaceChildren(thead, body);
}

function renderShots(shots) {
    if (shots.length === 0) {
        shotsBox.replaceChildren(el("p", "No se detectaron golpes.", "empty"));
        return;
    }
    const list = el("ol", undefined, "shots");
    shots.forEach((shot, index) => {
        const button = el("button", undefined, "shot");
        button.type = "button";
        button.append(
            el("strong", "Golpe " + (index + 1)),
            el("span", SIDE_SHORT[shot.hitter] || shot.hitter),
            el("span", formatTime(shot.start_s)),
            el("span", formatNumber(shot.speed_kmh, 1, "km/h")),
            el("span", formatNumber(shot.distance_m, 1, "m")),
        );
        button.addEventListener("click", () => {
            player.currentTime = shot.start_s;
            player.play().catch(() => {});
        });
        const item = el("li");
        item.append(button);
        list.append(item);
    });
    shotsBox.replaceChildren(list);
}

function showResult(result) {
    player.src = result.video_url;
    renderStats(result.stats);
    renderShots(result.shots);
    results.hidden = false;
    results.scrollIntoView({ behavior: "smooth" });
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = fileInput.files[0];
    if (!file) return;

    analyzeBtn.disabled = true;
    fileInput.disabled = true;
    results.hidden = true;
    player.removeAttribute("src");
    player.load();
    progress.value = 0;
    progress.hidden = false;
    setStatus("Subiendo el video…", "busy");
    try {
        const job = await upload(file);
        progress.hidden = true;
        setStatus("En cola, esperando su turno…", "busy");
        const done = await waitForJob(job.id);
        setStatus("");
        showResult(done.result);
    } catch (error) {
        progress.hidden = true;
        setStatus(error.message, "error");
    } finally {
        fileInput.disabled = false;
        analyzeBtn.disabled = false;
    }
});
