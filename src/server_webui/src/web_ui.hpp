#pragma once

namespace server {

// Embedded so the browser UI travels with vgf-serve on Ubuntu and Windows.
// No web server, JavaScript build, or external assets are required.
// MSVC allows at most 16380 bytes in one string literal, so the page is split into adjacent
// raw strings ()VGFHTML" R"VGFHTML(); keep each piece below that when editing.
inline constexpr char kWebUi[] = R"VGFHTML(<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark light">
  <title>VigenFlow</title>
  <script>
try { document.documentElement.dataset.theme = localStorage.getItem('vgf-theme'); } catch {}
</script><style>
:root {
  color-scheme: dark;
  --bg: light-dark(#f4f5f9,#101116);
  --panel: light-dark(#fff,#181a23);
  --field: light-dark(#f8f9fc,#11131a);
  --ink: light-dark(#23243a,#f1f1fa);
  --muted: light-dark(#565b71,#a8abbd);
  --line: light-dark(#d5d8e5,#303342);
  --accent: light-dark(#494ab0,#bbbcff);
  --accent-ink: light-dark(#fff,#181638);
  --error: light-dark(#9c262b,#ffaaa7);
  font: 14px/1.5 Inter, "Segoe UI", system-ui, sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); }
main { max-width: 1552px; margin: auto; padding: 0 32px 28px; }
.app-header, .brand, .preview-heading, .panel-heading, .composer-label, .composer-footer {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
}
.app-header { height: 76px; border-bottom: 1px solid var(--line); margin-bottom: 22px; }
.brand { justify-content: flex-start; }
.brand-mark {
  width: 34px; height: 34px; display: grid; place-items: center; border-radius: 10px;
  background: var(--accent); color: var(--accent-ink); font-size: 21px; font-weight: 850;
}
h1, h2, p { margin: 0; }
h1 { font-size: 20px; letter-spacing: -.45px; }
h2, legend { font-size: 15px; font-weight: 700; }
.badge {
  display: inline-flex; align-items: center; gap: 7px; padding: 4px 10px; border-radius: 20px;
  background: light-dark(#edf0f7,#232533); color: var(--muted); font-size: 11px; font-weight: 650;
}
#connection-state::before { content: ''; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
#connection-state[data-state="connected"] { color: light-dark(#205d43,#a0e6c2); background: light-dark(#e1f4e9,#1b2d2a); }
#connection-state[data-state="error"] { color: var(--error); background: light-dark(#fce7eb,#38252c); }
.workspace { display: grid; grid-template-columns: 326px minmax(0, 1fr); gap: 20px; align-items: start; }
.panel { min-width: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 16px; }
.settings { padding: 18px; }
.panel-heading { margin-bottom: 16px; }
.field { margin-bottom: 14px; min-width: 0; }
label { display: block; margin-bottom: 6px; font-size: 12px; font-weight: 650; }
fieldset { margin: 0; padding: 0; border: 0; min-width: 0; }
legend { padding: 0; }
input, textarea, select, button, .download, .secondary-link {
  max-width: 100%; padding: 8px 10px; border: 1px solid var(--line); border-radius: 8px;
  background: var(--field); color: inherit; font: inherit;
}
input, textarea, select { width: 100%; min-width: 0; }
input, select, button, .download, .secondary-link { min-height: 36px; }
textarea { display: block; min-height: 74px; resize: vertical; line-height: 1.55; }
textarea::placeholder { color: light-dark(#656b81,#9396ab); }
input[readonly], select:disabled { color: var(--muted); }
input[type="checkbox"] { width: 16px; height: 16px; min-height: 0; margin: 0; flex: none; accent-color: var(--accent); }
button, .download, .secondary-link {
  cursor: pointer; text-align: center; font-weight: 650; font-size: 12px; text-decoration: none;
}
button:hover:not(:disabled), .secondary-link:hover { border-color: light-dark(#777eaa,#6e7289); background: light-dark(#f0f0fb,#262937); }
button:disabled { opacity: .55; cursor: not-allowed; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.help { display: block; margin-top: 6px; color: var(--muted); font-size: 11px; overflow-wrap: anywhere; }
.section { margin: 16px 0 0; padding-top: 14px; border-top: 1px solid var(--line); }
.section h2 { margin-bottom: 10px; }
.seed-row { display: flex; gap: 7px; }
.seed-row button { flex: none; }
.grid, .custom-size { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.custom-size { margin-top: 8px; }
.custom-size label { color: var(--muted); }
summary { cursor: pointer; font-weight: 650; font-size: 12px; padding: 11px 0; }
.fold { border-top: 1px solid var(--line); }
.fold > summary { color: var(--ink); }
.fold > summary::marker, .result-details > summary::marker { color: var(--accent); }
.fold > .field:last-child { margin-bottom: 8px; }
#refresh { min-height: 30px; padding: 3px 9px; }
#retry { width: 100%; margin-top: 10px; }
.ref-card {
  display:grid; grid-template-columns:56px minmax(0,1fr); gap:8px; align-items:center;
  margin-top:8px; padding:8px; border:1px solid var(--line); border-radius:10px;
}
.ref-card label { margin:0; }
.ref-heading { display:flex; align-items:center; justify-content:space-between; gap:4px; margin-bottom:3px; }
#last-frame-field { margin-top: 14px; }
.ref-fields { --ref-field-height:32px; display:grid; grid-template-columns:minmax(0,1fr) auto auto; gap:4px; }
.ref-fields :is(input,button) { height:var(--ref-field-height); min-height:0; }
.ref-fields button { width:var(--ref-field-height); padding:0; }
.ref-drag { min-height:0; padding:0 5px; cursor:grab; color:var(--muted); line-height:1.3; user-select:none; }
.ref-drag:active { cursor:grabbing; }
.ref-card[data-dragging] { opacity:.5; }
.ref-card[data-drop-position="before"] { box-shadow:0 -2px var(--accent); }
.ref-card[data-drop-position="after"] { box-shadow:0 2px var(--accent); }
#reference-budget[data-over-limit] { color:var(--error); }
.ref-name { padding:4px 6px; }
.ref-card .help { margin-top:3px; }
.open-reference { width:56px; height:56px; padding:0; overflow:hidden; cursor:zoom-in; }
.input-preview { display:block; width:100%; height:100%; object-fit:contain; }
input[type="file"] { font-size: 11px; }
input::file-selector-button {
  margin-right: 7px; padding: 4px 7px; border: 1px solid var(--line); border-radius: 5px;
  background: light-dark(#e9ebf5,#242637); color: var(--ink); cursor: pointer;
}
.studio { min-width: 0; display: grid; gap: 14px; }
.preview-panel { padding: 14px; scroll-margin-top: 10px; }
.preview-heading { margin: 0 3px 12px; }
.preview-status { display: flex; align-items: center; gap: 8px; }
#stop { min-height: 28px; padding: 4px 12px; }
.preview-placeholder, .image-stage {
  display: grid; place-items: center; min-height: clamp(220px, 40vh, 420px); border-radius: 10px;
  border: 1px solid light-dark(#d8dbee,#262936); background-color: light-dark(#f8f9fc,#11131a);
  background-image: radial-gradient(ellipse at center, light-dark(#e8e8fa,#252744) 0%, transparent 68%), radial-gradient(light-dark(#c4c8e4,#393d54) 1px, transparent 1px);
  background-size: 100% 100%, 21px 21px;
}
.preview-placeholder { padding: 24px; text-align: center; color: var(--muted); }
.empty-state { display: grid; justify-items: center; gap: 7px; }
.empty-state svg {
  width: 49px; height: 49px; padding: 9px; border: 1px solid light-dark(#858bc0,#555981);
  border-radius: 12px; background: light-dark(#ececff,#22243a); color: var(--accent); margin-bottom: 6px;
}
.empty-state strong { font-size: 16px; color: var(--ink); }
.empty-state p { max-width: 270px; font-size: 12px; }
#live-frame { display: block; max-width: 100%; max-height: 46vh; width: auto; height: auto; border-radius: 5px; }
#live-frame[hidden] { display: none; }
.preview-panel[data-busy="true"] #preview-state { background: light-dark(#e6e8fa,#2a2b49); color: var(--accent); }
.preview-panel[data-busy="true"] #preview-state::before {
  content: ''; width: 9px; height: 9px; border: 2px solid light-dark(#b2b7dd,#646890); border-top-color: var(--accent);
  border-radius: 50%; animation: spin .9s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.image-stage { padding: 10px; min-height: 0; }
#output, #output-video { display: block; width: 100%; height: auto; }
#output[hidden], #output-video[hidden] { display: none; }
.image-frame { position: relative; width: 100%; max-width: calc(46vh * var(--image-ratio, 1)); overflow: hidden; border-radius: 5px; --split: 50%; }
.image-frame[data-comparing="true"] { cursor: ew-resize; touch-action: pan-y; user-select: none; }
.compare-before { position: absolute; inset: 0; clip-path: inset(0 calc(100% - var(--split)) 0 0); pointer-events: none; }
#before-image { display: block; width: 100%; height: 100%; object-fit: cover; object-position: center; }
.compare-divider {
  position: absolute; inset: 0 auto 0 var(--split); width: 2px; transform: translateX(-50%);
  background: white; box-shadow: 0 0 4px #151627aa; pointer-events: none;
}
.compare-divider span {
  position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); display: grid; place-items: center;
  width: 33px; height: 33px; border: 2px solid white; border-radius: 50%;
  background: var(--accent); color: var(--accent-ink); font-size: 17px;
}
.comparison-label {
  position: absolute; top: 9px; padding: 3px 8px; border-radius: 6px;
  background: #11131add; color: white; font-size: 11px; pointer-events: none;
}
#before-label { left: 9px; }
#after-label { right: 9px; }
.result-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
.view-switch { display: inline-flex; gap: 3px; padding: 3px; background: var(--field); border: 1px solid var(--line); border-radius: 8px; }
.view-switch button { min-height: 30px; padding: 4px 8px; border-color: transparent; color: var(--muted); }
.view-switch button[aria-pressed="true"] { background: light-dark(#e7e9fb,#292c42); color: var(--accent); }
.comparison-control { margin-top: 8px; }
#compare-position { display: block; min-height: 24px; padding: 0; border: 0; accent-color: var(--accent); cursor: ew-resize; }
.result-toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-left: auto; }
.download, .secondary-link { display: inline-flex; align-items: center; justify-content: center; }
#result-summary { margin: 9px 0 0; color: var(--muted); font-size: 11px; overflow-wrap: anywhere; }
.result-details { margin-top: 8px; border-top: 1px solid var(--line); }
#details { margin: 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
#details dt { color: var(--muted); font-size: 11px; }
#details dd { margin: 2px 0 0; }
#details > div, #output-prompt { min-width: 0; overflow-wrap: anywhere; }
#output-prompt { margin-top: 10px; font-size: 12px; white-space: pre-wrap; }
.composer { padding: 13px 14px; }
.composer-label { margin-bottom: 6px; }
.composer-label label { font-size: 13px; margin: 0; }
.composer-label .help { margin: 0; }
.composer-footer { margin-top: 9px; }
#status { color: var(--muted); font-size: 11px; overflow-wrap: anywhere; }
#status[data-error="true"], #lora-error, #video-length-help[data-error="true"] { color: var(--error); }
#generate, .download { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
#generate { min-width: 132px; min-height: 38px; flex: none; }
#generate:hover:not(:disabled), .download:hover { background: light-dark(#393a98,#d2d2ff); }
#generate:disabled { cursor: not-allowed; }
#lora-list { display: grid; gap: 6px; }
.lora { position: relative; border: 1px solid var(--line); border-radius: 8px; padding: 6px 8px; background: var(--field); }
.lora:has(input:checked) { border-color: light-dark(#7479c2,#8488d7); background: light-dark(#ededff,#242641); }
.lora[data-missing="true"] { color: var(--muted); }
.lora-row { display: flex; align-items: center; gap: 6px; padding-right: 52px; }
.lora label { display: flex; flex: 1; min-width: 0; min-height: 30px; align-items: center; gap: 7px; margin: 0; cursor: pointer; }
.lora-name { min-width: 0; overflow-wrap: anywhere; }
.lora .badge { font-size: 10px; padding: 2px 6px; margin-bottom: 5px; }
.lora-trigger { margin: 0 0 5px; font-size: 11px; color: var(--muted); overflow-wrap: anywhere; }
.lora-add { flex: none; padding: 4px 5px; min-height: 27px; font-size: 10px; color: var(--accent); }
.lora summary { position: absolute; top: 6px; right: 8px; padding: 6px 0; font-size: 10px; color: var(--muted); }
.lora-info { margin-top: 5px; padding-top: 7px; border-top: 1px solid var(--line); }
.lora small { display: block; font-size: 10px; color: var(--muted); overflow-wrap: anywhere; }
[hidden] { display: none !important; }
@media (max-width: 760px) {
  main { padding: 0 14px 20px; }
  .app-header { height: 59px; margin-bottom: 12px; }
  .workspace, .studio { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  .settings { padding: 13px; }
  .image-options:not(:has(#custom-size:not([hidden]))) {
    display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr); gap: 9px;
  }
  .preview-placeholder { min-height: 190px; }
}
@media (max-width: 400px) {
  .composer-label, .composer-footer { flex-wrap: wrap; }
  #generate { width: 100%; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before { animation: none !important; scroll-behavior: auto !important; }
}
  .ratio-toggle{display:flex;align-items:center;gap:7px;margin-top:8px}
.prompt-nav { display:flex; gap:5px; }
.prompt-nav a[aria-current="page"] { color:var(--accent); border-color:light-dark(#858bc0,#555981); }
.prompt-library { max-width:760px; margin:auto; padding:18px; }
#prompt-editor { display:grid; gap:10px; margin-top:14px; }
#prompt-editor textarea { min-height:130px; }
.prompt-row { padding:12px 0; border-bottom:1px solid var(--line); }
.prompt-row p { white-space:pre-wrap; overflow-wrap:anywhere; margin:6px 0; }
.prompt-row strong, .prompt-row code { overflow-wrap:anywhere; }
.prompt-actions { display:flex; gap:6px; flex-wrap:wrap; }
.prompt-picker { margin:5px 0; max-height:180px; overflow:auto; border:1px solid var(--line); border-radius:8px; padding:4px; }
.prompt-picker button { display:block; width:100%; text-align:left; border:0; overflow-wrap:anywhere; }
.prompt-picker button[aria-selected="true"] { background:light-dark(#e7e9fb,#292c42); color:var(--accent); }
#prompt-fields,#preset-dialog { width:min(440px,calc(100% - 28px)); max-height:85vh; overflow:auto; color:var(--ink); padding:18px; }
#prompt-fields::backdrop,#preset-dialog::backdrop { background:#000a; }
#prompt-fields-title { overflow-wrap:anywhere; }
#variable-fields { margin:14px 0; }
#variable-fields input,#variable-fields textarea { margin:4px 0 8px; }
@media (max-width:500px) {
  .app-header { height:auto; flex-wrap:wrap; padding:10px 0; }
  .prompt-nav { order:3; width:100%; }
}

.settings { position:relative; }
#drop-hint {
  position:absolute; inset:0; z-index:2; pointer-events:none; border-radius:inherit;
  display:grid; place-content:center; justify-items:center; gap:12px; text-align:center;
  border:2px dashed var(--accent); color:var(--ink); background:light-dark(#fff,#181a23); overflow:hidden;
}
#drop-hint::before {
  content:''; position:absolute; inset:-18px;
  background:radial-gradient(circle,#7377b8 1px,transparent 2px) 0 0 / 18px 18px;
  opacity:.35; animation:drop-dots 1.8s linear infinite;
}
@keyframes drop-dots { to { transform:translate(18px,18px); } }
#drop-hint span, #drop-hint strong { position:relative; background:var(--panel); padding:4px 10px; }
#drop-hint span { font-size:28px; color:var(--accent); border:1px solid var(--accent); border-radius:10px; }

:root[data-theme=light]{color-scheme:light}
.header-status{display:flex;gap:8px}
)VGFHTML"
R"VGFHTML(#theme-toggle{width:42px;min-height:0;padding:2px;border-radius:20px;background:var(--line)}
#theme-toggle::before{content:'☾';display:block;width:16px;height:16px;border-radius:50%;background:var(--ink);color:var(--bg);font:12px/16px sans-serif;transition:transform .18s}
#theme-toggle[aria-checked=true]{background:var(--accent)}
#theme-toggle[aria-checked=true]::before{content:"☀";transform:translateX(20px);background:#fff;color:var(--accent)}

#prompt[contenteditable]{display:block;min-height:74px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--field);white-space:pre-wrap;overflow-wrap:anywhere}
#prompt:empty::before{content:attr(data-placeholder);color:var(--muted);pointer-events:none}
.ref-chip{display:inline-flex;align-items:center;gap:4px;vertical-align:middle;padding:1px 6px;border:1px solid var(--line);border-radius:7px;font-size:0;background:var(--field);max-width:100%;user-select:all}
.ref-chip img{width:19px;height:19px;object-fit:cover;border-radius:3px}
.ref-chip::after{content:attr(data-label);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ref-chip[data-missing]{color:var(--error)}
.ref-chip[data-missing] img{display:none}
body:has(#reference-view[open]) { overflow:hidden; }
#reference-view {
  inset:0; width:100%; height:100dvh; max-width:none; max-height:none; margin:0;
  padding:clamp(12px,3vw,32px); border:0; color:var(--ink); background:var(--bg);
}
#reference-view[open] { display:grid; grid-template-rows:auto minmax(0,1fr); gap:14px; }
.reference-toolbar { display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:flex-end; }
#reference-view[open]:has(#viewer-prompt:not([hidden])) { grid-template-rows:auto minmax(0,1fr) auto; }
#viewer-prompt { width:min(100%,960px); justify-self:center; padding:12px; }
#viewer-used-prompt { max-height:20dvh; padding-right:5px; overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; }
.reference-toolbar > div { flex:1 1 130px; min-width:0; overflow-wrap:anywhere; }
#image-frame:not([data-comparing="true"]) #output { cursor:zoom-in; }
#full-reference { width:100%; height:100%; min-height:0; object-fit:contain; }
#input-limit { margin-top:8px; }
/* Upscaler: one image, no prompt mentions, no input-size controls. */
body[data-task="upscale"] #input-limit, body[data-task="upscale"] #input-size-note,
body[data-task="upscale"] .ref-insert,
body[data-task="upscale"] #sending-info { display:none; }
/* Factor upscalers (Kandinsky): a scale and a strength instead of an output size. */
body[data-factor] #edit-size, body[data-factor] #generation-size { display:none !important; }
#upscale-options .size-track { margin-top:4px; }
#upscale-strength { width:100%; }
#input-limit legend { margin-bottom:6px; font-size:12px; }
.size-track {
  display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:2px; padding:3px;
  border:1px solid var(--line); border-radius:24px; background:var(--field);
}
.size-track:has(label:nth-child(4):not([hidden]), label:nth-child(5):not([hidden])) { grid-template-columns:repeat(4,minmax(0,1fr)); }
.size-track label { position:relative; margin:0; min-width:0; cursor:pointer; }
.size-track input { position:absolute; width:1px; height:1px; min-height:0; opacity:0; }
.size-track span {
  display:grid; place-items:center; min-height:30px; padding:1px 4px; border-radius:18px;
  color:var(--muted); font-variant-numeric:tabular-nums;
}
.size-track label:hover span { color:var(--ink); }
.size-track label:has(input:disabled) { cursor:not-allowed; }
.size-track input:disabled + span { opacity:.42; color:var(--muted); }
.size-track input:checked + span { background:var(--accent); color:var(--accent-ink); }
.size-track input:focus-visible + span { outline:2px solid var(--accent); outline-offset:2px; }

.settings { padding:10px 12px; }
.settings .panel-heading { margin-bottom:6px; }
.settings .panel-heading label { margin:0; }
.settings .field { margin-bottom:10px; }
.settings .section { margin-top:11px; padding-top:10px; }
.settings summary { padding:8px 0; }
.settings .fold .field { margin-bottom:10px; }
.ref-header,.output-heading { display:flex; align-items:center; justify-content:space-between; gap:6px; }
#setup-heading,.ref-header h2,#input-limit legend,.output-heading h2 { font-size:12px; font-weight:700; }
.ref-header h2,.output-heading h2 { margin:0; }
.ref-upload {
  position:relative; overflow:hidden; margin:0; padding:4px 9px;
  border:1px solid var(--line); border-radius:7px; background:var(--field); cursor:pointer;
}
.ref-upload:hover { border-color:var(--muted); }
.ref-upload:focus-within { outline:2px solid var(--accent); outline-offset:2px; }
#input-image,#last-frame-image { position:absolute; inset:0; width:100%; height:100%; opacity:0; padding:0; cursor:pointer; }
.ref-card { margin-top:6px; }
#reference-size { position:relative; }
#input-limit { margin-top:7px; }
#input-limit .size-track span { min-height:26px; }
#edit-size.section { margin-top:5px; padding-top:6px; }
.sending-details { position:absolute; top:0; right:0; display:flex; align-items:center; gap:5px; }
#sending-size { margin:0; }
#sending-info { width:17px; height:17px; min-height:0; padding:0; border-radius:50%; color:var(--muted); font-size:11px; font-weight:700; line-height:1; }
#sending-tooltip {
  position:absolute; z-index:5; top:100%; right:0; width:min(242px, calc(100vw - 48px));
  padding:9px 11px; border:1px solid var(--line); border-radius:8px;
  background:var(--panel); color:var(--ink); box-shadow:0 5px 20px #0003;
  font-size:12px; line-height:1.4; visibility:hidden;
}
.sending-details:not([data-dismissed]) #sending-info:is(:hover,:focus) + #sending-tooltip { visibility:visible; }
#edit-size .output-heading { margin-bottom:6px; }
#edit-size-help { margin:0; }
#edit-size input:not([type="checkbox"]),#edit-preset { min-height:32px; padding-block:5px; }
.output-toggles { display:flex; flex-wrap:wrap; gap:0 8px; }
.output-toggles label { font-size:11px; margin-bottom:0; }
</style>
</head>
<body>
<main>
  <header class="app-header">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">V</span>
      <h1>VigenFlow</h1>
    </div>
    <nav class="prompt-nav" aria-label="Workspace">
      <a id="studio-link" class="secondary-link" href="#studio">Studio</a>
      <a id="prompts-link" class="secondary-link" href="#prompts">Prompts</a>
    </nav>
    <div class="header-status"><button id="theme-toggle" type="button" role="switch" aria-label="Light theme" aria-checked="false"></button><span id="connection-state" class="badge" role="status" data-state="connecting">Connecting</span></div>
  </header>
  <noscript>This image client needs JavaScript enabled in your browser.</noscript>
  <form id="generation-form" class="workspace">
    <section class="settings panel" aria-labelledby="setup-heading">
      <fieldset id="controls" disabled>
        <div class="panel-heading">
          <label id="setup-heading" for="model">Model</label>
          <button id="refresh" type="button" aria-label="Refresh models and styles">Refresh</button>
        </div>
        <div class="field">
          <select id="model" required><option value="">Loading models…</option></select>
        </div>
            <div id="input-field" class="field" hidden>
              <div class="ref-header">
                <h2 id="ref-heading">References</h2>
                <label class="ref-upload"><span id="ref-upload-label">Add image</span><input id="input-image" type="file" accept="image/png,image/jpeg,image/bmp,image/gif" aria-describedby="input-help"></label>
              </div>
              <small id="input-help" class="help">Drop or paste an image. PNG, JPEG, BMP or GIF, up to 40 MB.</small>
              <div id="reference-list"></div>

              <div id="reference-size" hidden>
                <div class="sending-details">
                  <p id="sending-size" class="help" role="status"></p>
                  <button id="sending-info" type="button" aria-label="About input dimensions" aria-describedby="sending-tooltip">i</button>
)VGFHTML"
R"VGFHTML(                  <span id="sending-tooltip" role="tooltip">Edit sizes use 16 px increments. Match input uses the first reference to set the output size.</span>
                </div>
                <fieldset id="input-limit" aria-describedby="input-size-note">
                  <legend>Input limit</legend>
                  <div class="size-track">
                    <label><input type="radio" name="reference-limit" value="512"><span>512</span></label>
                    <label><input type="radio" name="reference-limit" value="1024"><span>1024</span></label>
                    <label><input type="radio" name="reference-limit" value="2048"><span id="input-limit-output">2048</span></label>
                    <label><input type="radio" name="reference-limit" value="max" checked><span>Auto</span></label>
                  </div>
                </fieldset>
                <small id="reference-budget" class="help" role="status" aria-describedby="reference-budget-help" hidden></small>
                <small id="reference-budget-help" class="help" hidden>Each 16 × 16 block is one token. Auto fits the budget by reducing larger images first. Smaller images keep their size until needed.</small>
                <small id="input-size-note" hidden>Long-edge limits only reduce larger images. Auto uses up to 2048 px and fits the reference token budget.</small>
              </div>
              <div id="edit-size" class="section" hidden>
                <div class="output-heading"><h2>Output size</h2><small id="edit-size-help" class="help"></small></div>
                <select id="edit-preset" aria-label="Size preset"></select>
                <div id="edit-dimensions"></div>
                <div class="output-toggles">
                  <label class="ratio-toggle">
                  <input id="lock-ratio" type="checkbox" aria-label="Keep input aspect ratio" checked> Keep ratio
                </label>
                <label class="ratio-toggle"><input id="source-size" type="checkbox" aria-label="Match output to input"> Match input</label>
                </div>
              </div>
              <div id="upscale-options" class="section" hidden>
                <div class="output-heading"><h2>Scale</h2><small id="upscale-output" class="help" role="status"></small></div>
                <div id="upscale-factors" class="size-track" role="radiogroup" aria-label="Scale"></div>
              </div>
              <div id="last-frame-field" hidden>
                <div class="ref-header">
                  <h2>Last frame (optional)</h2>
                  <label class="ref-upload"><span id="last-frame-label">Add image</span><input id="last-frame-image" type="file" accept="image/png,image/jpeg,image/bmp,image/gif" aria-describedby="last-frame-help"></label>
                </div>
                <small id="last-frame-help" class="help">Optional. The video ends on this image. It is center-cropped to the video size.</small>
                <div id="last-frame-list"></div>
              </div>
            </div>
            <section id="generation-size" class="section" aria-label="Image size">
                <div class="field">
                  <label for="size">Image size</label>
                  <select id="size" aria-describedby="size-help"><option value="1024x1024">1024 × 1024</option></select>
                  <div id="generation-dimensions"><div id="custom-size" class="custom-size" hidden>
                    <div><label for="width">Width (px)</label><input id="width" type="number" value="1024" required disabled></div>
                    <div><label for="height">Height (px)</label><input id="height" type="number" value="1024" required disabled></div>
                  </div>
                  </div>
                  <small id="size-help" class="help">Sizes supported by this model.</small>
                </div>
            </section>
            <section id="video-length" class="section" aria-label="Video length" hidden>
              <div class="grid">
                <div class="field">
                  <label for="video-seconds">Length (seconds)</label>
                  <input id="video-seconds" type="number" min="0.1" step="any" value="4" aria-describedby="video-length-help">
                </div>
                <div class="field">
                  <label for="frame-rate">Frames per second</label>
                  <select id="frame-rate" aria-describedby="video-length-help"><option value="24">24</option><option value="25">25</option><option value="30" selected>30</option></select>
                </div>
              </div>
              <small id="video-length-help" class="help field"></small>
            </section>
            <section id="video-audio" class="section" aria-label="Sound and music" hidden>
              <div class="field">
                <label for="video-sound">Sound (optional)</label>
                <textarea id="video-sound" rows="2" placeholder="Soft wind through the leaves, distant birdsong. No speech." aria-describedby="video-audio-help"></textarea>
              </div>
              <div class="field">
                <label for="video-music">Music (optional)</label>
                <textarea id="video-music" rows="2" placeholder="Gentle harp and soft strings, slow tempo. Empty = no music." aria-describedby="video-audio-help"></textarea>
              </div>
              <small id="video-audio-help" class="help field">Background sound and music for the whole clip. Speech or a sound at one moment goes in the prompt, for example: she whispers &lt;d&gt;hello&lt;/d&gt;. Leave both empty to send the prompt as written.</small>
            </section>
            <details id="lora-field" class="fold" hidden>
              <summary>Styles (LoRAs) <span id="style-count"></span></summary>
              <div id="lora-list"></div>
              <p class="help field">Add words also selects the style.</p>
              <small id="lora-error" class="help field" hidden></small>
            </details>
            <details id="advanced-settings" class="fold">
              <summary>Advanced settings</summary>
                <div id="upscale-strength-field" class="field" hidden>
                  <label for="upscale-strength">Strength <span id="upscale-strength-value"></span></label>
                  <input id="upscale-strength" type="range" min="0" max="8" step="1" value="4" aria-describedby="upscale-strength-help">
                  <small id="upscale-strength-help" class="help">Lower keeps closer to the input. Higher adds more new detail.</small>
                </div>
                <div class="field">
                  <label for="seed">Seed</label>
                  <div class="seed-row">
                    <input id="seed" type="number" min="-2147483648" max="2147483647" step="1" value="42" required aria-describedby="seed-help">
                    <button id="random-seed" type="button" aria-label="Choose a random seed">Random</button>
                  </div>
                  <small id="seed-help" class="help">Reuse a seed to repeat a result.</small>
                </div>

                <div id="keep-denoising-field" class="field" hidden>
                  <label class="ratio-toggle"><input id="keep-denoising" type="checkbox" checked aria-describedby="keep-denoising-help"> Keep denoising weights loaded</label>
                  <small id="keep-denoising-help" class="help">Images and videos after the first are faster, but memory stays in use (about 11 GB for FLUX.1, 8 GB for FLUX.2, 15 GB for Krea 2, 7 GB for Z-Image, 6 GB for FLUX.2 Edit, 8 GB for Qwen, 9 GB for Qwen Edit, 7 GB for MOSS, 7 GB for FLUX.3, 11 GB for Ideogram, 8 GB for Ming-Image, 5 GB for SeedVR2, 10 GB for Kandinsky, 3 GB for LTX-Video, 7 GB for Wan2.2). It is freed by the next image or video made without this, with another model, or at another size, length or style.</small>
                </div>

                <div id="live-preview-field" class="field" hidden>
                  <label class="ratio-toggle"><input id="live-preview" type="checkbox" checked aria-describedby="live-preview-help"> Live preview</label>
                  <small id="live-preview-help" class="help">Shows a rough version of the image after each step, so you can see where it is going. Adds a few milliseconds per step.</small>
                </div>

              <div class="grid">
                <div class="field">
                  <label for="steps">Generation steps</label>
                  <select id="steps" required aria-describedby="steps-help"></select>
                  <small id="steps-help" class="help">Fixed for this model.</small>
                </div>
                <div class="field">
                  <label for="response-format">Image delivery</label>
                  <select id="response-format"><option value="url">URL (default)</option><option value="b64_json">Base64</option></select>

                </div>
              </div>

              <div class="field">
                <label for="base-url">Server address</label>
                <input id="base-url" type="url" readonly>

              </div>
            </details>
      </fieldset>
      <div id="drop-hint" aria-hidden="true" hidden><span>+</span><strong>Drop image here</strong></div>
      <button id="retry" type="button" hidden>Retry connection</button>
    </section>
    <div class="studio">
      <section id="preview-panel" class="preview-panel panel" aria-labelledby="result-heading">
      <div class="preview-heading">
        <h2 id="result-heading">Preview</h2>
        <div class="preview-status">
          <span id="preview-state" class="badge">Waiting for input</span>
          <button id="stop" type="button" hidden>Stop</button>
        </div>
      </div>
      <div id="preview-placeholder" class="preview-placeholder">
        <div class="empty-state">
        <svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="5" y="5" width="38" height="38" rx="7"/><circle cx="16" cy="16" r="4"/><path d="M6 35l11-11 8 8 6-6 12 12"/></svg>
        <strong id="preview-message">No image yet</strong>
        <p id="preview-hint">Enter a prompt to start.</p>
        </div>
        <img id="live-frame" alt="Preview of the image being made" hidden>
      </div>
      <div id="result" hidden>
        <div class="result-actions">
        <div id="comparison-tools" class="comparison-tools" hidden>
)VGFHTML"
R"VGFHTML(          <div class="view-switch" role="group" aria-label="Image view">
            <button id="view-edited" type="button" aria-pressed="true">Edited image</button>
            <button id="view-compare" type="button" aria-pressed="false">Before / after</button>
          </div>
        </div>
        <div class="result-toolbar">
          <a id="download" class="download" download="vigenflow.png">Download PNG</a>
          <a id="open-image" class="secondary-link" target="_blank" rel="noopener">View full size</a>
        </div>
        </div>
        <div class="image-stage">
          <div id="image-frame" class="image-frame">
            <img id="output" alt="Generated image" draggable="false">
            <video id="output-video" controls loop playsinline preload="metadata" hidden></video>
            <div id="compare-before" class="compare-before" hidden><img id="before-image" alt="Original image cropped to match" draggable="false"></div>
            <div id="compare-divider" class="compare-divider" aria-hidden="true" hidden><span>↔</span></div>
            <span id="before-label" class="comparison-label" aria-hidden="true" hidden>Before</span>
            <span id="after-label" class="comparison-label" aria-hidden="true" hidden>After</span>
          </div>
        </div>
        <div id="comparison-control" class="comparison-control" hidden>
)VGFHTML"
R"VGFHTML(          <label for="compare-position">Slide to compare</label>
          <input id="compare-position" type="range" min="0" max="100" value="50" aria-describedby="comparison-help">
          <small id="comparison-help" class="help">Drag the divider or use the arrow keys.</small>
        </div>
        <p id="comparison-unavailable" class="help" hidden>Original image unavailable.</p>
        <p id="result-summary"></p>
        <details class="result-details">
          <summary>Generation details</summary>
          <dl id="details"></dl>
          <p id="output-prompt"></p>
        </details>
      </div>
      </section>
      <section class="composer panel" aria-labelledby="prompt-label">
        <fieldset id="composer-controls" disabled>
          <div class="composer-label">
            <label id="prompt-label" for="prompt">Prompt</label>
            <small id="prompt-help" class="help">/ Presets · @ Image · Ctrl / ⌘ + Enter</small>
          </div>
          <div id="prompt" role="textbox" aria-multiline="true" aria-labelledby="prompt-label" aria-describedby="prompt-help" aria-autocomplete="list" aria-controls="prompt-picker" data-placeholder="Describe your image…" contenteditable="false"></div>
          <div id="prompt-picker" class="prompt-picker" role="listbox" aria-label="Prompt suggestions" hidden></div>
          <div class="composer-footer">
            <button id="save-preset" type="button">Save as preset</button>
            <div id="status" role="status" aria-live="polite">Connecting to your server…</div>
            <button id="generate" type="submit">Generate image</button>
          </div>
        </fieldset>
      </section>
    </div>
  </form>

<section id="prompt-library" class="panel prompt-library" aria-labelledby="library-heading" hidden>
  <div class="panel-heading">
    <h2 id="library-heading">Saved prompts</h2>
    <button id="new-prompt" type="button">New prompt</button>
  </div>
  <div id="prompt-list"></div>
  <p id="library-status" class="help" role="status"></p>
</section>
<dialog id="preset-dialog" class="panel" aria-labelledby="preset-title">
  <h2 id="preset-title">New prompt</h2>
  <form id="prompt-editor">
    <div><label for="template-name">Name</label><input id="template-name" required maxlength="100"></div>
    <div><label for="template-command">Slash command</label><input id="template-command" placeholder="/portrait" required maxlength="65" autocomplete="off"></div>
    <div><label for="template-content">Prompt content</label><textarea id="template-content" required maxlength="16384"></textarea>
      <small class="help">Use <code>{{Who is in the photo}}</code> to ask for a value. <code>| text:required</code> requires a value. <code>| textarea</code> allows multiple lines.</small></div>
    <div class="prompt-actions">
      <button type="submit">Save prompt</button>
      <button id="cancel-prompt" type="button">Cancel</button>
    </div>
    <p id="preset-status" class="help" role="status"></p>
  </form>
</dialog>

<dialog id="prompt-fields" class="panel" aria-labelledby="prompt-fields-title">
  <form id="prompt-fields-form">
    <h2 id="prompt-fields-title"></h2>
    <div id="variable-fields"></div>
    <div class="prompt-actions">
      <button type="submit">Insert prompt</button>
      <button id="cancel-fields" type="button">Cancel</button>
    </div>
  </form>
</dialog>

<dialog id="reference-view" aria-label="Image preview">
  <header class="reference-toolbar">
    <div id="reference-info" hidden><h2 id="reference-title"></h2><p id="reference-original" class="help"></p></div>
    <a id="download-reference" class="secondary-link" download>Download original</a>
    <button id="close-reference" type="button">Close</button>
  </header>
  <img id="full-reference" alt="">
  <section id="viewer-prompt" class="panel" aria-labelledby="viewer-prompt-title" hidden>
    <h2 id="viewer-prompt-title">Prompt</h2>
    <p id="viewer-used-prompt" tabindex="0"></p>
  </section>
</dialog>
</main>
<script>
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const api = new URL('/v1/', location.origin);
  $('base-url').value = api.href.replace(/\/$/, '');
  let models = [];
  let outputUrl = '';
  let outputIsVideo = false;
  let beforeUrl = '';
  let comparing = false;

  function updateComparisonPosition(value) {
    const position = Math.max(0, Math.min(100, Number(value)));
    $('compare-position').value = String(position);
    $('compare-position').setAttribute('aria-valuetext', `${Math.round(position)}% before, ${Math.round(100 - position)}% after`);
    $('image-frame').style.setProperty('--split', `${position}%`);
    $('before-label').hidden = !comparing || position < 5;
    $('after-label').hidden = !comparing || position > 95;
  }

  function showComparison(enabled) {
    comparing = Boolean(enabled && beforeUrl);
    $('image-frame').dataset.comparing = String(comparing);
    for (const id of ['compare-before', 'compare-divider', 'comparison-control']) $(id).hidden = !comparing;
    $('view-edited').setAttribute('aria-pressed', String(!comparing));
    $('view-compare').setAttribute('aria-pressed', String(comparing));
    updateComparisonPosition($('compare-position').value);
  }

  async function comparisonInput(file) {
    if (!file) return '';
    const url = URL.createObjectURL(file);
    try {
      const input = new Image();
      input.src = url;
      await input.decode();
      return url;
    } catch {
      URL.revokeObjectURL(url);
      return '';
    }
  }

  $('view-edited').addEventListener('click', () => showComparison(false));
  $('view-compare').addEventListener('click', () => showComparison(true));
  $('compare-position').addEventListener('input', event => updateComparisonPosition(event.target.value));
  const moveDivider = event => {
    const bounds = $('image-frame').getBoundingClientRect();
    if (bounds.width) updateComparisonPosition((event.clientX - bounds.left) / bounds.width * 100);
  };
  $('image-frame').addEventListener('pointerdown', event => {
    if (!comparing || !event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    $('compare-position').focus({ preventScroll: true });
    $('image-frame').setPointerCapture(event.pointerId);
    moveDivider(event);
  });
  $('image-frame').addEventListener('pointermove', event => {
    if (comparing && $('image-frame').hasPointerCapture(event.pointerId)) moveDivider(event);
  });
  $('image-frame').addEventListener('pointerup', event => {
    if ($('image-frame').hasPointerCapture(event.pointerId)) $('image-frame').releasePointerCapture(event.pointerId);
  });

  function setConnection(state, label) {
    $('connection-state').dataset.state = state;
    $('connection-state').textContent = label;
  }

  // Wording per task: text to image, image editing, or upscaling (no prompt, square output).
  function taskWords(model) {
    if (model?.upscales) return { action: 'Upscale image', busy: 'Upscaling', done: 'Upscaled', empty: 'No upscaled image yet',
      hint: 'Add an image to upscale.', creating: 'Upscaling your image…' };
    if (model?.edits_image) return { action: 'Edit image', busy: 'Editing', done: 'Edited', empty: 'No edited image yet',
      hint: 'Add an image and a prompt.', creating: 'Applying your changes…' };
    if (model?.video) return { action: 'Generate video', busy: 'Generating', done: 'Generated', empty: 'No video yet',
      hint: startsFromImage(model) ? 'Enter a prompt to start. Add an image to start the video from it.' : 'Enter a prompt to start.', creating: `Creating your video… this takes ${model.video_limits?.time_hint || 'about a minute'}.`, noun: 'video' };
    return { action: 'Generate image', busy: 'Generating', done: 'Generated', empty: 'No image yet',
      hint: 'Enter a prompt to start.', creating: 'Creating your image…' };
  }

  function updateAction(model) {
    const words = taskWords(model);
    $('generate').textContent = words.action;
    $('prompt-label').textContent = model.edits_image ? 'Editing instructions' : 'Prompt';
    $('prompt').placeholder = model.edits_image
      ? 'Describe what you want to change…'
      : model.video ? 'Describe your video…' : 'Describe your image…';
    // The upscaler takes no prompt: hide the editor and presets, keep status and the button.
    const noPrompt = model.prompt_required === false;
    $('prompt-label').closest('.composer-label').hidden = noPrompt;
    $('prompt').hidden = noPrompt;
    $('save-preset').hidden = noPrompt;
    if (!outputUrl) {
      $('preview-state').textContent = 'Waiting for input';
      $('preview-message').textContent = words.empty;
      $('preview-hint').textContent = words.hint;
    }
  }

  function disableControls(disabled) {
    $('controls').disabled = $('composer-controls').disabled = $('prompt').disabled = disabled;
  }

  function status(message, error = false) {
    $('status').textContent = message;
    $('status').dataset.error = String(error);
  }

  async function readResponse(response) {
    let data;
    try { data = await response.json(); }
    catch { throw new Error(`Invalid response (HTTP ${response.status}).`); }
    if (!response.ok) {
      const error = typeof data.error === 'string' ? data.error : data.error?.message;
      throw Object.assign(new Error(error || `Request failed (HTTP ${response.status}).`),
                          { cancelled: data.cancelled === true });
    }
    return data;
  }

  // Stop: ask the server to stop the running image or video (models with supports_cancel). The generation
  // request then ends with "cancelled" and the submit handler shows it as stopped.
  async function stopGeneration() {
    $('stop').disabled = true;
    $('stop').textContent = 'Stopping…';
    status('Stopping…');
    try {
      await readResponse(await fetch(new URL('cancel', api), { method: 'POST' }));
    } catch {
      $('stop').disabled = false;  // already finished, or the server could not stop it
      $('stop').textContent = 'Stop';
    }
  }

  // "stream": true replies: server-sent events. onFrame gets each partial image; the completed event
  // becomes the same { data, metadata } a plain reply has. Errors before the stream are JSON.
  async function readEvents(response, onFrame) {
    if (!(response.headers.get('content-type') || '').startsWith('text/event-stream')) return readResponse(response);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    let completed = null;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      for (let end; (end = buffer.indexOf('\n\n')) >= 0;) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        let name = 'message';
        let text = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event: ')) name = line.slice(7);
          else if (line.startsWith('data: ')) text += line.slice(6);
        }
        let payload;
        try { payload = JSON.parse(text); } catch { continue; }
        if (name === 'error') {
          throw Object.assign(new Error(payload.error?.message || 'Request failed.'),
                              { cancelled: payload.error?.code === 'cancelled' });
        }
        if (name.endsWith('.completed')) completed = payload;
        else if (name.endsWith('.partial_image')) onFrame(payload);
      }
    }
    if (!completed) throw new Error('The server stopped before sending the image.');
    return { data: [{ b64_json: completed.b64_json, url: completed.url }], metadata: completed.metadata };
  }

  function fillOptions(select, values, selected) {
    select.replaceChildren(...values.map(value => new Option(String(value), String(value))));
    if (values.map(String).includes(String(selected))) select.value = String(selected);
  }

  // A merged model (one entry for text to image and editing, "edit_model"): with input images, its edit model.
  const editPartner = model => model?.edit_model ? models.find(other => other.id === model.edit_model) : undefined;
  function selectedModel() {
    const model = models.find(model => model.id === $('model').value);
    const edit = editPartner(model);
    return edit && references.length ? edit : model;
  }
  // The model whose reference rules apply: a merged model takes images by its edit model's rules.
  const referenceModel = model => editPartner(model) || model;
  let renderedModelId;

  function sizeLabel(size) {
)VGFHTML"
R"VGFHTML(    const [w, h] = size.split('x').map(Number);
    return `${w} × ${h}`;
  }

  const qwenEdit = 'qwen-image-2.1-turbo-edit';
  const references = [];
  let lastFrame = null;
  let nextReferenceId = 1;
  let draggedReferenceIndex = null;
  let inputSize = null;
  const referenceLimit = (model = selectedModel()) => referenceModel(model)?.reference_limit || 1;
  const referenceBudget = (model = selectedModel()) => referenceModel(model)?.reference_token_limit || 0;
  const referencePatch = (model = selectedModel()) => referenceModel(model)?.reference_patch_size || 16;
  // Workers that resize references themselves (FLUX.3): tokens are counted after that step.
  const workerPreparation = (model = selectedModel()) => referenceModel(model)?.reference_preparation || '';
  const showsTokens = (model = selectedModel()) => Boolean(referenceBudget(model) || workerPreparation(model));
  const usesNativeReferences = (model = selectedModel()) => referenceModel(model)?.native_references === true;
  const isMultiReference = () => referenceLimit() > 1;
  // Image to video (LTX-Video, MiniMax-H3, Wan2.2): one optional first frame. 512 and 1024 cap the long edge.
  // The video-size choice and Auto send the frame at the output size.
  const startsFromImage = (model = selectedModel()) => Boolean(model?.video && model?.image_to_video);
  const takesImage = (model = selectedModel()) => Boolean(model?.edits_image || startsFromImage(model) || editPartner(model));
  // The output size follows the input image (Output size panel): edits, and a video with a first frame.
  const sizedFromInput = (model = selectedModel()) => Boolean(model?.size_limits &&
    ((model.edits_image && !model.upscales) || (startsFromImage(model) && inputSize)));
  const generationDimensions = {};
  const editDimensions = {};
  let previousSize;

  function toggleMatchSize() {
    const match = $('source-size').checked;
    for (const id of ['edit-preset', 'lock-ratio']) $(id).disabled = match;
    for (const id of ['width', 'height']) $(id).readOnly = match;
    if (match) {
      previousSize = [$('width').value, $('height').value];
      if (startsFromImage() && inputSize) applyMatchedVideoSize();
    } else if (previousSize) {
      [$('width').value, $('height').value] = previousSize;
      previousSize = null;
    }
    updateSendingSize();
  }

  function applyEditPreset() {
    const value = $('edit-preset').value;
    if (value === 'custom') return;
    let sides = value.split('x').map(Number);
    // A first-frame video's presets already have the image's shape: use them as they are.
    if ($('lock-ratio').checked && !startsFromImage()) {
      const scale = Math.min(sides[0] / inputSize.width, sides[1] / inputSize.height);
      sides = scaledInput(scale, selectedModel().size_limits);
    }
    [$('width').value, $('height').value] = sides;
    if (startsFromImage()) updateSendingSize();
  }

  function scaledInput(scale, limits) {
    const first = Math.ceil(limits.min / limits.multiple) * limits.multiple;
    const last = Math.floor(limits.max / limits.multiple) * limits.multiple;
    const snap = side => Math.min(last, Math.max(first, Math.round(side * scale / limits.multiple) * limits.multiple));
    const sides = () => [snap(inputSize.width), snap(inputSize.height)];
    while (limits.max_pixels && sides()[0] * sides()[1] > limits.max_pixels) scale *= 0.99;
    return sides();
  }

  function applyInputSize(edge) {
    const { size_limits: limits } = selectedModel();
    const longest = Math.max(inputSize.width, inputSize.height);
    const max = Math.floor(limits.max / limits.multiple) * limits.multiple;
    const target = edge === Infinity ? Math.min(longest, max) : Math.min(edge, max);
    const [width, height] = scaledInput(target / longest, limits);
    $('width').value = width;
    $('height').value = height;
  }

  // Video first frame. With a canvas rule (MiniMax-H3, as its released pipeline): short edge
  // canvas_short_edge, area capped at canvas_max_pixels, scaled down to the largest side, sides rounded
  // half-to-even to the multiple.
  // Otherwise (LTX) the image's shape at about the area of the model's default video size.
  function videoInputSize(model = selectedModel()) {
    const { size_limits: limits, supported_sizes: sizes, video_limits: video = {} } = model;
    if (video.canvas_short_edge) {
      const roundEven = x => { const f = Math.floor(x), d = x - f; return d > 0.5 || (d === 0.5 && f % 2) ? f + 1 : f; };
      const first = Math.ceil(limits.min / limits.multiple) * limits.multiple;
      const last = Math.floor(limits.max / limits.multiple) * limits.multiple;
      const snap = side => Math.min(last, Math.max(first, roundEven(side / limits.multiple) * limits.multiple));
      const ratio = inputSize.width / inputSize.height, edge = video.canvas_short_edge;
      let [width, height] = ratio >= 1 ? [edge * ratio, edge] : [edge, edge / ratio];
      if (width * height > video.canvas_max_pixels) {
        const scale = Math.sqrt(video.canvas_max_pixels / (width * height));
        width *= scale; height *= scale;
      }
      if (Math.max(width, height) > limits.max) {  // this port's largest side, keeping the shape
        const scale = limits.max / Math.max(width, height);
        width *= scale; height *= scale;
      }
      return [snap(width), snap(height)];
    }
    const [defaultWidth, defaultHeight] = (sizes && sizes[0] || '1216x704').split('x').map(Number);
    const max = Math.floor(limits.max / limits.multiple) * limits.multiple;
    const scale = Math.min(Math.sqrt(defaultWidth * defaultHeight / (inputSize.width * inputSize.height)),
                           max / Math.max(inputSize.width, inputSize.height));
    return scaledInput(scale, limits);
  }
  function applyVideoInputSize() { [$('width').value, $('height').value] = videoInputSize(); }

  // Output presets for a video with a first frame: the image's own shape at several sizes (long side
  // max, then every 128 px down), each side rounded to the step, plus the start size. Sorted largest first.
  function videoShapeSizes(model = selectedModel()) {
    const limits = model.size_limits, step = limits.multiple;
    const longest = Math.max(inputSize.width, inputSize.height);
    const sizes = new Set([videoInputSize(model).join('x')]);
    for (let edge = Math.floor(limits.max / step) * step; edge >= limits.min; edge -= 128) {
      const scale = edge / longest;
      const width = Math.round(inputSize.width * scale / step) * step, height = Math.round(inputSize.height * scale / step) * step;
      if (Math.min(width, height) < limits.min || Math.max(width, height) > limits.max) continue;
      sizes.add(`${width}x${height}`);
    }
    return [...sizes].sort((a, b) => b.split('x').reduce((x, y) => x * y) - a.split('x').reduce((x, y) => x * y));
  }

  // Match input for a video: the model's canvas for the image if it has one, else the image's own size.
  function applyMatchedVideoSize() {
    if (selectedModel().video_limits?.canvas_short_edge) applyVideoInputSize();
    else applyInputSize(Infinity);
  }

  // The starting output size after an input image is added.
  function applyDefaultInputSize() {
    if (startsFromImage()) applyVideoInputSize();
    else applyInputSize(1024);
  }

  function describeInput(width, height) {
    let a = width, b = height;
    while (b) [a, b] = [b, a % b];
    return `${width} × ${height} px · ${width / a}:${height / a}`;
  }

  function syncCustomRatio(anchor = 'width', commit = false) {
    if (!$('lock-ratio').checked || $('edit-size').hidden || $('source-size').checked) return;
    const { size_limits: limits } = selectedModel();
    const value = Number($(anchor).value);
    if (value <= 0) return;
    const max = Math.floor(limits.max / limits.multiple) * limits.multiple;
    const scale = Math.min(value / inputSize[anchor], max / Math.max(inputSize.width, inputSize.height));
    const [width, height] = scaledInput(scale, limits);
    if (commit || anchor !== 'width') $('width').value = width;
    if (commit || anchor !== 'height') $('height').value = height;
    if (startsFromImage()) updateSendingSize();
  }

  let sizesFor = null;
  function fillSizes(model) {
    // A video model starts at its own default size (the first preset), not the size another model used.
    const previous = model.video && sizesFor !== model.id ? '' : $('size').value;
    sizesFor = model.id;
    const options = model.supported_sizes.map(size => new Option(sizeLabel(size), size));
    const limits = model.size_limits;
    if (limits) {
      options.push(new Option('Custom…', 'custom'));
      for (const id of ['width', 'height']) {
        Object.assign($(id), { min: limits.min, max: limits.max, step: limits.multiple });
      }
    }
    $('size').replaceChildren(...options);
    if (options.some(option => option.value === previous)) $('size').value = previous;
    $('size-help').textContent = limits
      ? `${limits.min}–${limits.max} px · step ${limits.multiple}`
      : 'Sizes supported by this model.';
    updateCustomSize();
  }

  function updateCustomSize() {
    const limits = selectedModel()?.size_limits;
    const edit = sizedFromInput();
    const ready = edit && Boolean(inputSize);
    const dimensions = $('custom-size');
    if (edit !== (dimensions.parentElement.id === 'edit-dimensions')) {
      const nextValues = edit ? editDimensions : generationDimensions;
      const previousValues = edit ? generationDimensions : editDimensions;
      for (const side of ['width', 'height']) {
        previousValues[side] = $(side).value;
        $(side).value = nextValues[side];
      }
      (edit ? $('edit-dimensions') : $('generation-dimensions')).append(dimensions);
      if (ready && (!editDimensions.width || startsFromImage())) applyDefaultInputSize();
    }
    $('edit-size').hidden = !ready;
    $('size').disabled = edit;
    $('size').closest('.field').hidden = $('generation-size').hidden = edit;
    if (ready) {
      $('edit-size-help').textContent = `${limits.min}–${limits.max} px · step ${limits.multiple}` +
        (limits.max_pixels ? ` · up to ${limits.max_pixels / 1e6} megapixels` : '');
      const preset = $('edit-preset');
      const video = startsFromImage();
      const current = `${$('width').value}x${$('height').value}`;
      const presets = video ? videoShapeSizes() : selectedModel().supported_sizes;
      fillOptions(preset, ['custom', ...presets], video && presets.includes(current) ? current : preset.value);
      preset.options[0].text = 'Custom…';
      const start = video ? videoInputSize().join('x') : '';
      for (const option of [...preset.options].slice(1)) {
        option.text = sizeLabel(option.value) + (option.value === start ? ' · default' : '');
      }
      updateSendingSize();
    }
    for (const side of ['width', 'height']) $(side).readOnly = edit && $('source-size').checked;
)VGFHTML"
R"VGFHTML(    const custom = edit ? ready : $('size').value === 'custom';
    $('custom-size').hidden = !custom;
    $('width').disabled = $('height').disabled = !custom;
    if (!ready && startsFromImage() && (inputSize || lastFrame)) updateSendingSize();
  }

  // Factor upscalers (Kandinsky ImageSR): output = input x scale, with a strength preset.
  const upscaleFactors = model => (model?.upscale_factors?.length ? model.upscale_factors : null);
  let upscaleFor = null;
  function renderUpscaleOptions(model) {
    const factors = upscaleFactors(model);
    if (factors) document.body.dataset.factor = 'true'; else delete document.body.dataset.factor;
    $('upscale-options').hidden = $('upscale-strength-field').hidden = !factors;
    if (!factors || upscaleFor === model.id) return updateUpscaleOutput();
    upscaleFor = model.id;
    const track = $('upscale-factors');
    track.replaceChildren(...factors.map(factor => {
      const label = document.createElement('label');
      const input = Object.assign(document.createElement('input'), { type: 'radio', name: 'upscale-factor', value: String(factor) });
      input.checked = factor === model.default_upscale_factor;
      input.addEventListener('change', updateUpscaleOutput);
      const text = document.createElement('span');
      text.textContent = factor === 1 ? '×1 Enhance' : '×' + factor;
      label.append(input, text);
      return label;
    }));
    const strength = model.strength || { min: 0, max: 8, default: 4 };
    Object.assign($('upscale-strength'), { min: strength.min, max: strength.max, value: strength.default });
    updateUpscaleOutput();
  }
  function chosenUpscale() {
    return Number(document.querySelector('input[name="upscale-factor"]:checked')?.value || 0);
  }
  function updateUpscaleOutput() {
    const model = selectedModel();
    $('upscale-strength-value').textContent = $('upscale-strength').value;
    if (!upscaleFactors(model)) return;
    const max = model.max_upscale_side || Infinity;
    const fits = factor => !inputSize || Math.max(inputSize.width, inputSize.height) * factor <= max;
    const boxes = [...document.querySelectorAll('input[name="upscale-factor"]')];
    for (const box of boxes) box.disabled = !fits(Number(box.value));
    // A scale that no longer fits falls back to the largest one that does.
    if (!boxes.some(box => box.checked && !box.disabled)) {
      const allowed = boxes.filter(box => !box.disabled);
      if (allowed.length) allowed[allowed.length - 1].checked = true;
    }
    const factor = chosenUpscale();
    $('upscale-output').textContent = !inputSize ? 'Output: input size × scale'
      : !factor ? `Too large: at most ${max} px per side`
      : `Output ${inputSize.width * factor} × ${inputSize.height * factor}`;
  }

  function chosenSize(model) {
    if ($('size').value !== 'custom' && !sizedFromInput(model)) return $('size').value;
    const limits = model.size_limits;
    const sides = [Number($('width').value), Number($('height').value)];
    if (sides.some(side => !Number.isInteger(side) || side < limits.min || side > limits.max || side % limits.multiple)) {
      throw new Error(`Each side must be ${limits.min}–${limits.max} px · step ${limits.multiple}.`);
    }
    if (model.upscales && sides[0] !== sides[1]) throw new Error('Upscaling output is square: use the same width and height.');
    if (limits.max_aspect && !model.video && Math.max(...sides) > limits.max_aspect * Math.min(...sides))
      throw new Error('Output aspect ratio must be at most ' + limits.max_aspect + ':1.');
    if (limits.max_pixels && sides[0] * sides[1] > limits.max_pixels)
      throw new Error(`This model edits images of up to ${limits.max_pixels / 1e6} megapixels, such as 1024 × 1024.`);
    return `${sides[0]}x${sides[1]}`;
  }

  // A step-distilled LoRA (MOSS turbo4, dmd8) comes with its own step count.
  function chosenLoras(model) {
    const names = new Set([...$('lora-list').querySelectorAll('input:checked')].map(box => box.value));
    return (model.loras || []).filter(lora => names.has(lora.name));
  }

  function recommendedSteps(model) {
    const steps = chosenLoras(model).find(lora => lora.steps)?.steps;
    return model.supported_steps.includes(steps) ? steps : model.default_steps;
  }

  // Only one distilled LoRA at a time, with its steps. Other LoRAs leave the steps alone.
  function loraChanged(model, lora, box) {
    if (!lora.steps) return;
    if (box.checked) {
      for (const other of $('lora-list').querySelectorAll('input:checked')) {
        if (other !== box && model.loras.find(entry => entry.name === other.value)?.steps) other.checked = false;
      }
    }
    const steps = recommendedSteps(model);
    $('steps').value = String(steps);
    status(`${box.checked ? `${lora.name} selected` : `${lora.name} off`}. Generation steps set to ${steps}.`);
  }

  function fillLoras(model) {
    $('lora-field').hidden = !model.loras && !model.lora_error;
    $('lora-error').hidden = !model.lora_error;
    $('lora-error').textContent = model.lora_error ? `Cannot load styles. ${model.lora_error}` : '';
    const files = { ok: 'Ready', download: 'Downloads on first use', missing: 'Unavailable' };
    $('lora-list').replaceChildren(...(model.loras || []).map(lora => {
      const item = document.createElement('div');
      const row = document.createElement('div');
      row.className = 'lora-row';
      const info = document.createElement('div');
      info.className = 'lora-info';
      const label = document.createElement('label');
      const box = document.createElement('input');
      const name = document.createElement('span');
      const availability = document.createElement('span');
      item.className = 'lora';
      item.dataset.missing = String(lora.status === 'missing');
      box.type = 'checkbox';
      box.value = lora.name;
      box.checked = lora.enabled && lora.status !== 'missing';
      box.disabled = lora.status === 'missing';
      box.addEventListener('change', () => loraChanged(model, lora, box));
      name.className = 'lora-name';
      name.textContent = lora.name;
      availability.className = 'badge';
      availability.textContent = files[lora.status] || lora.status;
      label.title = availability.textContent;
      box.setAttribute('aria-label', `${lora.name}: ${availability.textContent}`);
      label.append(box, name);
      row.append(label);
      item.append(row);
      info.append(availability);
      if (lora.trigger) {
        const trigger = document.createElement('p');
        trigger.className = 'lora-trigger';
        trigger.textContent = `Prompt words: ${lora.trigger}`;
        const add = document.createElement('button');
        add.type = 'button';
        add.className = 'lora-add';
        add.textContent = 'Add words';
        add.setAttribute('aria-label', `Add ${lora.name} to prompt`);
        add.disabled = box.disabled;
        add.addEventListener('click', () => {
          const words = lora.trigger.split(',').map(word => word.trim()).filter(Boolean);
          const existing = $('prompt').value.toLocaleLowerCase();
          const missing = words.filter(word => !existing.includes(word.toLocaleLowerCase()));
          if (missing.length) {
            const prompt = $('prompt');
            const text = prompt.value;
            prompt.setRangeText((text.trim() ? ', ' : '') + missing.join(', '), text.length, text.length);
          }
          box.checked = true;
          $('prompt').focus();
          status(`${lora.name} selected.`);
          loraChanged(model, lora, box);
        });
        info.append(trigger);
        row.append(add);
      }
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = 'Details';
      summary.setAttribute('aria-label', `${lora.name} details`);
      details.append(summary, info);
      const lines = [`File: ${lora.file}`, `Strength: ${Number(lora.scale).toFixed(2)}`, `License: ${lora.license || 'Not specified'}`];
      if (lora.steps) lines.unshift(`Steps: ${lora.steps} (choose only one LoRA of this kind)`);
      for (const line of lines) {
        const small = document.createElement('small');
        small.textContent = line;
        info.append(small);
      }
      item.append(details);
      return item;
    }));
    if (!model.loras?.length && model.loras) {
      const empty = document.createElement('small');
      empty.className = 'help';
      empty.textContent = 'No styles are available for this model.';
      $('lora-list').append(empty);
    }
  }

  function updateModel(preserve = false) {
    const model = selectedModel();
    if (!model) return;
    renderedModelId = model.id;
    const styles = preserve
      ? new Set([...$('lora-list').querySelectorAll('input:checked')].map(box => box.value))
      : new Set();
    const previousSteps = Number($('steps').value);
    fillSizes(model);
    fillLoras(model);
    if (preserve) {
      for (const box of $('lora-list').querySelectorAll('input')) {
        box.checked = !box.disabled && styles.has(box.value);
      }
    }
    // After the LoRAs: a distilled one that is on by default sets the steps.
    const steps = preserve && model.supported_steps.includes(previousSteps) ? previousSteps : recommendedSteps(model);
    fillOptions($('steps'), model.supported_steps, steps);
    $('steps').disabled = model.supported_steps.length < 2;
    $('steps-help').hidden = model.supported_steps.length > 1;
    const count = model.loras?.length || 0;
    $('style-count').textContent = count ? `(${count})` : '';
    if (!preserve) $('seed').value = model.default_seed;
    $('input-field').hidden = !takesImage(model);
    $('keep-denoising-field').hidden = !model.keep_denoising;
    $('live-preview-field').hidden = !model.supports_preview;
    $('video-length').hidden = !model.video;
    $('video-audio').hidden = !model.video_limits?.audio_prompt;
    applyVideoDefaults(model);
    document.querySelector('label[for="size"]').textContent = model.video ? 'Video size' : 'Image size';
    updateVideoLength();
    $('input-image').disabled = !takesImage(model);
    $('input-image').multiple = isMultiReference();
    $('input-image').accept = usesNativeReferences(model) ? 'image/png,image/jpeg' : 'image/png,image/jpeg,image/bmp,image/gif';
    document.body.dataset.task = model.upscales ? 'upscale' : model.edits_image ? 'edit' : 'generate';
    $('ref-heading').textContent = model.upscales ? 'Image to upscale' : model.video ? 'First frame (optional)' : editPartner(model) ? 'References (optional)' : 'References';
    $('last-frame-field').hidden = !model.video_limits?.last_frame;
    if (!model.video_limits?.last_frame) clearLastFrame();
    else renderLastFrame();
    $('view-edited').textContent = model.upscales ? 'Upscaled image' : 'Edited image';
    renderUpscaleOptions(model);
    renderReferences();
    updateAction(model);
  }

  // Video models: frames = the nearest 8k + 1 to seconds x fps (as the server computes them).
  // Frame counts per model: frame_step * k + frame_offset (LTX 8k + 1, MiniMax-H3 17k + 5).
  const frameRule = model => {
    const limits = model.video_limits || {};
    const step = limits.frame_step || 8, offset = limits.frame_offset || 1;
    return { step, offset, min: limits.min_frames || step + offset, max: limits.max_frames || 121 };
  };
  let videoDefaultsFor = null;
  // The selected video model's frame rates and default length (kept while the same model stays selected).
  function applyVideoDefaults(model) {
    if (!model?.video || videoDefaultsFor === model.id) return;
    videoDefaultsFor = model.id;
    const limits = model.video_limits || {};
    const rates = limits.frame_rates?.length ? limits.frame_rates : [24, 25, 30];
    const rate = limits.default_frame_rate || 30;
    $('frame-rate').replaceChildren(...rates.map(value => new Option(String(value), String(value), value === rate, value === rate)));
    $('frame-rate').disabled = rates.length < 2;
    delete $('video-seconds').dataset.freeSeconds;
    delete $('video-seconds').dataset.wantedSeconds;
    $('video-seconds').value = String(Math.round((limits.default_seconds || 4) * 100) / 100);
    // One allowed length (MiniMax-H3: 124 frames): show it, not an input.
    $('video-seconds').disabled = (limits.min_frames || 0) > 0 && limits.min_frames === limits.max_frames;
  }
  // The longest valid frame count at the chosen size: the worker limits video tokens on the NPU
  // (video_limits.max_video_tokens; mirrors max_frames_for_size in the server).
  function sizeMaxFrames(model) {
    const rule = frameRule(model), limits = model.video_limits || {};
    let size = '';
    try { size = chosenSize(model); } catch { return { max: rule.max, size }; }
    // Image to video: a shorter limit (MiniMax-H3: 124 frames with a first frame).
    const withImage = limits.max_frames_with_image && startsFromImage(model) && activeReferences().length > 0;
    const imageMax = withImage ? Math.min(rule.max, limits.max_frames_with_image) : rule.max;
    if (!limits.max_video_tokens) return { max: imageMax, size, withImage };
    const [width, height] = size.split('x').map(Number);
    const perLatent = Math.floor(width / limits.token_side) * Math.floor(height / limits.token_side);
    let max = rule.max;
    while (max >= rule.min &&
           perLatent * (Math.floor((max - rule.offset) / rule.step) * limits.latents_per_step + limits.latent_offset) > limits.max_video_tokens) {
      max -= rule.step;
    }
    return { max: Math.min(max, imageMax), size, withImage, sizeLimited: max < imageMax || (max < rule.max && !withImage) };
  }
  function videoFrames(model) {
    const seconds = Number($('video-seconds').value), fps = Number($('frame-rate').value);
    if (!(seconds > 0)) throw new Error('Length must be a positive number of seconds.');
    const rule = frameRule(model);
    if (model.video_limits?.round_up_frames) {
      // MiniMax-H3: the length rounds up to the next valid frame count, which has to fit the model's range.
      const wanted = Math.round(seconds * fps);
)VGFHTML"
R"VGFHTML(      const frames = wanted <= rule.offset ? rule.offset : Math.ceil((wanted - rule.offset) / rule.step) * rule.step + rule.offset;
      const { max, size, withImage, sizeLimited } = sizeMaxFrames(model);
      if (frames < rule.min || frames > max) {
        if (withImage && !sizeLimited) {
          throw new Error(rule.min === max ? `With a first frame the length is ${(max / fps).toFixed(2)} s (${max} frames).`
                                           : `With a first frame the length must be ${(rule.min / fps).toFixed(2)}–${(max / fps).toFixed(2)} s (${rule.min}–${max} frames).`);
        }
        throw new Error(`Length must be ${(rule.min / fps).toFixed(2)}–${(max / fps).toFixed(2)} s at ${fps} fps (${rule.min}–${max} frames)` +
          (sizeLimited ? ` at ${size.replace('x', ' × ')}. Choose a smaller size for a longer video.` : '.'));
      }
      return { seconds, fps, frames, max, withImage, sizeLimited };
    }
    const wanted = rule.step * Math.max((rule.min - rule.offset) / rule.step, Math.round((seconds * fps - rule.offset) / rule.step)) + rule.offset;
    if (wanted > rule.max) throw new Error(`At most ${(rule.max / fps).toFixed(2)} s at ${fps} fps (${rule.max} frames).`);
    // A large size allows fewer frames (Wan2.2): make the longest video that fits, and say so under the box.
    const { max, size, sizeLimited } = sizeMaxFrames(model);
    if (max < rule.min) throw new Error('This size is too large for a video. Choose a smaller size.');
    const frames = Math.min(wanted, max);
    return { seconds: frames < wanted ? frames / fps : seconds, fps, frames, max, size, sizeLimited, shortened: frames < wanted };
  }
  // Wan2.2: a size that allows only a shorter video puts its longest length in the box. The length that was
  // there comes back with a size that allows it.
  function fitVideoLength(model) {
    const box = $('video-seconds');
    if (box.dataset.wantedSeconds !== undefined) {
      box.value = box.dataset.wantedSeconds;
      delete box.dataset.wantedSeconds;
    }
    try {
      const { frames, fps, shortened } = videoFrames(model);
      if (!shortened) return;
      box.dataset.wantedSeconds = box.value;
      box.value = String(Math.round(frames / fps * 100) / 100);
    } catch { /* updateVideoLength shows the message */ }
  }
  function updateVideoLength(typing) {
    const model = selectedModel();
    if (!model?.video) return;
    // A first frame with one allowed length (MiniMax-H3: 124 frames): show that length, locked; restore the
    // text-to-video length when the image is removed.
    const limits = model.video_limits || {}, secondsBox = $('video-seconds');
    const imageFixed = Boolean(limits.max_frames_with_image) && limits.max_frames_with_image === limits.min_frames &&
                       startsFromImage(model) && activeReferences().length > 0;
    if (imageFixed && secondsBox.dataset.freeSeconds === undefined) {
      secondsBox.dataset.freeSeconds = secondsBox.value;
      secondsBox.value = String(Math.round(limits.max_frames_with_image / (Number($('frame-rate').value) || 24) * 100) / 100);
      secondsBox.disabled = true;
    } else if (!imageFixed && secondsBox.dataset.freeSeconds !== undefined) {
      secondsBox.value = secondsBox.dataset.freeSeconds;
      delete secondsBox.dataset.freeSeconds;
      secondsBox.disabled = (limits.min_frames || 0) > 0 && limits.min_frames === limits.max_frames;
    }
    if (typing !== true) fitVideoLength(model);
    try {
      const { fps, frames, max, size, withImage, sizeLimited, shortened } = videoFrames(model);
      const rule = frameRule(model);
      $('video-length-help').textContent = `${frames} frames = ${(frames / fps).toFixed(2)} s (frames are ${rule.step}k + ${rule.offset}` +
        `${model.video_limits?.round_up_frames ? ', rounded up' : ''}). ` +
        (model.video_limits?.round_up_frames ? (rule.min === max ? (withImage ? 'Fixed length with a first frame.' : 'Fixed length.')
                                                                 : `${(rule.min / fps).toFixed(2)}–${(max / fps).toFixed(2)} s` +
                                                (sizeLimited ? ' at this size.' : withImage ? ' with a first frame.' : '.'))
                                              : !sizeLimited ? `At most ${(max / fps).toFixed(2)} s.`
                                              : `${shortened ? 'Shortened: this is the longest' : `At most ${(max / fps).toFixed(2)} s`}` +
                                                ` at ${size.replace('x', ' × ')}.`);
      $('video-length-help').dataset.error = 'false';
    } catch (error) {
      $('video-length-help').textContent = error.message;
      $('video-length-help').dataset.error = 'true';
    }
  }
  // The box is not changed while someone types in it, only when they are done.
  $('video-seconds').addEventListener('input', () => { delete $('video-seconds').dataset.wantedSeconds; updateVideoLength(true); });
  $('video-seconds').addEventListener('change', () => updateVideoLength());
  $('frame-rate').addEventListener('change', updateVideoLength);
  // The longest video depends on the size (MiniMax-H3).
  for (const id of ['size', 'width', 'height', 'edit-preset', 'source-size']) {
    $(id).addEventListener(id === 'width' || id === 'height' ? 'input' : 'change', () => setTimeout(updateVideoLength));
  }

  async function loadModels() {
    const previous = $('model').value;
    disableControls(true);
    $('retry').hidden = true;
    setConnection('connecting', 'Connecting');
    status('Connecting to your server…');
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    try {
      const data = await readResponse(await fetch(new URL('models', api), { signal: controller.signal, cache: 'no-store' }));
      if (!Array.isArray(data.data) || !data.data.length) throw new Error('No models available.');
      models = data.data;
      const groups = [];
      // Image models in two groups (the SeedVR2 upscaler is listed with the edit models), video models in a third.
      // A model with "merged_into" is listed once, under its generation model (add an image to edit).
      const tasks = [['Generation', model => !model.edits_image && !model.video],
                     ['Editing', model => Boolean(model.edits_image) && !model.upscales && !model.video && !model.merged_into],
                     ['Upscaling', model => Boolean(model.upscales)],
                     ['Video', model => Boolean(model.video)]];
      for (const [label, belongs] of tasks) {
        const group = document.createElement('optgroup');
        group.label = label;
        for (const model of models.filter(belongs)) {
          group.append(new Option(model.id, model.id));
        }
        if (group.children.length) groups.push(group);
      }
      $('model').replaceChildren(...groups);
      const listed = model => model && (models.find(other => other.id === model.merged_into) || model);
      const preferred = listed(models.find(model => model.id === previous) || models.find(model => model.is_default) || models[0]);
      $('model').value = preferred.id;
      updateModel(preferred.id === previous);
      disableControls(false);
      setConnection('connected', 'Connected');
      status('Ready');
    } catch (error) {
      setConnection('error', 'Disconnected');
      status(`Cannot load models. ${error.message} `, true);
      $('retry').hidden = false;
    } finally { clearTimeout(timeout); }
  }

  $('random-seed').addEventListener('click', () => {
    const random = crypto.getRandomValues(new Uint32Array(1))[0] & 0x7fffffff;
    const previous = Number($('seed').value);
    $('seed').value = random === previous ? (random + 1) % 2147483648 : random;
    status('New seed selected.');
  });
  $('generation-form').addEventListener('keydown', event => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault();
      if ($('controls').disabled) return;
      if (event.target.id === 'width' || event.target.id === 'height') syncCustomRatio(event.target.id, true);
      $('generation-form').requestSubmit();
    }
  });
  $('generation-form').addEventListener('invalid', event => {
    let section = event.target.closest('details');
    while (section) { section.open = true; section = section.parentElement.closest('details'); }
    status(event.target.validationMessage, true);
  }, true);
  $('model').addEventListener('change', () => updateModel());
  $('size').addEventListener('change', updateCustomSize);
  $('upscale-strength').addEventListener('input', updateUpscaleOutput);
  $('edit-preset').addEventListener('change', applyEditPreset);
  $('source-size').addEventListener('change', toggleMatchSize);
  $('lock-ratio').addEventListener('change', () => {
    if ($('edit-preset').value === 'custom') syncCustomRatio('width', true);
    else applyEditPreset();
  });
  for (const side of ['width', 'height']) {
    $(side).addEventListener('input', () => {
      if (!$('edit-size').hidden) $('edit-preset').value = 'custom';
      syncCustomRatio(side);
      if (startsFromImage()) updateSendingSize();
    });
    $(side).addEventListener('change', () => {
      syncCustomRatio(side, true);
      if (startsFromImage()) updateSendingSize();
    });
  }
  $('refresh').addEventListener('click', loadModels);
  $('retry').addEventListener('click', loadModels);
  $('input-image').addEventListener('change', event => {
    const field = event.target;
    const files = [...field.files];
    field.value = '';
    if (files.length) addReferences(files);
  });
  $('last-frame-image').addEventListener('change', event => {
    const field = event.target;
    const files = [...field.files];
    field.value = '';
    if (files.length) setLastFrame(files[0]);
  });

  function showDetails(metadata, elapsed) {
    const labels = {
      '0_Model': 'Model', '1_Image_H': 'Height', '2_Image_W': 'Width',
      '3_Denoising_steps': 'Steps', '4_Seed': 'Seed', '5_Text_encoder': 'Text encoder',
      '5_Vae_encoder': 'VAE encoder',
      '6_Denoising': 'Denoising', '7_Vae_decoder': 'VAE decoder',
      '8_E2E_runtime': 'E2E runtime', '9_Worker_wall_time': 'Worker time (including loading)',
      '10_LoRAs': 'LoRAs', '11_Frames': 'Frames', '12_Frame_rate': 'Frames per second', '13_Duration': 'Length'
    };
    $('details').replaceChildren();
    for (const [key, label] of Object.entries(labels)) {
      if (metadata[key] === undefined) continue;
      const group = document.createElement('div');
      const term = document.createElement('dt');
      const value = document.createElement('dd');
      term.textContent = label;
      value.textContent = String(metadata[key]).replace(/(\d)s\b/g, '$1 s');
      group.append(term, value);
      $('details').append(group);
    }
    const time = document.createElement('div');
    const term = document.createElement('dt');
    const value = document.createElement('dd');
    term.textContent = 'Request time';
    value.textContent = `${elapsed.toFixed(2)} s`;
    time.append(term, value);
    $('details').append(time);
  }

  $('generation-form').addEventListener('submit', async event => {
    event.preventDefault();
    if ($('controls').disabled) return;
    const model = selectedModel();
    const inputs = activeReferences();
    if (model.edits_image && !inputs.length) {
      status(model.upscales ? 'Add an image to upscale.' : 'Add a reference image.', true);
      return;
    }
    const limit = referenceLimit(model);
    if (model.edits_image && inputs.length > limit) {
      status('Remove references to fit the ' + limit + '-image limit.', true);
      return;
    }
    const plan = model.edits_image ? referencePlan() : [];
    if (model.native_references && model.size_limits) {
      const { min, max_aspect: ratio } = model.size_limits;
      for (const { targetWidth: w, targetHeight: h } of plan) {
        if (Math.min(w, h) < min || (ratio && Math.max(w, h) > ratio * Math.min(w, h))) {
          status('Each aligned reference needs at least ' + min + ' px per side' +
            (ratio ? ' and an aspect ratio up to ' + ratio + ':1.' : '.'), true);
          return;
        }
      }
    }
    const budget = referenceBudget(model);
    if (budget && tokenCount(plan) > budget) {
      status('Choose Auto or a smaller input limit to fit the reference token budget.', true);
      return;
    }
    const needsPrompt = model.prompt_required !== false;
    let prompt = needsPrompt ? promptForModel(model).trim() : '';
    if (needsPrompt && model.video_limits?.audio_prompt) {
      // MiniMax-H3 reads its prompt verbatim; sound and music have their own fields in the format it was trained on.
      const sound = $('video-sound').value.trim(), music = $('video-music').value.trim();
      if (sound || music) {
        if (/^\s*integrated_multimodal_description\s*:/i.test(prompt)) {
          status('The prompt already has the sound and music lines. Clear the Sound and Music boxes, or write only the description.', true);
          return;
        }
        if (prompt) {
          prompt = `integrated_multimodal_description: ${prompt}\noverall_soundscape: ${sound || 'Natural ambient sound of the scene.'}\n` +
                   `non_diegetic_music: ${music || 'None.'}`;
        }
      }
    }
    if (needsPrompt && model.edits_image && $('prompt').querySelector('[data-missing]')) {
      status('Add the missing reference or remove its mention.', true);
      return;
    }
    if (needsPrompt && (!prompt || new TextEncoder().encode(prompt).length > 16384 || prompt.includes('\0'))) {
)VGFHTML"
R"VGFHTML(      status('Prompt must be 1–16384 bytes, without NUL.', true);
      return;
    }
    let size;
    try { size = upscaleFactors(model) ? null : chosenSize(model); }
    catch (error) { status(error.message, true); return; }
    if (upscaleFactors(model) && !chosenUpscale()) {
      status(`This image is too large to upscale: the output can be at most ${model.max_upscale_side} px per side.`, true);
      return;
    }
    const params = {
      model: model.id, prompt, size, n: 1,
      response_format: $('response-format').value,
      steps: Number($('steps').value), seed: Number($('seed').value)
    };
    if (!needsPrompt) { delete params.prompt; delete params.steps; }
    if (upscaleFactors(model)) {
      delete params.size;
      params.scale = chosenUpscale();
      params.creativity = Number($('upscale-strength').value);
    }
    const isVideo = Boolean(model.video);
    let length = null;
    if (isVideo) {
      try { length = videoFrames(model); }
      catch (error) { status(error.message, true); return; }
      delete params.steps;
      params.seconds = length.seconds;
      params.frame_rate = length.fps;
    }
    if (model.loras) params.loras = [...$('lora-list').querySelectorAll('input:checked')].map(box => box.value);
    if (model.keep_denoising) params.keep_denoising = $('keep-denoising').checked;
    const livePreview = Boolean(model.supports_preview && $('live-preview').checked);
    if (livePreview) {
      params.stream = true;
      params.preview = { interval: 1, size: 512 };
    }
    const firstFrame = startsFromImage(model) ? activeReferences()[0] : null;
    const endingFrame = model.video_limits?.last_frame ? lastFrame : null;
    const frameDataUrl = async (reference, label) => {
      const file = await scaleReference(frameSendDimensions(reference));
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error('Could not read the ' + label + '.'));
        reader.readAsDataURL(file);
      });
    };
    if (firstFrame) {
      try { params.image = await frameDataUrl(firstFrame, 'first-frame image'); }
      catch (error) { status(error.message, true); return; }
    }
    if (endingFrame) {
      try { params.last_image = await frameDataUrl(endingFrame, 'last-frame image'); }
      catch (error) { status(error.message, true); return; }
    }
    let body;
    let editInput = null;
    const headers = { Accept: 'application/json' };
    if (model.edits_image) {
      body = new FormData();
      for (const [key, value] of Object.entries(params)) {
        // Lists (loras) as comma-separated names, which the server reads in form fields; objects (preview) as JSON.
        body.append(key, Array.isArray(value) ? value.join(',') : typeof value === 'object' ? JSON.stringify(value) : String(value));
      }

    } else {
      headers['Content-Type'] = 'application/json';
      body = JSON.stringify(params);
    }
    disableControls(true);
    $('generation-form').setAttribute('aria-busy', 'true');
    const started = performance.now();
    const elapsed = () => (performance.now() - started) / 1000;
    $('preview-panel').dataset.busy = 'true';
    $('preview-panel').setAttribute('aria-busy', 'true');
    const words = taskWords(model);
    $('generate').textContent = words.busy + '…';
    if (!outputUrl) {
      $('preview-message').textContent = words.creating;
      $('preview-hint').textContent = 'Loading the model may take a moment.';
    }
    status(`${words.busy} your ${words.noun || 'image'}…`);
)VGFHTML"
R"VGFHTML(    let frameStep = '';
    const progress = () => {
      $('preview-state').textContent = `${words.busy}${frameStep ? ' · step ' + frameStep : ''} · ${elapsed().toFixed(0)} s`;
    };
    // Live preview: each frame replaces the panel's content until the image is ready.
    const showFrame = frame => {
      if (!frame.b64_json) return;
      $('live-frame').src = 'data:image/jpeg;base64,' + frame.b64_json;
      $('live-frame').hidden = false;
      $('preview-placeholder').querySelector('.empty-state').hidden = true;
      $('preview-placeholder').hidden = false;
      $('result').hidden = true;
      frameStep = `${frame.step}/${frame.steps}`;
      progress();
    };
    const hideFrames = () => {
      $('live-frame').hidden = true;
      $('live-frame').removeAttribute('src');
      $('preview-placeholder').querySelector('.empty-state').hidden = false;
    };
    progress();
    const timer = setInterval(progress, 1000);
    $('stop').hidden = !model.supports_cancel;
    $('stop').disabled = false;
    $('stop').textContent = 'Stop';
    let nextUrl = '';
    let nextBeforeUrl = '';
    try {
      if (model.edits_image) {
        for (const dimensions of plan) {
          const image = await scaleReference(dimensions);
          editInput ||= image;
          body.append('image', image);
        }
      }
      const route = isVideo ? 'videos/generations' : model.edits_image ? 'images/edits' : 'images/generations';
      const response = await fetch(new URL(route, api), { method: 'POST', headers, body });
      const data = livePreview ? await readEvents(response, showFrame) : await readResponse(response);
      const item = data.data?.[0];
      let blob;
      if (item?.b64_json) {
        const bytes = Uint8Array.from(atob(item.b64_json), char => char.charCodeAt(0));
        blob = new Blob([bytes], { type: isVideo ? 'video/mp4' : 'image/png' });
      } else if (item?.url) {
        const url = new URL(item.url, location.origin);
        if (!url.pathname.startsWith('/images/')) throw new Error('Unexpected image URL.');
        const response = await fetch(url.pathname + url.search);
        if (!response.ok) throw new Error(`Cannot load image (HTTP ${response.status}).`);
        blob = await response.blob();
      } else { throw new Error('No image returned.'); }
      if (isVideo && blob.type !== 'video/mp4') blob = new Blob([blob], { type: 'video/mp4' });
      nextUrl = URL.createObjectURL(blob);
      const decoded = isVideo ? document.createElement('video') : new Image();
      decoded.src = nextUrl;
      if (isVideo) {
        decoded.muted = true;
        await new Promise((resolve, reject) => {
          decoded.onloadedmetadata = resolve;
          decoded.onerror = () => reject(new Error('This browser cannot play the returned MP4.'));
        });
      } else {
        await decoded.decode();
      }
      const shownWidth = isVideo ? decoded.videoWidth : decoded.naturalWidth;
      const shownHeight = isVideo ? decoded.videoHeight : decoded.naturalHeight;
      nextBeforeUrl = await comparisonInput(editInput);
      if (outputUrl) URL.revokeObjectURL(outputUrl);
      if (beforeUrl) URL.revokeObjectURL(beforeUrl);
      outputUrl = nextUrl;
      nextUrl = '';
      beforeUrl = nextBeforeUrl;
      nextBeforeUrl = '';
      outputIsVideo = isVideo;
      $('output').hidden = isVideo;
      $('output-video').hidden = !isVideo;
      if (isVideo) {
        $('output').removeAttribute('src');
        $('output-video').src = outputUrl;
        $('output-video').play().catch(() => {});
      } else {
        $('output-video').pause();
        $('output-video').removeAttribute('src');
        $('output').src = outputUrl;
      }
      $('output').alt = model.upscales ? 'Upscaled image' : `${words.done} image: ${prompt}`;
      $('image-frame').style.setProperty('--image-ratio', shownWidth / shownHeight);
      if (beforeUrl) $('before-image').src = beforeUrl;
      else $('before-image').removeAttribute('src');
      $('comparison-tools').hidden = !beforeUrl;
      $('comparison-unavailable').hidden = !editInput || Boolean(beforeUrl);
      updateComparisonPosition(50);
      showComparison(Boolean(beforeUrl));
      $('result-heading').textContent = `${words.done} ${isVideo ? 'video' : 'image'}`;
      $('download').href = outputUrl;
      $('open-image').href = outputUrl;
      $('download').download = `vigenflow-${model.id}-${params.seed}.${isVideo ? 'mp4' : 'png'}`;
      $('download').textContent = isVideo ? 'Download MP4' : 'Download PNG';
      $('open-image').textContent = isVideo ? 'Open video' : 'View full size';
      showDetails(data.metadata || {}, elapsed());
      const e2e = data.metadata?.['8_E2E_runtime'];
      const runtime = e2e != null ? String(e2e).replace(/(\d)s\b/g, '$1 s') : `${elapsed().toFixed(2)} s`;
      const runtimeLabel = e2e != null ? 'E2E runtime' : 'Request time';
      const videoText = isVideo ? ` · ${length.frames} frames, ${(length.frames / length.fps).toFixed(2)} s at ${length.fps} fps` : '';
      $('result-summary').textContent = `${shownWidth} × ${shownHeight} px${videoText} · Seed ${params.seed} · ${runtimeLabel}: ${runtime}`;
      $('output-prompt').textContent = prompt;
      $('preview-state').textContent = isVideo ? 'Video ready' : 'Image ready';
      hideFrames();
      $('result').hidden = false;
      $('preview-placeholder').hidden = true;
      clearInterval(timer);
      status(`Done in ${runtime} (${e2e != null ? 'E2E' : 'request time'}). Your ${isVideo ? 'video' : 'image'} is ready.`);
      if (matchMedia('(max-width: 760px)').matches) {
        $('preview-panel').scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' });
      }
    } catch (error) {
      clearInterval(timer);
      hideFrames();
      if (outputUrl) {  // a live preview hid the last image
        $('result').hidden = false;
        $('preview-placeholder').hidden = true;
      }
      if (nextUrl) URL.revokeObjectURL(nextUrl);
      if (nextBeforeUrl) URL.revokeObjectURL(nextBeforeUrl);
      $('preview-state').textContent = outputUrl ? 'Previous image' : 'Try again';
      if (!outputUrl) {
        $('preview-message').textContent = `Your ${isVideo ? 'video' : 'image'} could not be created`;
        $('preview-hint').textContent = 'Check the error below.';
      }
      if (error.cancelled) {
        $('preview-state').textContent = 'Stopped';
        if (!outputUrl) {
          $('preview-message').textContent = 'Generation stopped';
          $('preview-hint').textContent = 'Change the prompt or settings and try again.';
        }
        status('Stopped.');
      } else {
        status(`${isVideo ? 'Video' : 'Image'} request failed: ${error.message}`, true);
      }
    } finally {
      clearInterval(timer);
      $('stop').hidden = true;
      disableControls(false);
      $('generation-form').removeAttribute('aria-busy');
      $('preview-panel').dataset.busy = 'false';
      $('preview-panel').removeAttribute('aria-busy');
      $('generate').textContent = taskWords(model).action;
    }
  });
  $('stop').addEventListener('click', stopGeneration);
  const composer = $('prompt');
  const nameSegments = new Intl.Segmenter(undefined, { granularity: 'grapheme' });
  let lastSelection = [0, 0];

  function editorOffsets() {
    const range = getSelection().rangeCount && getSelection().getRangeAt(0);
    if (!range || !composer.contains(range.commonAncestorContainer)) return lastSelection;
    const prefix = document.createRange();
    prefix.selectNodeContents(composer);
    prefix.setEnd(range.startContainer, range.startOffset);
    const start = prefix.toString().length;
    return lastSelection = [start, start + range.toString().length];
  }

  function editorPoint(offset) {
    for (const node of composer.childNodes) {
      const length = node.textContent.length;
      if (offset <= length) {
        if (node.nodeType === Node.TEXT_NODE) return [node, offset];
        return [composer, Array.prototype.indexOf.call(composer.childNodes, node) + Number(offset > 0)];
      }
      offset -= length;
    }
    return [composer, composer.childNodes.length];
  }

  function editorRange(start, end) {
    const range = document.createRange();
    range.setStart(...editorPoint(start));
    range.setEnd(...editorPoint(end));
    return range;
  }

  function selectEditor(start, end = start) {
    const range = editorRange(start, end);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    lastSelection = [start, end];
  }

  function replaceEditor(value, start, end) {
    const range = editorRange(start, end);
    range.deleteContents();
    const node = typeof value === 'string' ? document.createTextNode(value) : value;
    const last = node.nodeType === Node.DOCUMENT_FRAGMENT_NODE ? node.lastChild : node;
    range.insertNode(node);
    composer.focus();
    range.setStartAfter(last);
    range.collapse(true);
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    editorOffsets();
  }

  Object.defineProperties(composer, {
    value: {
      get: () => composer.textContent,
      set(value) {
        composer.textContent = value;
        lastSelection = [value.length, value.length];
      }
    },
    selectionStart: { get: () => editorOffsets()[0] },
    selectionEnd: { get: () => editorOffsets()[1] },
    disabled: {
      get: () => !composer.isContentEditable,
      set: disabled => { composer.contentEditable = disabled ? 'false' : 'plaintext-only'; }
    },
    placeholder: { set: value => { composer.dataset.placeholder = value; } }
  });
  composer.setSelectionRange = selectEditor;
  composer.setRangeText = replaceEditor;
  composer.addEventListener('blur', editorOffsets);

  function activeReferences() {
    return isMultiReference() ? references : references.slice(0, 1);
  }

  function referenceChip(position, reference = activeReferences()[position - 1]) {
    const chip = document.createElement('span');
    chip.contentEditable = 'false';
    chip.className = 'ref-chip';
    chip.dataset.position = position;
    if (reference) chip.dataset.reference = reference.id;
    const thumbnail = new Image();
    thumbnail.alt = '';
    chip.append(thumbnail, document.createTextNode(''));
    refreshReferenceChip(chip);
    return chip;
  }

  function presetContent(content) {
    if (!selectedModel()?.edits_image) return content;
    const parts = content.split(/(<image[1-9]\d*>|\bImage [1-9]\d*\b)/gi);
    if (parts.length === 1) return content;
    const fragment = document.createDocumentFragment();
)VGFHTML"
R"VGFHTML(    parts.forEach((part, index) => {
      if (index % 2) fragment.append(referenceChip(Number(part.replace(/\D/g, ''))));
      else if (part) fragment.append(part);
    });
    return fragment;
  }

  function promptForModel(model) {
    if (!model.edits_image) return composer.value;
    const copy = composer.cloneNode(true);
    copy.querySelectorAll('.ref-chip').forEach(chip => {
      const position = chip.dataset.position;
      const reference = model.id === qwenEdit ? '<image' + position + '>' : 'image ' + position;
      chip.replaceWith(reference);
    });
    return copy.textContent;
  }

  function insertReference(range, reference, prefix = '') {
    const position = activeReferences().indexOf(reference) + 1;
    if (composer.value !== range.value || !position) return;
    const chip = referenceChip(position, reference);
    replaceEditor(chip, range.start, range.end);
    if (prefix) chip.before(prefix);
    const next = range.value[range.end];
    const suffix = !next || /[\p{L}\p{N}]/u.test(next) ? ' ' : '';
    if (suffix) chip.after(suffix);
    selectEditor(range.start + prefix.length + chip.textContent.length + suffix.length);
  }

  function refreshReferenceChip(chip) {
    const inputs = activeReferences();
    const reference = chip.dataset.reference
      ? inputs.find(item => item.id === Number(chip.dataset.reference))
      : inputs[Number(chip.dataset.position) - 1];
    if (reference) {
      chip.dataset.reference = reference.id;
      chip.dataset.position = inputs.indexOf(reference) + 1;
    }
    const tag = 'Image ' + chip.dataset.position;
    chip.lastChild.textContent = tag;
    const thumbnail = chip.querySelector('img');
    if (reference && thumbnail.getAttribute('src') !== reference.url) thumbnail.src = reference.url;
    if (!reference) thumbnail.removeAttribute('src');
    chip.toggleAttribute('data-missing', !reference);
    const name = reference?.name.trim() || tag;
    const letters = Array.from(nameSegments.segment(name), entry => entry.segment);
    const shortName = letters.length > 30 ? letters.slice(0, 29).join('') + '…' : name;
    chip.dataset.label = reference ? '@' + shortName : tag;
    chip.title = reference ? '@' + name : 'Add ' + tag;
    chip.setAttribute('aria-label', chip.title);
  }

  function refreshReferenceChips() {
    composer.querySelectorAll('.ref-chip').forEach(refreshReferenceChip);
  }

  function referenceButton(label, action, description = label) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', description);
    if (action) button.addEventListener('click', action);
    return button;
  }

  function clearLastFrame() {
    if (lastFrame) URL.revokeObjectURL(lastFrame.url);
    lastFrame = null;
    const list = $('last-frame-list');
    if (list) list.replaceChildren();
    const label = $('last-frame-label');
    if (label) label.textContent = 'Add image';
  }

  async function setLastFrame(file) {
    if (!selectedModel()?.video_limits?.last_frame || $('controls').disabled) return;
    if (!/\.(png|jpe?g|bmp|gif)$/i.test(file.name) && !/^image\/(png|jpeg|bmp|x-ms-bmp|gif)$/.test(file.type)) {
      status('Choose a PNG, JPEG, BMP or GIF image.', true);
      return;
    }
    if (file.size > 40 * 1024 * 1024) { status(file.name + ' must be at most 40 MB.', true); return; }
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.src = url;
    try { await image.decode(); }
    catch { URL.revokeObjectURL(url); status('Could not read the last-frame image.', true); return; }
    if (image.naturalWidth * image.naturalHeight > 40000000) {
      URL.revokeObjectURL(url);
      status(file.name + ' must be at most 40 megapixels.', true);
      return;
    }
    if (lastFrame) URL.revokeObjectURL(lastFrame.url);
    lastFrame = { file, url, image, width: image.naturalWidth, height: image.naturalHeight };
    renderLastFrame();
  }

  function renderLastFrame() {
    const list = $('last-frame-list');
    const label = $('last-frame-label');
    if (!list || !label) return;
    list.replaceChildren();
    label.textContent = lastFrame ? 'Replace' : 'Add image';
    if (!lastFrame) { updateSendingSize(); return; }
    const card = document.createElement('div');
    card.className = 'ref-card';
    const thumbnail = new Image();
    thumbnail.className = 'input-preview';
    thumbnail.alt = '';
    thumbnail.src = lastFrame.url;
    const info = document.createElement('div');
    const heading = document.createElement('div');
    heading.className = 'ref-heading';
    const name = document.createElement('label');
    name.textContent = 'Last frame';
    heading.append(name);
    const original = document.createElement('small');
    original.className = 'help';
    original.textContent = describeInput(lastFrame.width, lastFrame.height);
    const sending = document.createElement('small');
    sending.className = 'help reference-sending';
    sending.hidden = true;
    const remove = referenceButton('×', () => { clearLastFrame(); renderLastFrame(); }, 'Remove last frame');
    remove.title = 'Remove last frame';
    info.append(heading, remove, original, sending);
    card.append(thumbnail, info);
    list.append(card);
    updateSendingSize();
  }

  function renderReferences() {
    // A merged model switches between generating and editing when the first image is added or the last removed.
    if (selectedModel() && selectedModel().id !== renderedModelId) return updateModel(true);
    const inputs = activeReferences();
    inputSize = inputs[0] || null;
    updateUpscaleOutput();
    setTimeout(updateVideoLength);   // image to video can have a shorter length limit
    const list = $('reference-list');
    list.replaceChildren();
    $('ref-upload-label').textContent = isMultiReference() ? 'Add reference' : inputSize ? 'Replace' : 'Add image';
    const limit = referenceLimit();
    $('input-help').hidden = Boolean(inputSize) && inputs.length <= limit;
    const formats = usesNativeReferences() ? 'PNG or JPEG' : 'PNG, JPEG, BMP or GIF';
    const uploadHint = startsFromImage() ? 'Optional: drop or paste an image to start the video from it. ' + (selectedModel().video_limits?.image_fit || 'It is center-cropped to the video size.')
      : limit > 1 ? 'Drop or paste up to ' + limit + ' references.' : 'Drop or paste an image.';
    $('input-help').textContent = inputs.length > limit
      ? 'Remove references to fit the ' + limit + '-image limit.'
      : uploadHint + ' ' + formats + ', up to 40 MB each.';
    syncInputLimit();
    $('reference-budget-help').hidden = !showsTokens();
    $('reference-budget-help').textContent = workerPreparation()
      ? 'Each 16 × 16 block is one token. FLUX.3 resizes the references itself: one reference to at most 4 megapixels, several to at most 1024 × 1024 pixels each (the size it uses is shown). There is no total limit.'
      : 'Each ' + referencePatch() + ' × ' + referencePatch() + ' block is one token. Auto fits the budget by reducing larger images first. Smaller images keep their size until needed.';
    if (!inputSize) {
      $('source-size').checked = false;
      toggleMatchSize();
    }
    for (const [index, reference] of inputs.entries()) {
      const tag = startsFromImage() ? 'First frame' : 'Image ' + (index + 1);
      const card = document.createElement('div');
      card.className = 'ref-card';
      const preview = referenceButton('', () => openImageView({
        url: reference.url, name: reference.file.name,
        alt: 'Original reference', downloadLabel: 'Download original'
      }), 'Open ' + tag);
      preview.className = 'open-reference';
      preview.setAttribute('aria-haspopup', 'dialog');
      const thumbnail = new Image();
      thumbnail.className = 'input-preview';
      thumbnail.alt = '';
      thumbnail.src = reference.url;
      preview.append(thumbnail);
      const info = document.createElement('div');
      const heading = document.createElement('div');
      heading.className = 'ref-heading';
      const label = document.createElement('label');
      label.textContent = tag;
      const name = document.createElement('input');
      name.id = 'reference-name-' + reference.id;
      label.htmlFor = name.id;
      name.className = 'ref-name';
      name.maxLength = 255;
      name.value = reference.name;
      name.title = reference.name;
      name.addEventListener('input', () => {
        reference.name = name.value;
        name.title = name.value;
        refreshReferenceChips();
      });
      name.addEventListener('keydown', event => {
        if (event.key === 'Enter') event.preventDefault();
      });
      heading.append(label);
      if (isMultiReference() && inputs.length > 1) {
        addReferenceDragHandle(card, heading, index, tag);
      }
      const original = document.createElement('small');
      original.className = 'help';
      original.textContent = describeInput(reference.width, reference.height);
      const sending = document.createElement('small');
      sending.className = 'help reference-sending';
      sending.hidden = !isMultiReference();
      const insert = referenceButton('@', () => {
)VGFHTML"
R"VGFHTML(        const { value, selectionStart: start, selectionEnd: end } = composer;
        hidePicker();
        insertReference({ value, start, end }, reference, start && !/\s/.test(value[start - 1]) ? ' ' : '');
      }, 'Insert ' + tag);
      insert.classList.add('ref-insert');
      insert.hidden = startsFromImage();  // the video prompt has no image mentions
      const remove = referenceButton('×', () => removeReference(index), 'Remove ' + tag);
      remove.title = 'Remove ' + tag;
      const fields = document.createElement('div');
      fields.className = 'ref-fields';
      fields.append(name, insert, remove);
      info.append(heading, fields, original, sending);
      card.append(preview, info);
      list.append(card);
    }
    refreshReferenceChips();
    if (inputSize) updateInputLimits();
    if (selectedModel()) updateCustomSize();
  }

  function moveReference(index, next) {
    if (next === index || next < 0 || next >= references.length) return;
    const [reference] = references.splice(index, 1);
    references.splice(next, 0, reference);
    renderReferences();
  }

  function clearReferenceDrag() {
    draggedReferenceIndex = null;
    const list = $('reference-list');
    list.querySelector('[data-dragging]')?.removeAttribute('data-dragging');
)VGFHTML"
R"VGFHTML(    list.querySelector('[data-drop-position]')?.removeAttribute('data-drop-position');
  }

  function addReferenceDragHandle(card, heading, index, tag) {
    const handle = referenceButton('⠿', null, 'Reorder ' + tag);
    handle.className = 'ref-drag';
    handle.draggable = true;
    handle.title = 'Drag to reorder, or use the Up and Down arrow keys.';
    handle.addEventListener('keydown', event => {
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
      event.preventDefault();
      const next = index + (event.key === 'ArrowUp' ? -1 : 1);
      moveReference(index, next);
      $('reference-list').children[next]?.querySelector('.ref-drag')?.focus();
    });
    handle.addEventListener('dragstart', event => {
      draggedReferenceIndex = index;
      event.dataTransfer.setData('application/x-vigenflow-reference', String(index));
      event.dataTransfer.effectAllowed = 'move';
      card.dataset.dragging = '';
    });
    handle.addEventListener('dragend', clearReferenceDrag);
    card.addEventListener('dragover', event => {
      if (draggedReferenceIndex === null || draggedReferenceIndex === index) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = 'move';
      const bounds = card.getBoundingClientRect();
      $('reference-list').querySelector('[data-drop-position]')?.removeAttribute('data-drop-position');
      card.dataset.dropPosition = event.clientY < bounds.top + bounds.height / 2 ? 'before' : 'after';
    });
    card.addEventListener('dragleave', event => {
      if (!card.contains(event.relatedTarget)) delete card.dataset.dropPosition;
    });
    card.addEventListener('drop', event => {
      const source = draggedReferenceIndex;
      if (source === null || !card.dataset.dropPosition) return;
      event.preventDefault();
      const insertion = index + Number(card.dataset.dropPosition === 'after');
      clearReferenceDrag();
      moveReference(source, insertion - Number(source < insertion));
    });
    heading.append(handle);
  }

  function removeReference(index) {
    const [removed] = references.splice(index, 1);
    URL.revokeObjectURL(removed.url);
    if (!references.length) {
      composer.querySelectorAll('.ref-chip').forEach(chip => {
        if (Number(chip.dataset.reference) === removed.id) delete chip.dataset.reference;
      });
    }
    renderReferences();
  }

  async function addReferences(files) {
    if (!takesImage() || $('controls').disabled) return;
    const limit = referenceLimit();
    const multi = limit > 1;
    if (multi ? references.length + files.length > limit : files.length !== 1) {
      status(multi ? 'Add up to ' + limit + ' references.' : 'Add one image at a time.', true);
      return;
    }
    disableControls(true);
    const loaded = [];
    const hadInput = Boolean(inputSize);
    const pngOrJpeg = usesNativeReferences();
    try {
      for (const file of files) {
        const pattern = pngOrJpeg ? /\.(png|jpe?g)$/i : /\.(png|jpe?g|bmp|gif)$/i;
        const types = pngOrJpeg ? /^image\/(png|jpeg)$/ : /^image\/(png|jpeg|bmp|x-ms-bmp|gif)$/;
        if (!pattern.test(file.name) && !types.test(file.type)) {
          throw new Error(pngOrJpeg ? 'Choose a PNG or JPEG image.' : 'Choose a PNG, JPEG, BMP or GIF image.');
        }
        if (file.size > 40 * 1024 * 1024) throw new Error(file.name + ' must be at most 40 MB.');
        const url = URL.createObjectURL(file);
        const name = file.name.replace(/\.[^.]+$/, '') || file.name;
        const reference = { file, url, name, id: nextReferenceId++ };
        loaded.push(reference);
        const image = new Image();
        image.src = url;
        await image.decode();
        reference.image = image;
        reference.width = image.naturalWidth;
        reference.height = image.naturalHeight;
        if (reference.width * reference.height > 40000000) throw new Error(file.name + ' must be at most 40 megapixels.');
      }
      if (!multi && references.length) {
        loaded[0].id = references[0].id;
        URL.revokeObjectURL(references[0].url);
        references[0] = loaded[0];
      } else {
        references.push(...loaded);
      }
      renderReferences();
      if ((!hadInput || !multi) && !$('source-size').checked && !$('edit-size').hidden) applyDefaultInputSize();
      else if ($('source-size').checked && startsFromImage()) applyMatchedVideoSize();
      status('Ready');
    } catch (error) {
      for (const reference of loaded) URL.revokeObjectURL(reference.url);
      status(error instanceof DOMException ? 'Could not read the reference image.' : error.message, true);
    } finally {
      disableControls(false);
    }
  }

  const inputLimit = $('input-limit');
  const limitOption = value => inputLimit.querySelector('[value="' + value + '"]');
  let preferredInputLimit;

  function videoOutputPixels() {
    const model = selectedModel();
    if (!model?.video) return null;
    try {
      const [width, height] = chosenSize(model).split('x').map(Number);
      if (width > 0 && height > 0) return [width, height];
    } catch (error) { /* a half-typed custom size has no output yet */ }
    return null;
  }

  // Shown once a frame or reference is chosen. Video: 512 and 1024 cap the long edge; the video size and Auto send the output size.
  function syncInputLimit() {
    const video = startsFromImage();
    $('reference-size').hidden = video ? !(inputSize || lastFrame) : !inputSize;
    const outputLabel = $('input-limit-output');
    if (video) {
      const pixels = videoOutputPixels();
      outputLabel.textContent = pixels ? pixels[0] + '×' + pixels[1] : '2048';
      $('sending-tooltip').textContent = selectedModel()?.video_limits?.last_frame
        ? '512 and 1024 limit the long edge. The video size and Auto send each frame at the output size. The first frame is stretched. The last frame is center-cropped.'
        : '512 and 1024 limit the long edge. The video size and Auto send the frame at the output size. The frame is center-cropped.';
    } else {
      outputLabel.textContent = '2048';
      $('sending-tooltip').textContent = 'Edit sizes use 16 px increments. Match input uses the first reference to set the output size.';
    }
  }

  // Long edge of one uploaded frame. 512 and 1024 only shrink. A video's Auto choice does not use this.
  function longEdgeDimensions(reference, limit = inputLimit.querySelector(':checked').value) {
    const longEdge = limit === 'max' ? 2048 : Number(limit);
    return preparedDimensions(reference, Math.min(1, longEdge / Math.max(reference.width, reference.height)), false);
  }

  // The video-size choice and Auto. MiniMax-H3 stretches the first frame; its last frame and LTX are center-cropped.
  function outputFrameDimensions(reference) {
    const pixels = videoOutputPixels();
    if (!pixels) return longEdgeDimensions(reference, '2048');
    const [targetWidth, targetHeight] = pixels;
    const stretch = selectedModel()?.id === 'minimax-h3' && reference !== lastFrame;
    if (stretch) return { reference, width: targetWidth, height: targetHeight, targetWidth, targetHeight };
    const scale = Math.max(targetWidth / reference.width, targetHeight / reference.height);
    return {
      reference,
      width: Math.max(1, Math.round(reference.width * scale)),
      height: Math.max(1, Math.round(reference.height * scale)),
      targetWidth, targetHeight
    };
  }

  function frameSendDimensions(reference, limit = inputLimit.querySelector(':checked').value) {
    if (startsFromImage() && (limit === '2048' || limit === 'max')) return outputFrameDimensions(reference);
    return longEdgeDimensions(reference, limit);
  }

  function preparedDimensions(reference, factor, align) {
    const width = Math.max(1, Math.round(reference.width * factor));
    const height = Math.max(1, Math.round(reference.height * factor));
    const patch = referencePatch();
    const trim = side => align ? Math.max(patch, Math.floor(side / patch) * patch) : side;
    return { reference, width, height, targetWidth: trim(width), targetHeight: trim(height) };
  }

  function referenceTokens({ targetWidth, targetHeight }) {
    const patch = referencePatch();
    return Math.floor(targetWidth / patch) * Math.floor(targetHeight / patch);
  }

  function tokenCount(plan) {
    return plan.reduce((sum, image) => sum + referenceTokens(image), 0);
  }

  // The FLUX.3 worker's own preparation (flux3_reference.hpp): the size it encodes.
  function flux3Prepared(width, height, multi) {
    const maxSide = 2048, grid = 16;
    if (multi) {
      let rw = width, rh = height;
      if (width * height > 1024 * 1024) {
        const scale = Math.sqrt(1024 * 1024 / (width * height));
        rw = Math.trunc(width * scale);
        rh = Math.trunc(height * scale);
      }
      if (Math.max(rw, rh) > maxSide) {
        const s = maxSide / Math.max(rw, rh);
        rw = Math.trunc(rw * s);
        rh = Math.trunc(rh * s);
      }
      return { width: Math.floor(rw / grid) * grid, height: Math.floor(rh / grid) * grid };
    }
    const roundHalfEven = v => {
      const f = Math.floor(v), d = v - f;
      return d > 0.5 || (d === 0.5 && f % 2 !== 0) ? f + 1 : f;
    };
    const ceil16 = v => Math.ceil(v / grid) * grid;
    const limit = 4 * 1024 * 1024;
    let scale = Math.min(1, Math.sqrt(limit / (width * height)), maxSide / Math.max(width, height));
)VGFHTML"
R"VGFHTML(    for (;;) {
      const fw = Math.max(1, roundHalfEven(width * scale));
      const fh = Math.max(1, roundHalfEven(height * scale));
      const cw = Math.min(maxSide, Math.max(64, ceil16(fw)));
      const ch = Math.min(maxSide, Math.max(64, ceil16(fh)));
      if (fw <= cw && fh <= ch && cw * ch <= limit) return { width: cw, height: ch };
      scale *= 0.995;
    }
  }

  // Tokens the model uses for each planned reference.
  // The size the model encodes for each planned reference (null: the size that is sent).
  function modelSizes(plan) {
    if (workerPreparation() !== 'flux3') return plan.map(() => null);
    return plan.map(image => flux3Prepared(image.targetWidth, image.targetHeight, plan.length > 1));
  }

  function modelTokens(plan) {
    return modelSizes(plan).map((size, index) => size ? size.width / 16 * (size.height / 16) : referenceTokens(plan[index]));
  }

  function referencePlan(limit = inputLimit.querySelector(':checked').value) {
    const inputs = activeReferences();
    // A factor upscaler reads the original image: its size sets the output (input x scale).
    if (upscaleFactors(selectedModel())) return inputs.map(reference => preparedDimensions(reference, 1, false));
    const budget = referenceBudget();
    const align = usesNativeReferences() || Boolean(budget) || $('source-size').checked;
    const longEdge = limit === 'max' ? 2048 : Number(limit);
    const full = inputs.map(reference => preparedDimensions(
      reference, Math.min(1, longEdge / Math.max(reference.width, reference.height)), align
    ));
    if (limit !== 'max' || !budget || tokenCount(full) <= budget) return full;
    const planAt = areaLimit => full.map(image => {
      const factor = Math.min(1, Math.sqrt(areaLimit / (image.width * image.height)));
      const dimensions = preparedDimensions({ width: image.width, height: image.height }, factor, align);
      return { ...dimensions, reference: image.reference };
    });
    let lower = 0;
    let upper = Math.max(...full.map(image => image.width * image.height));
    for (let i = 0; i < 24; i++) {
      const midpoint = (lower + upper) / 2;
      if (tokenCount(planAt(midpoint)) <= budget) lower = midpoint;
      else upper = midpoint;
    }
    return planAt(lower);
  }

  function updateInputLimits() {
    (limitOption(preferredInputLimit) || limitOption('max')).checked = true;
    updateSendingSize();
  }

  function updateSendingSize() {
    if (startsFromImage()) {
      syncInputLimit();
      const shown = inputSize || lastFrame;
      $('sending-size').textContent = shown ? 'Sending: ' + frameSendDimensions(shown).targetWidth + ' × ' + frameSendDimensions(shown).targetHeight + ' px' : '';
      const lastLine = document.querySelector('#last-frame-list .reference-sending');
      if (lastLine) {
        const both = Boolean(inputSize && lastFrame);
        lastLine.hidden = !both;
        if (both) {
          const size = frameSendDimensions(lastFrame);
          lastLine.textContent = 'Sending: ' + size.targetWidth + ' × ' + size.targetHeight + ' px';
        }
      }
      return;
    }
    if (!inputSize) return;
    const plan = referencePlan();
    const first = plan[0];
    if (!first) return;
    const budget = referenceBudget();
    const counted = showsTokens();
    const perReference = modelTokens(plan);
    const used = modelSizes(plan);
    // When the worker resizes the reference again, say which size it really encodes.
    const usedLabel = index => {
      const size = used[index], sent = plan[index];
      return size && (size.width !== sent.targetWidth || size.height !== sent.targetHeight)
        ? ' · ' + (selectedModel()?.id.startsWith('flux3') ? 'FLUX.3' : 'model') + ' uses ' + size.width + ' × ' + size.height + ' px'
        : '';
    };
    const label = dimensions => dimensions.targetWidth + ' × ' + dimensions.targetHeight + ' px';
    $('sending-size').textContent = plan.length === 1 ? 'Sending: ' + label(first) + usedLabel(0) : '';
    $('reference-list').querySelectorAll('.reference-sending').forEach((element, index) => {
      if (isMultiReference() && plan[index]) {
        const tokens = counted ? ' · ' + perReference[index].toLocaleString() + ' tokens' : '';
        element.textContent = 'Sending: ' + label(plan[index]) + usedLabel(index) + tokens;
      }
    });
    if ($('source-size').checked && selectedModel()?.edits_image) {
      const { size_limits: limits } = selectedModel();
      const sides = [first.targetWidth, first.targetHeight];
      [$('width').value, $('height').value] = limits?.max_pixels && sides[0] * sides[1] > limits.max_pixels
        ? scaledInput(sides[0] / inputSize.width, limits) : sides;
    }
    const budgetInfo = $('reference-budget');
    budgetInfo.hidden = !counted;
    if (!counted) return;
    if (!budget) {  // the worker resizes; no total limit
      budgetInfo.removeAttribute('data-over-limit');
      budgetInfo.textContent = perReference.reduce((a, b) => a + b, 0).toLocaleString() + ' reference tokens';
      return;
    }
    const tokens = tokenCount(plan);
    budgetInfo.toggleAttribute('data-over-limit', tokens > budget);
    budgetInfo.textContent = tokens.toLocaleString() + ' / ' + budget.toLocaleString() + ' reference tokens' +
      (tokens > budget ? ' · Over budget. Choose Auto or a smaller limit.' : '');
  }

  inputLimit.addEventListener('change', event => {
    preferredInputLimit = event.target.value;
    updateSendingSize();
  });

  async function scaleReference({ reference, width, height, targetWidth, targetHeight }) {
    const native = usesNativeReferences();
    const match = $('source-size').checked;
    if (width === reference.width && height === reference.height &&
        targetWidth === width && targetHeight === height &&
        (native ? /^image\/(png|jpeg)$/.test(reference.file.type) : !match || startsFromImage())) {
      return reference.file;
    }
    const canvas = document.createElement('canvas');
    canvas.width = targetWidth;
    canvas.height = targetHeight;
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    // Match Ideogram's full-frame resize onto its 32-pixel reference grid.
    if (referencePatch() === 32) ctx.drawImage(reference.image, 0, 0, targetWidth, targetHeight);
    else ctx.drawImage(reference.image, Math.ceil((targetWidth - width) / 2), Math.ceil((targetHeight - height) / 2), width, height);
    const jpeg = (native || !match) && reference.file.type === 'image/jpeg';
    const blob = await new Promise(resolve => canvas.toBlob(resolve, jpeg ? 'image/jpeg' : 'image/png', 0.94));
    if (!blob) throw new Error('Could not resize ' + reference.file.name + '.');
    return new File([blob], reference.file.name.replace(/\.[^.]+$/, '') + (jpeg ? '.jpg' : '.png'), { type: blob.type });
  }
  const sendingInfo = $('sending-info');
  const sendingDetails = sendingInfo.parentElement;
  sendingInfo.addEventListener('keydown', event => {
    if (event.key === 'Escape') sendingDetails.dataset.dismissed = '';
  });
  sendingInfo.addEventListener('focus', () => delete sendingDetails.dataset.dismissed);
  sendingInfo.addEventListener('pointerenter', () => delete sendingDetails.dataset.dismissed);
  const referenceView = $('reference-view');

  function openImageView({ url, name, label, details, alt, downloadLabel, prompt = '' }) {
    referenceView.setAttribute('aria-label', label || 'Input image preview');
    $('reference-info').hidden = !label;
    $('reference-title').textContent = label || '';
    $('reference-original').textContent = details || '';
    $('viewer-prompt').hidden = !prompt;
    $('viewer-used-prompt').textContent = prompt;
    const image = $('full-reference');
    image.src = url;
    image.alt = alt;
    const download = $('download-reference');
    download.href = url;
    download.download = name;
    download.textContent = downloadLabel;
    referenceView.showModal();
    $('close-reference').focus();
  }

  function openResultView(event) {
    if (!outputUrl || outputIsVideo || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    if (event.currentTarget === $('output') && $('image-frame').dataset.comparing === 'true') return;
    event.preventDefault();
    openImageView({
      url: outputUrl, name: $('download').download, label: $('result-heading').textContent,
      details: $('result-summary').textContent, alt: $('output').alt, downloadLabel: 'Download PNG',
      prompt: $('output-prompt').textContent
    });
  }
  $('open-image').addEventListener('click', openResultView);
  $('output').addEventListener('click', openResultView);

  $('close-reference').addEventListener('click', () => referenceView.close());
  referenceView.addEventListener('close', () => {
    if (referenceView.open) return;
    $('full-reference').removeAttribute('src');
    $('download-reference').removeAttribute('href');
  });

  const promptKey = 'vigenflow.saved-prompts.v1';
  const editor = $('prompt-editor');
  const presetDialog = $('preset-dialog');
  const promptField = $('prompt');
  const picker = $('prompt-picker');
  let savedPrompts = [];
  let editingCommand = null;
  let autoCommand = false;
  let slashMatch = null;
  let matches = [];
  let activeOption = 0;
  let storageError = '';

  function readPrompts() {
    try {
      const entries = JSON.parse(localStorage.getItem(promptKey) || '[]');
      if (!Array.isArray(entries) || entries.some(item => !item || typeof item.name !== 'string' ||
          typeof item.command !== 'string' || typeof item.content !== 'string')) throw new Error();
      savedPrompts = entries;
      storageError = '';
    } catch {
      storageError = 'Could not read saved prompts.';
    }
  }

  function savePrompts(change) {
    readPrompts();
    if (storageError) {
)VGFHTML"
R"VGFHTML(      $(presetDialog.open ? 'preset-status' : 'library-status').textContent = storageError;
      return false;
    }
    try {
      const updated = change(savedPrompts);
      localStorage.setItem(promptKey, JSON.stringify(updated));
      savedPrompts = updated;
      return true;
    } catch (error) {
      $(presetDialog.open ? 'preset-status' : 'library-status').textContent = error.name === 'QuotaExceededError'
        ? 'Storage is full.' : error.message || 'Could not save.';
      return false;
    }
  }

  function closeEditor() {
    presetDialog.close();
  }

  function editPrompt(item, draft = '') {
    editor.reset();
    editingCommand = item?.command ?? null;
    autoCommand = !item;
    $('template-name').value = item?.name ?? '';
    $('template-command').value = item ? '/' + item.command : '';
    $('template-content').value = item?.content ?? draft;
    $('preset-status').textContent = '';
    $('preset-title').textContent = item ? 'Edit prompt' : 'New prompt';
    presetDialog.showModal();
    $('template-name').focus();
  }

  function renderPrompts() {
    const list = $('prompt-list');
    list.replaceChildren();
    if (!savedPrompts.length) list.textContent = 'No saved prompts.';
    for (const item of savedPrompts) {
      const row = document.createElement('article');
      row.className = 'prompt-row';
      const title = document.createElement('strong');
      title.textContent = item.name + ' ';
      const command = document.createElement('code');
      command.textContent = '/' + item.command;
      const body = document.createElement('p');
      body.textContent = item.content;
      const actions = document.createElement('div');
      actions.className = 'prompt-actions';
      const edit = document.createElement('button');
      const remove = document.createElement('button');
      edit.type = remove.type = 'button';
      edit.textContent = 'Edit';
      remove.textContent = 'Delete';
      edit.addEventListener('click', () => editPrompt(item));
      remove.addEventListener('click', () => {
        if (!confirm('Delete /' + item.command + '?')) return;
        if (!savePrompts(items => items.filter(entry => entry.command !== item.command))) return;
        if (editingCommand === item.command && presetDialog.open) closeEditor();
        renderPrompts();
        $('library-status').textContent = 'Prompt deleted.';
      });
      actions.append(edit, remove);
      row.append(title, command, body, actions);
      list.append(row);
    }
  }

  const commandField = $('template-command');
  commandField.addEventListener('input', () => { autoCommand = false; });
  $('template-name').addEventListener('input', event => {
    if (!autoCommand) return;
    const command = event.target.value.normalize('NFKC').toLowerCase()
      .replace(/[^\p{L}\p{N}\p{M}_-]/gu, '').replace(/^[^\p{L}\p{N}]+/u, '').slice(0, 64)
      .replace(/[\uD800-\uDBFF]$/, '');
    commandField.value = command ? '/' + command : '';
  });

  editor.addEventListener('submit', event => {
    event.preventDefault();
    const name = $('template-name').value.trim();
    const command = $('template-command').value.trim().replace(/^\//, '').normalize('NFKC').toLowerCase();
    const content = $('template-content').value.trim();
    if (!name || !content || command.length > 64 || !/^[\p{L}\p{N}][\p{L}\p{N}\p{M}_-]*$/u.test(command)) {
      $('preset-status').textContent = 'Enter a name, text and a command (letters, numbers, _ or -).';
      return;
    }
    if (!savePrompts(items => {
      if (items.some(item => item.command === command && item.command !== editingCommand)) {
        throw new Error('This slash command already exists.');
      }
      return [...items.filter(item => item.command !== editingCommand), { name, command, content }];
    })) return;
    renderPrompts();
    closeEditor();
    const message = 'Saved /' + command + '.';
    if ($('prompt-library').hidden) status(message);
    else $('library-status').textContent = message;
  });

  $('new-prompt').addEventListener('click', () => editPrompt());
  $('save-preset').addEventListener('click', () => {
    const model = selectedModel();
    editPrompt(null, model?.id === qwenEdit ? promptForModel(model) : promptField.value);
  });
  $('cancel-prompt').addEventListener('click', closeEditor);
  function showWorkspace() {
    const inLibrary = location.hash === '#prompts';
    $('prompt-library').hidden = !inLibrary;
    $('generation-form').hidden = inLibrary;
    $('prompts-link').setAttribute('aria-current', inLibrary ? 'page' : 'false');
    $('studio-link').setAttribute('aria-current', inLibrary ? 'false' : 'page');
    if (inLibrary) {
      readPrompts();
      renderPrompts();
      $('library-status').textContent = storageError;
    }
  }

  function hidePicker() {
    picker.hidden = true;
    slashMatch = null;
    promptField.removeAttribute('aria-activedescendant');
  }

  function selectOption(index) {
    activeOption = (index + matches.length) % matches.length;
    Array.from(picker.children).forEach((option, i) => option.setAttribute('aria-selected', String(i === activeOption)));
    const option = picker.children[activeOption];
    promptField.setAttribute('aria-activedescendant', option.id);
    option.scrollIntoView({ block: 'nearest' });
  }

  function replaceSlash(range, content) {
    if (promptField.value !== range.value) return;
    promptField.setRangeText(presetContent(content), range.start, range.end);
    promptField.focus();
  }

  function insertPrompt(item) {
    const range = slashMatch;
    hidePicker();
    if (!range || promptField.value !== range.value) return;
    if (item.reference) insertReference(range, item.reference);
    else showPromptFields(item, range);
  }

  function updatePicker() {
    const value = promptField.value;
    const caret = promptField.selectionStart;
    const match = value.slice(0, caret).match(/(?:^|\s)([\/@])([\p{L}\p{N}\p{M}_-]*)$/u);
    if (!match || caret !== promptField.selectionEnd) return hidePicker();
    const [, trigger, query] = match;
    const word = query.normalize('NFKC').toLowerCase();
    if (trigger === '@') {
      matches = selectedModel()?.edits_image ? activeReferences().map((reference, index) => ({
        reference, name: reference.name, tag: 'Image ' + (index + 1)
      })).filter(item => (item.tag + ' ' + item.name).toLowerCase().includes(word)) : [];
    } else {
      readPrompts();
      matches = savedPrompts.filter(item => item.command.includes(word) || item.name.toLowerCase().includes(word));
    }
    if (!matches.length) return hidePicker();
    const suffix = value.slice(caret).match(/^[\p{L}\p{N}\p{M}_-]*/u)[0];
    slashMatch = { value, start: caret - query.length - 1, end: caret + suffix.length };
    picker.replaceChildren(...matches.map((item, index) => {
      const option = document.createElement('button');
      option.type = 'button';
      option.id = 'suggestion-' + index;
      option.tabIndex = -1;
      option.setAttribute('role', 'option');
      option.textContent = (item.reference ? item.tag : '/' + item.command) + (item.name ? ' · ' + item.name : '');
      option.addEventListener('mousedown', event => event.preventDefault());
      option.addEventListener('click', () => insertPrompt(item));
      return option;
    }));
    picker.hidden = false;
    selectOption(0);
  }

  promptField.addEventListener('input', updatePicker);
  promptField.addEventListener('click', updatePicker);
  document.addEventListener('pointerdown', event => {
    if (event.target !== promptField && !picker.contains(event.target)) hidePicker();
  });
  promptField.addEventListener('keydown', event => {
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === 'Enter' && (picker.hidden || event.shiftKey)) {
      event.preventDefault();
      replaceEditor('\n', promptField.selectionStart, promptField.selectionEnd);
      hidePicker();
      return;
    }
    if (picker.hidden) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      selectOption(activeOption + (event.key === 'ArrowDown' ? 1 : -1));
    } else if (event.key === 'Enter') {
      event.preventDefault();
      insertPrompt(matches[activeOption]);
    } else if (event.key === 'Escape' || event.key === 'Tab' || event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      hidePicker();
    }
  });

  window.addEventListener('hashchange', showWorkspace);
  showWorkspace();
  const fieldsDialog = $('prompt-fields');
  const fieldsForm = $('prompt-fields-form');
  const fieldPattern = /\{\{\s*([\p{L}_][\p{L}\p{N}_-]*(?:[ \t]+[\p{L}\p{N}_-]+)*)\s*(?:\|\s*(text|textarea)((?::(?:required|(?:label|placeholder|default)="(?:[^"\\]|\\.)*"))*))?\s*\}\}/gu;
  let pendingPrompt;

  function showPromptFields(item, range) {
    const fields = new Map();
    for (const [, name, type, settings = ''] of item.content.matchAll(fieldPattern)) {
      const props = fields.get(name) || {};
      if (type) props.type = type;
      for (const [, key, value] of settings.matchAll(/:(required|label|placeholder|default)(?:="((?:[^"\\]|\\.)*)")?/g)) {
        props[key] = value === undefined ? true : value.replace(/\\(["\\])/g, '$1');
      }
      fields.set(name, props);
    }
    if (!fields.size) return replaceSlash(range, item.content);

    const controls = new Map();
    const rows = [];
    for (const [name, props] of fields) {
      const label = document.createElement('label');
      label.textContent = (props.label || name.replaceAll('_', ' ')) + (props.required ? ' *' : '');
      const field = document.createElement(props.type === 'textarea' ? 'textarea' : 'input');
      field.required = Boolean(props.required);
      field.placeholder = props.placeholder || '';
      field.value = props.default || '';
      field.addEventListener('input', () => field.setCustomValidity(''));
      label.append(field);
      controls.set(name, field);
      rows.push(label);
    }
    $('prompt-fields-title').textContent = item.name;
    $('variable-fields').replaceChildren(...rows);
    pendingPrompt = { item, range, controls };
    fieldsDialog.showModal();
    rows[0].lastElementChild.focus();
  }

  fieldsForm.addEventListener('submit', event => {
    event.preventDefault();
    const { item, range, controls } = pendingPrompt;
    for (const field of controls.values()) {
      if (field.required && !field.value.trim()) {
        field.setCustomValidity('Fill in this field.');
        field.reportValidity();
        return;
      }
    }
    const content = item.content.replace(fieldPattern, (_, name) => controls.get(name).value);
    fieldsDialog.close();
    replaceSlash(range, content);
  });
  $('cancel-fields').addEventListener('click', () => fieldsDialog.close());
  fieldsDialog.addEventListener('close', () => {
    if (fieldsDialog.open) return;
    pendingPrompt = null;
    promptField.focus();
  });

  const dropPanel = $('controls').closest('.settings');
  const dropHint = $('drop-hint');
  const canUpload = () => !$('generation-form').hidden && !$('controls').disabled &&
    !$('input-image').disabled && !document.querySelector('dialog[open]');
  const hasFiles = event => event.dataTransfer.types.includes('Files');
  const hideDrop = () => { dropHint.hidden = true; };

  dropPanel.addEventListener('dragover', event => {
    if (!hasFiles(event) || !canUpload()) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
    dropHint.hidden = false;
  });
  dropPanel.addEventListener('dragleave', event => {
    if (!dropPanel.contains(event.relatedTarget)) hideDrop();
  });
  dropPanel.addEventListener('drop', event => {
    if (!hasFiles(event) || !canUpload()) return;
    event.preventDefault();
    const files = [...event.dataTransfer.files];
    if (!files.length) return;
    if (event.target.closest?.('#last-frame-field') && selectedModel()?.video_limits?.last_frame) setLastFrame(files[0]);
    else addReferences(files);
  });
  document.addEventListener('dragover', event => {
    if (hasFiles(event)) event.preventDefault();
  });
  document.addEventListener('drop', event => {
    if (hasFiles(event)) event.preventDefault();
    hideDrop();
  });
  window.addEventListener('dragend', hideDrop);
  window.addEventListener('blur', hideDrop);

  document.addEventListener('paste', event => {
    if (!canUpload()) return;
    const clipboard = event.clipboardData;
    const files = Array.from(clipboard?.files || []).filter(item => item.type.startsWith('image/'));
    if (!files.length) return;
    event.preventDefault();
    addReferences(files);
  });

  const root = document.documentElement;
  const themeToggle = $('theme-toggle');
  function showTheme() {
    themeToggle.setAttribute('aria-checked', root.dataset.theme === 'light');
  }
  themeToggle.addEventListener('click', () => {
    root.dataset.theme = root.dataset.theme === 'light' ? 'dark' : 'light';
    try { localStorage.setItem('vgf-theme', root.dataset.theme); } catch {}
    showTheme();
  });
  showTheme();
  composer.addEventListener('paste', event => {
    if (event.clipboardData.files.length) return;
    event.preventDefault();
    const text = event.clipboardData.getData('text/plain').replace(/\r\n?/g, '\n');
    replaceEditor(text, composer.selectionStart, composer.selectionEnd);
    updatePicker();
  });
  loadModels();
})();
</script>
</body>
</html>
)VGFHTML";

}  // namespace server
