// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
// Drawings for the demo page. A title gets the first picture whose words it contains, else a box.
// The part before the first comma counts first: it says what the product is.
// For another store, add a picture to PICTURES and its words to WORDS.
{
const BLUE = "#5f82c4", DARK = "#4a5160", GOLD = "#e2b44f", RED = "#dd8468", TEAL = "#5fa39b", GREY = "#c8ccd3", WHITE = "#fff", SKIN = "#f3dfb8";
const box = (x, y, w, h, fill, r = 2) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}"/>`;
const dot = (x, y, r, fill) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
const shape = (d, fill) => `<path d="${d}" fill="${fill}"/>`;
const line = (d, stroke, width = 2) => `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
const tilt = inner => `<g transform="rotate(38 32 32)">${inner}</g>`;
const grid = (nx, ny, draw) => Array.from({length: nx * ny}, (_, i) => draw(i % nx, Math.floor(i / nx))).join("");
const COLORS = {black: DARK, white: "#eef0f3", red: "#cf5f55", green: "#6aa574", yellow: "#ecc94f", orange: "#e08d4a", purple: "#8d77b8", pink: "#dd90ab", silver: "#b4bac4", gray: "#9aa1ad", grey: "#9aa1ad", gold: "#cfa443", wood: "#b98d5c", clear: "#dbe6e8", blue: BLUE};
const color = (title, other) => COLORS[Object.keys(COLORS).find(c => new RegExp(`\\b${c}\\b`).test(title))] ?? other;

const PICTURES = {
  pen: t => tilt(box(28, 6, 8, 32, color(t, BLUE), 3) + box(35, 10, 2.6, 16, DARK, 1) + box(28, 34, 8, 11, DARK, 1) + shape("M28 45h8l-4 11z", GREY)),
  pencil: () => tilt(box(27, 14, 10, 31, GOLD, 0) + box(31, 14, 3, 31, "#eec878", 0) + box(27, 7, 10, 6, RED) + box(27, 12, 10, 3, GREY, 0) + shape("M27 45h10l-5 12z", SKIN) + shape("M30.2 52.5h3.6L32 57z", DARK)),
  marker: () => tilt(box(24, 24, 16, 30, "#efd257", 4) + box(24, 33, 16, 9, WHITE, 0) + box(25.5, 8, 13, 18, "#d7b52f", 3) + box(37, 11, 2.6, 12, "#b7971d", 1)),
  ink: () => box(13, 16, 38, 32, DARK, 5) + box(19, 22, 26, 16, WHITE) + shape("M32 24c3 4 4.6 5.8 4.6 8a4.6 4.6 0 0 1-9.2 0c0-2.2 1.6-4 4.6-8z", BLUE) + box(25, 48, 14, 5, "#343a46", 1),
  pad: () => box(15, 9, 34, 46, "#eceef1", 3) + box(15, 9, 34, 9, RED, 3) + line("M21 27h22M21 34h22M21 41h15", "#b4bac4"),
  notebook: () => box(15, 8, 35, 48, TEAL, 4) + box(15, 8, 8, 48, "#47867f", 3) + box(28, 17, 16, 9, WHITE) + line("M44 8v48", "#47867f"),
  binder: t => box(12, 9, 40, 46, color(t, BLUE), 3) + box(12, 9, 11, 46, "#0003", 3) + dot(17.5, 45, 3, WHITE) + box(14.5, 15, 6, 14, WHITE, 1) + box(29, 17, 17, 10, "#fff6", 1),
  folder: () => shape("M8 17a3 3 0 0 1 3-3h13l5 6h24a3 3 0 0 1 3 3v26a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3z", "#cf9f3a") + box(15, 18, 34, 24, WHITE, 1) + shape("M8 28h48v21a3 3 0 0 1-3 3H11a3 3 0 0 1-3-3z", GOLD),
  tape: t => dot(32, 31, 22, color(t, GOLD)) + dot(32, 31, 15, SKIN) + dot(32, 31, 10, "var(--tile)") + box(32, 48, 23, 5, color(t, GOLD), 0),
  calculator: () => box(15, 7, 34, 50, DARK, 6) + box(20, 12, 24, 11, "#c5dfcf") + grid(3, 3, (x, y) => box(20 + x * 8.7, 28 + y * 8.5, 6.5, 5.5, x === 2 ? RED : GREY, 1.5)),
  label: () => shape("M9 30 29 10h22a3 3 0 0 1 3 3v22L34 55a4 4 0 0 1-5.6 0L9 35.6a4 4 0 0 1 0-5.6z", RED) + dot(45, 19, 3.6, "var(--tile)") + line("M23 34l9 9M29 28l9 9", WHITE, 2.6),
  phone: () => box(11, 27, 42, 26, DARK, 6) + shape("M8 22c0-7 10-12 24-12s24 5 24 12v5H44v-5H20v5H8z", "#69717f") + grid(3, 2, (x, y) => dot(24 + x * 8, 36 + y * 8, 2.3, WHITE)),
  printer: () => box(18, 9, 28, 18, "#e4e7ec") + box(9, 23, 46, 22, DARK, 5) + box(17, 36, 30, 19, "#eceef1") + line("M22 43h20M22 48h13", "#b4bac4") + dot(48, 30, 2, "#8fd0a5"),
  machine: () => box(20, 8, 24, 20, "#e4e7ec") + line("M25 14h14M25 19h9", "#b4bac4") + box(8, 24, 48, 22, "#69717f", 7) + box(14, 29, 36, 4, "#343a46") + dot(48, 39, 2, "#8fd0a5") + box(13, 46, 8, 4, DARK, 1) + box(43, 46, 8, 4, DARK, 1),
  strap: () => line("M22 10c-8 14-6 24 10 30 16-6 18-16 10-30", TEAL, 5) + box(28, 38, 8, 6, GREY, 1) + line("M32 44v4", DARK, 3) + box(26, 47, 12, 9, DARK, 3),
  bag: () => box(7, 19, 50, 30, RED, 9) + line("M14 27h36", WHITE, 2.4) + box(44, 25, 4, 10, DARK),
  paper: () => box(20, 8, 30, 40, "#d9dde3") + box(14, 14, 30, 42, "#eceef1") + line("M20 24h18M20 31h18M20 38h12", "#b4bac4"),
  board: () => box(7, 12, 50, 34, "#b4bac4", 3) + box(10, 15, 44, 28, "#f5f6f8") + line("M17 32c5-10 9 6 14-3s8-4 12-6", BLUE, 2.6) + box(24, 46, 16, 4, DARK, 1),
  envelope: () => box(8, 16, 48, 33, SKIN, 3) + line("M9 19l23 17 23-17", "#cfa964", 2.4),
  desk: () => box(12, 8, 40, 5, DARK, 1) + box(12, 8, 4, 48, DARK, 1) + box(48, 8, 4, 48, DARK, 1) + box(12, 24, 40, 4, DARK, 1) + box(12, 41, 40, 4, DARK, 1) + box(20, 15, 6, 9, BLUE, 1) + box(27, 13, 5, 11, RED, 1) + box(34, 32, 10, 9, GOLD, 1),
  spool: t => box(12, 10, 7, 44, "#8a919d", 3) + box(45, 10, 7, 44, "#8a919d", 3) + box(19, 15, 26, 34, color(t, TEAL), 1) + line("M24 16v32M29 16v32M34 16v32M39 16v32", "#0002", 1.5) + line("M45 44c8 2 9 8 6 13", color(t, TEAL), 2.4),
  thermometer: () => box(12, 9, 40, 46, "#e4e7ec", 7) + box(17, 14, 30, 19, "#c5dfcf", 3) + line("M23 19v9M30 19h6v9h-6z", DARK, 2.4) + dot(41, 20, 1.6, DARK) + line("M20 42h16", "#b4bac4", 3) + dot(43, 43, 3, RED),
  glue: () => tilt(shape("M29 6h6l2 12H27z", RED) + box(23, 18, 18, 36, GOLD, 4) + box(23, 28, 18, 12, WHITE, 0) + line("M27 34h10", DARK, 2.4)),
  drill: () => tilt(box(28, 40, 8, 16, "#8a919d", 1) + shape("M28 12l4-7 4 7v28h-8z", GREY) + line("M28.5 18l7-5M28.5 26l7-5M28.5 34l7-5M29.5 40l6-4", "#8a919d", 2.2)),
  screw: () => tilt(box(22, 8, 20, 8, "#8a919d", 3) + shape("M28 16h8v28l-4 10-4-10z", GREY) + line("M26 23l12-3M26 30l12-3M26 37l12-3M27 44l10-3", "#8a919d", 2.2)),
  hose: t => line("M10 46c0-34 20-34 22-14s22 18 22-14", color(t, TEAL), 8) + box(4, 44, 12, 9, GOLD) + box(48, 10, 12, 9, GOLD),
  wire: () => line("M32 40c0 14-20 14-20 2s14-10 14-20", DARK, 4) + box(24, 22, 16, 18, RED, 4) + box(27, 12, 3.6, 11, GREY, 1) + box(33.5, 12, 3.6, 11, GREY, 1),
  flask: () => shape("M27 9h10v15l13 25a5 5 0 0 1-4.5 7h-27a5 5 0 0 1-4.5-7l13-25z", "#cfe0e4") + shape("M20 41h24l5 9a4 4 0 0 1-3.5 6h-27a4 4 0 0 1-3.5-6z", TEAL) + box(24, 7, 16, 4, "#a9c0c6"),
  bottle: () => box(26, 7, 12, 9, DARK) + shape("M25 16h14c0 6 6 7 6 13v24a4 4 0 0 1-4 4H23a4 4 0 0 1-4-4V29c0-6 6-7 6-13z", BLUE) + box(19, 33, 26, 14, WHITE, 0) + line("M24 38h16M24 42h9", "#b4bac4"),
  gauge: () => dot(32, 32, 24, "#8a919d") + dot(32, 32, 19, "#f5f6f8") + line("M19 36a13 13 0 0 1 26 0", "#b4bac4", 3) + line("M32 36l8-10", RED, 3) + dot(32, 36, 3, DARK),
  stapler: () => shape("M8 47h48v6H8z", "#8a919d") + shape("M10 30C24 18 42 16 55 22a4 4 0 0 1 1 7l-3 3-40 8a4 4 0 0 1-5-4z", RED) + shape("M46 34l8-2v15h-8z", DARK) + line("M12 43l30-6", GREY, 3),
  clip: () => line("M40 20v24a9 9 0 0 1-18 0V17a6.5 6.5 0 0 1 13 0v26a3 3 0 0 1-6 0V22", "#7f8896", 3.4),
  eraser: () => `<g transform="rotate(-24 32 32)">${box(10, 22, 44, 21, "#eceef1", 5)}${box(24, 22, 30, 21, BLUE, 4)}</g>`,
  jar: () => box(18, 8, 28, 9, GOLD, 3) + box(14, 16, 36, 40, "#cfe0e4", 7) + shape("M14 32h36v17a7 7 0 0 1-7 7H21a7 7 0 0 1-7-7z", "#b0647c") + box(20, 36, 24, 12, WHITE),
  tweezers: () => tilt(line("M32 8C22 24 24 40 31 55M32 8c10 16 8 32 1 47", "#8a919d", 4) + dot(32, 9, 3.4, DARK)),
  hook: () => box(22, 7, 20, 20, "#8a919d", 3) + dot(32, 13, 2, WHITE) + line("M32 24v14a9 9 0 0 1-18 0v-3", DARK, 5),
  box: () => shape("M32 8 54 19 32 30 10 19z", "#e0be86") + shape("M10 19 32 30v26L10 45z", "#c99f5e") + shape("M54 19 32 30v26l22-11z", "#b88c4b"),
};
const WORDS = [
  ["spool", /filament|spool/], ["hook", /\bhooks?\b(?! (&|and) loop)|\bpeg/], ["bag", /pen(cil)? case|pouch|\bbags?\b/], ["marker", /highlighter|marker|sharpie/], ["eraser", /eraser/], ["stapler", /stapler|staples?\b/], ["clip", /\bclips?\b/], ["pencil", /pencil|lead refill|crayon/],
  ["calculator", /calculator/], ["notebook", /notebook|journal|planner|calendar/], ["ink", /\bink cart|toner|cartridge|drum unit/], ["screw", /screw|\bbolts?\b|\bnuts?\b|washer|\bnails?\b/], ["drill", /\bdrill|\bbits?\b|\bend mill/],
  ["thermometer", /thermometer|humidity|hygrometer/], ["glue", /glue|epoxy|adhesive\b(?! (tape|label))|sealant|cement/], ["gauge", /pressure gauge|vacuum gauge|\bmeter\b|caliper|multimeter/],
  ["pen", /\bpens?\b|ink refill|gel ink|fountain|\brefill\b|\bink\b/], ["binder", /binder/], ["folder", /folder|filing|file /], ["label", /label|\btabs?\b|tags?\b|sticker/], ["tape", /\btape\b/],
  ["strap", /lanyard|badge|strap/], ["phone", /phone|handset/], ["tweezers", /tweezer|forceps|hemostat/], ["jar", /\bjars?\b|yeast|brew(?!.*tubing)|wine|acid blend|enzyme/], ["flask", /flask|hydrometer|beaker|test tube|graduated|pipette|borosilicate/], ["bottle", /bottle|\bfluid\b|\bgallon\b|cleaner/],
  ["hose", /\bhose|tubing|\btube\b|\bpipe\b|fitting|valve/], ["wire", /\bwires?\b|cable|connector|terminal|\bswitch\b|heat shrink|\bplug\b/], ["printer", /printer|scanner/], ["machine", /shredder|laminat/],
  ["pad", /\bpads?\b|notes?\b/], ["envelope", /envelope|mail/], ["board", /board|easel/], ["desk", /desk|chair|shel[fv]|stand|drawer|organizer|cabinet/],
  ["paper", /paper|cards?\b|certificate|sheets?/],
];

window.picture = title => {
  const t = title.toLowerCase(), named = text => WORDS.find(([, words]) => words.test(text));
  const [name] = named(t.split(",")[0]) ?? named(t) ?? ["box"];
  return `<svg viewBox="0 0 64 64" aria-hidden="true">${PICTURES[name](t)}</svg>`;
};
}
