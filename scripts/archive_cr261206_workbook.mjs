// Render the static research tables prepared by archive_cr261206.py.
// Run a copy next to the bundled node_modules junction and pass the staging folder.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

assert.equal(process.argv.length, 3, "Pass the archive staging folder");
const folder = path.resolve(process.argv[2]);
const preview = path.join(folder, ".preview");
await fs.mkdir(preview, { recursive: true });
const model = JSON.parse((await fs.readFile(path.join(folder, "workbook_input.json"), "utf8")).replace(/^\uFEFF/, ""));
const sheets = model.sheets;
assert.ok(Array.isArray(sheets) && sheets.length > 0);
assert.equal(new Set(sheets.map(s => s.name.toLowerCase())).size, sheets.length);
const toolsPath = process.env.AEV_SHEET_TOOLS || path.join(os.homedir(), ".codex", "plugins", "cache",
  "openai-primary-runtime", "spreadsheets", "26.1205.10035", "skills", "spreadsheets", "container_tools");
const py = process.env.AEV_SHEET_PYTHON || path.resolve(path.dirname(process.execPath), "../../python/python.exe");
const target = path.join(folder, "paper_tables.xlsx");
const font = "Microsoft YaHei";
const book = Workbook.create();
const roles = ["--font", font, "--middle"];
const titles = [];
const report = { sheets: [], checks: {}, staticResults: true };
const errorCodes = "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!";
const failValue = new RegExp("^(?:" + errorCodes + "|#{4,})$");
function col(n) {
  let out = "";
  while (n > 0) {
    n -= 1;
    out = String.fromCharCode(65 + n % 26) + out;
    n = Math.floor(n / 26);
  }
  return out;
}
function textWidth(value) {
  return [...String(value)].reduce((a,c) => a + (c.charCodeAt(0) > 255 ? 15 : 8.5), 0);
}
function valid(value) {
  if (value === null || typeof value === "boolean" || Number.isFinite(value)) return true;
  return typeof value === "string" && !value.startsWith("=") && !failValue.test(value);
}
for (const spec of sheets) {
  const { name, title, subtitle = "", headers, rows, formats = [], widths = [] } = spec;
  const n = headers.length, m = rows.length;
  assert.ok(n > 0 && m > 0 && name && title, "Missing data in " + name);
  assert.ok([title, subtitle, ...headers].every(valid));
  assert.ok(rows.every(row => row.length === n && row.every(valid)), "Invalid data in " + name);
  const sheet = book.worksheets.add(name);
  sheet.showGridLines = false;
  const all = sheet.getRangeByIndexes(1, 0, m + 4, n);
  all.format.verticalAlignment = "center";
  all.format.font = { name: font, size: 10, color: "#243247" };
  all.format.rowHeight = 14;
  const actualWidths = headers.map((label, i) => {
    const strings = rows.map(row => row[i]).filter(x => typeof x === "string");
    const numeric = rows.some(row => typeof row[i] === "number");
    const px = Math.ceil(Math.max(widths[i] || 0, textWidth(label) + 26, numeric ? 96 : 85,
      ...strings.map(x => textWidth(x) + 18)));
    sheet.getRangeByIndexes(1, i, 1, 1).format.columnWidthPx = px;
    return px;
  });
  const available = actualWidths.reduce((a,b) => a + b, 0);
  const needed = Math.max(textWidth(title) * 1.4, textWidth(subtitle)) + 24;
  if (available < needed) {
    for (let i=0; i<n; i++) {
      actualWidths[i] += Math.ceil((needed - available) / n);
      sheet.getRangeByIndexes(1, i, 1, 1).format.columnWidthPx = actualWidths[i];
    }
  }
  const heading = sheet.getRange("A2");
  heading.values = [[title]];
  heading.format.font = { name: font, size: 14, bold: true, color: "#17344B" };
  heading.format.horizontalAlignment = "left";
  heading.format.rowHeight = 23;
  sheet.getRangeByIndexes(1,0,1,n).format.borders = { bottom: { style: "thin", color: "#A8B8C2" } };
  const note = sheet.getRange("A3");
  note.values = [[subtitle]];
  note.format.font = { name: font, size: 10, italic: true, color: "#466276" };
  note.format.horizontalAlignment = "left";
  const band = sheet.getRangeByIndexes(4,0,1,n);
  band.values = [headers];
  band.format.fill = "#244C69";
  band.format.font = { name: font, size: 10, bold: true, color: "#FFFFFF" };
  band.format.horizontalAlignment = "center";
  band.format.borders = { insideVertical: { style: "thin", color: "#FFFFFF" } };
  const body = sheet.getRangeByIndexes(5,0,m,n);
  body.values = rows;
  for (let i=0; i<m; i++) {
    const line = sheet.getRangeByIndexes(i+5,0,1,n);
    if (i % 2 === 0) line.format.fill = "#F2F6F8";
    if (i && rows[i][0] !== rows[i-1][0] && m >= 12) {
      line.format.borders = { top: { style: "thin", color: "#B6CED9" } };
    }
  }
  for (let i=0; i<n; i++) {
    const column = sheet.getRangeByIndexes(5,i,m,1);
    column.format.horizontalAlignment = rows.some(row => typeof row[i] === "number") ? "right" : "left";
    if (formats[i]) column.setNumberFormat(formats[i]);
  }
  body.format.rowHeight = 14;
  band.format.rowHeight = 14;
  const long = m > 12 || actualWidths.reduce((a,b) => a+b,0) > 1150;
  if (long) {
    sheet.freezePanes.freezeRows(5);
    sheet.freezePanes.freezeColumns(Math.min(n-1, m>12 ? 2 : 1));
  }
  const last = col(n);
  roles.push("--print-output", name);
  titles.push("--title", name + "!A2:" + last + "2");
  report.sheets.push({ name, records:m, fields:n, frozen:long, widths:actualWidths });
}
book.recalculate();
const scan = await book.inspect({ kind:"match", searchTerm:errorCodes, options:{useRegex:true, maxResults:50} });
await fs.writeFile(path.join(preview,"scan.ndjson"),scan.ndjson || "");
const xlsx = await SpreadsheetFile.exportXlsx(book);
await xlsx.save(target);
try {
  await fs.rename(target + ".inspect.ndjson", path.join(preview,"export.inspect.ndjson"));
} catch (err) { if (err.code !== "ENOENT") throw err; }
function check(name, ...extra) {
  // The formatter tries to copy Unix mode bits onto its own temporary file.
  // Windows temp files already inherit the directory ACL and have no fchmod.
  const compat = process.platform === "win32" && name === "set_default_font" ? [
    "-c", "import os,runpy,sys; sys.argv.pop(0); sys.path.insert(0,os.path.dirname(sys.argv[0])); os.fchmod=getattr(os,'fchmod',lambda fd,mode:None); runpy.run_path(sys.argv[0],run_name='__main__')"
  ] : [];
  const out = execFileSync(py, ["-B", "-X", "utf8", ...compat, path.join(toolsPath, name + ".py"), target, ...extra],
    { windowsHide:true, encoding:"utf8", maxBuffer:1024*1024 });
  report.checks[name] = out.trim();
}
check("set_default_font", ...roles);
check("check_style", ...roles, ...titles);
check("check_formulas");
check("check_worksheet_order");
const saved = await SpreadsheetFile.importXlsx(await FileBlob.load(target));
const verified = await saved.inspect({ kind:"sheet", include:"id,name", maxChars:5000 });
await fs.writeFile(path.join(preview,"sheets.ndjson"),verified.ndjson || "");
for (const [index,spec] of sheets.entries()) {
  const { name, title, subtitle="", headers, rows } = spec;
  const sheet = saved.worksheets.getItem(name);
  const count = rows.length, n = headers.length;
  const values = sheet.getRangeByIndexes(4,0,count+1,n).values;
  assert.equal(sheet.getRange("A2").values[0][0], title);
  assert.equal(sheet.getRange("A3").values[0][0] || "", subtitle);
  assert.deepEqual(values[0], headers);
  assert.equal(values.length, count + 1);
  const formulas = sheet.getRangeByIndexes(4,0,count+1,n).formulas;
  assert.ok(formulas.flat().every(x => !x), "Unexpected formula in " + name);
  let checked = 0;
  for (let r=0;r<count;r++) for(let c=0;c<n;c++) {
    const original=rows[r][c], actual=values[r+1][c];
    const cell = name + "!" + col(c+1) + (r+6);
    if (typeof original === "number") {
      assert.ok(typeof actual === "number" && Math.abs(original - actual) <= Math.max(1,Math.abs(original))*1e-13,cell);
    } else if (original === "" || original === null) {
      assert.ok(actual === "" || actual == null,cell);
    } else assert.equal(actual,original,cell);
    checked++;
  }
  report.sheets[index].verifiedCells = checked;
  const range = "A1:" + col(n) + Math.min(5+count,20);
  const image = await saved.render({ sheetName:name, range, scale:1, format:"png" });
  const png = Buffer.from(await image.arrayBuffer());
  assert.equal(png.toString("ascii",1,4),"PNG");
  await fs.writeFile(path.join(preview, String(index+1).padStart(2,"0")+".png"),png);
}
await fs.writeFile(path.join(preview,"workbook_check.json"), JSON.stringify(report,null,2));
console.log(JSON.stringify(report.sheets.map(({name, verifiedCells}) => ({name, verifiedCells}))));
