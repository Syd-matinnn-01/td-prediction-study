#!/usr/bin/env node
/*
 * td-analyze.js  -  Technical Debt experiment script
 *
 * What it does, for every JavaScript file in a project:
 *   1. complexity   : ESLint "complexity" rule (functions above the limit)
 *   2. duplication  : jscpd (copy-pasted lines)
 *   3. bug fixes    : git commits whose message contains the word "fix"
 * Then it combines 1 and 2 into one Technical Debt Score (0-100),
 * and checks whether high-score files really had more bug-fix commits
 * (Spearman rank correlation).
 *
 * How to run (from your td-project folder):
 *   node td-analyze.js <repoFolder> <sourceSubfolder>
 * Example:
 *   node td-analyze.js express lib
 *
 * Results are printed on screen and saved in the "results" folder as CSV.
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { execSync, execFileSync } = require('child_process');

// ------------------------------------------------------------------
// Settings you can change (changing weights = your research choice)
// ------------------------------------------------------------------
const COMPLEXITY_LIMIT = 5;      // a function above this is counted as "complex"
const WEIGHT_COMPLEXITY = 0.6;   // how much complexity matters in the score
const WEIGHT_DUPLICATION = 0.4;  // how much duplicate code matters in the score
const BUGFIX_KEYWORD = 'fix';    // commit messages containing this word = bug-fix
const ESLINT_VERSION = '10.16.0';
const JSCPD_VERSION = '5.4.3';
const SKIP_DIRS = new Set(['node_modules', '.git', 'dist', 'build', 'coverage', 'test', 'tests', '__tests__']);

const toPosix = (p) => p.replace(/\\/g, '/');

// ------------------------------------------------------------------
// 1. Find the JavaScript files
// ------------------------------------------------------------------
function listFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (!SKIP_DIRS.has(entry.name)) out.push(...listFiles(full));
    } else if (/\.(js|mjs|cjs)$/.test(entry.name) && !/(\.min|\.test|\.spec)\.(js|mjs|cjs)$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

function countLoc(file) {
  return fs.readFileSync(file, 'utf8').split(/\r?\n/).filter((l) => l.trim() !== '').length;
}

// ------------------------------------------------------------------
// 2. Complexity (ESLint)
// ------------------------------------------------------------------
const ESLINT_CONFIG_TEXT = `module.exports = [
  { files: ["**/*.js", "**/*.mjs"], languageOptions: { ecmaVersion: "latest", sourceType: "module" }, rules: { complexity: ["warn", ${COMPLEXITY_LIMIT}] } },
  { files: ["**/*.cjs"], languageOptions: { ecmaVersion: "latest", sourceType: "commonjs" }, rules: { complexity: ["warn", ${COMPLEXITY_LIMIT}] } }
];
`;

function parseEslint(jsonText) {
  const start = jsonText.indexOf('[');
  const data = JSON.parse(jsonText.slice(start));
  const result = new Map();
  for (const f of data) {
    let complexFunctions = 0, complexityExcess = 0, maxComplexity = 0, parseError = false;
    for (const m of f.messages) {
      if (m.fatal) { parseError = true; continue; }
      if (m.ruleId === 'complexity') {
        const hit = /complexity of (\d+)/.exec(m.message);
        if (hit) {
          const c = Number(hit[1]);
          complexFunctions += 1;
          complexityExcess += c - COMPLEXITY_LIMIT;
          maxComplexity = Math.max(maxComplexity, c);
        }
      }
    }
    result.set(path.resolve(f.filePath), { complexFunctions, complexityExcess, maxComplexity, parseError });
  }
  return result;
}

function runEslint(srcAbs) {
  const cfg = path.join(process.cwd(), 'td-eslint.config.js');
  if (!fs.existsSync(cfg)) fs.writeFileSync(cfg, ESLINT_CONFIG_TEXT);
  const cmd = `npx --yes eslint@${ESLINT_VERSION} -c "${cfg}" -f json "${srcAbs}"`;
  let out;
  try {
    out = execSync(cmd, { cwd: process.cwd(), encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'] });
  } catch (e) {
    out = e.stdout; // ESLint exits with an error code when it finds errors; output is still valid
    if (!out) throw e;
  }
  return parseEslint(out);
}

// ------------------------------------------------------------------
// 3. Duplication (jscpd)
// ------------------------------------------------------------------
function matchFile(name, files) {
  const n = toPosix(name).replace(/^\.\//, '');
  let best = null;
  for (const f of files) {
    const fp = toPosix(f);
    if (fp === n || fp.endsWith('/' + n)) {
      if (!best || fp.length > best.length) best = fp;
    }
  }
  return best ? files.find((f) => toPosix(f) === best) : null;
}

function parseJscpd(report, files) {
  const dup = new Map(files.map((f) => [f, 0]));
  for (const d of report.duplicates || []) {
    // If both copies are inside the same file, count the lines once (same as jscpd's own number).
    const matches = [d.firstFile, d.secondFile]
      .filter(Boolean)
      .map((side) => ({ side, match: matchFile(side.name, files) }))
      .filter((m) => m.match);
    const seen = new Set();
    for (const { side, match } of matches) {
      if (seen.has(match)) continue;
      seen.add(match);
      const lines = typeof d.lines === 'number' ? d.lines : side.end - side.start + 1;
      dup.set(match, dup.get(match) + lines);
    }
  }
  return dup;
}

function runJscpd(srcAbs, files) {
  const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jscpd-'));
  const cmd = `npx --yes jscpd@${JSCPD_VERSION} "${srcAbs}" --reporters json --output "${outDir}" --ignore "**/node_modules/**" --silent`;
  execSync(cmd, { cwd: process.cwd(), encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'] });
  const reportPath = path.join(outDir, 'jscpd-report.json');
  if (!fs.existsSync(reportPath)) {
    throw new Error('jscpd did not create its report file. Send a screenshot of this error to your helper.');
  }
  return parseJscpd(JSON.parse(fs.readFileSync(reportPath, 'utf8')), files);
}

// ------------------------------------------------------------------
// 4. Bug-fix commits (git)
// ------------------------------------------------------------------
function gitBugFixes(repoAbs, srcAbs) {
  const rel = toPosix(path.relative(repoAbs, srcAbs)) || '.';
  const out = execFileSync(
    'git',
    ['-C', repoAbs, 'log', '-i', `--grep=${BUGFIX_KEYWORD}`, '--name-only', '--pretty=format:', '--', rel],
    { encoding: 'utf8', maxBuffer: 1 << 28 }
  );
  const counts = new Map();
  for (const line of out.split(/\r?\n/)) {
    const name = line.trim();
    if (name) counts.set(name, (counts.get(name) || 0) + 1);
  }
  return counts;
}

// ------------------------------------------------------------------
// 5. Score and statistics
// ------------------------------------------------------------------
function minMax(values) {
  const min = Math.min(...values), max = Math.max(...values);
  return values.map((v) => (max === min ? 0 : (v - min) / (max - min)));
}

// Adds densityComplexity, densityDuplication and score (0-100) to each row.
function addScores(rows) {
  for (const r of rows) {
    r.densityComplexity = (r.complexityExcess / r.loc) * 100;
    r.densityDuplication = (r.dupLines / r.loc) * 100;
  }
  const c = minMax(rows.map((r) => r.densityComplexity));
  const d = minMax(rows.map((r) => r.densityDuplication));
  rows.forEach((r, i) => {
    r.score = Math.round(100 * (WEIGHT_COMPLEXITY * c[i] + WEIGHT_DUPLICATION * d[i]) * 10) / 10;
    r.bugFixPer100Loc = Math.round((r.bugFixes / r.loc) * 100 * 100) / 100;
  });
  return rows;
}

function ranks(values) {
  const idx = values.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const out = new Array(values.length);
  let i = 0;
  while (i < idx.length) {
    let j = i;
    while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) out[idx[k][1]] = avg;
    i = j + 1;
  }
  return out;
}

function pearson(x, y) {
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    num += (x[i] - mx) * (y[i] - my);
    dx += (x[i] - mx) ** 2;
    dy += (y[i] - my) ** 2;
  }
  return dx === 0 || dy === 0 ? NaN : num / Math.sqrt(dx * dy);
}

function spearman(x, y) {
  if (x.length < 3) return NaN;
  return pearson(ranks(x), ranks(y));
}

const fmt = (v) => (Number.isNaN(v) ? 'n/a' : v.toFixed(2));

// ------------------------------------------------------------------
// Main
// ------------------------------------------------------------------
function main() {
  const [repoArg, srcArg] = process.argv.slice(2);
  if (!repoArg || !srcArg) {
    console.log('Usage: node td-analyze.js <repoFolder> <sourceSubfolder>\nExample: node td-analyze.js express lib');
    process.exit(1);
  }
  const repoAbs = path.resolve(repoArg);
  const srcAbs = path.resolve(repoArg, srcArg);
  if (!fs.existsSync(srcAbs)) {
    console.log(`Folder not found: ${srcAbs}`);
    process.exit(1);
  }

  const files = listFiles(srcAbs);
  console.log(`Found ${files.length} JavaScript files in ${srcAbs}`);
  if (files.length === 0) process.exit(1);

  console.log('Step 1/3: measuring complexity with ESLint ...');
  const eslint = runEslint(srcAbs);
  console.log('Step 2/3: measuring duplicate code with jscpd ...');
  const dup = runJscpd(srcAbs, files);
  console.log('Step 3/3: counting bug-fix commits with git ...');
  const fixes = gitBugFixes(repoAbs, srcAbs);

  let parseFailures = 0;
  const rows = files.map((f) => {
    const e = eslint.get(path.resolve(f)) || { complexFunctions: 0, complexityExcess: 0, maxComplexity: 0, parseError: false };
    if (e.parseError) parseFailures++;
    const rel = toPosix(path.relative(repoAbs, f));
    return {
      file: toPosix(path.relative(srcAbs, f)),
      loc: countLoc(f),
      complexFunctions: e.complexFunctions,
      complexityExcess: e.complexityExcess,
      maxComplexity: e.maxComplexity,
      dupLines: dup.get(f) || 0,
      bugFixes: fixes.get(rel) || 0,
      parseError: e.parseError
    };
  });
  addScores(rows);
  rows.sort((a, b) => b.score - a.score);

  console.log('\nResults (highest debt score first):');
  console.table(rows.map((r) => ({
    file: r.file, loc: r.loc, complexFns: r.complexFunctions, maxCx: r.maxComplexity,
    dupLines: r.dupLines, score: r.score, bugFixes: r.bugFixes
  })));

  const score = rows.map((r) => r.score);
  const bug = rows.map((r) => r.bugFixes);
  const bugDensity = rows.map((r) => r.bugFixPer100Loc);
  const loc = rows.map((r) => r.loc);
  console.log('Spearman correlation (-1 to +1; closer to +1 = more debt goes with more bug-fix commits):');
  console.log(`  score vs bug-fix commits            : ${fmt(spearman(score, bug))}`);
  console.log(`  score vs bug-fix commits per 100 loc: ${fmt(spearman(score, bugDensity))}`);
  console.log(`  file size vs bug-fix commits        : ${fmt(spearman(loc, bug))}   (shows how much plain file size explains)`);
  if (parseFailures) console.log(`\nWarning: ESLint could not parse ${parseFailures} file(s); their complexity was counted as 0.`);
  if (rows.length < 30) console.log(`\nNote: only ${rows.length} files. Treat this as a first look, not a result.`);

  const outDir = path.join(process.cwd(), 'results');
  fs.mkdirSync(outDir, { recursive: true });
  const name = `${path.basename(repoAbs)}_${path.basename(srcAbs)}.csv`;
  const header = ['file', 'loc', 'complexFunctions', 'complexityExcess', 'maxComplexity', 'dupLines', 'densityComplexity', 'densityDuplication', 'score', 'bugFixes', 'bugFixPer100Loc', 'parseError'];
  const csv = [header.join(',')].concat(rows.map((r) => header.map((h) => {
    const v = typeof r[h] === 'number' ? Math.round(r[h] * 100) / 100 : r[h];
    return `"${String(v).replace(/"/g, '""')}"`;
  }).join(','))).join('\n');
  fs.writeFileSync(path.join(outDir, name), csv);
  console.log(`\nSaved: ${path.join(outDir, name)}`);
}

if (require.main === module) {
  try { main(); } catch (e) { console.error('\nError:', e.message); process.exit(1); }
}

module.exports = { parseEslint, parseJscpd, addScores, spearman, ranks, listFiles, gitBugFixes, matchFile };
