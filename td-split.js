#!/usr/bin/env node
/*
 * td-split.js  -  Time-split experiment (a real "prediction" test)
 *
 * Idea:
 *   1. Go back N months in the project's git history (default 24).
 *   2. Measure every file at THAT old date: complexity (ESLint), duplicate code (jscpd), size.
 *   3. Count bug-fix commits that happened AFTER that date (the "future").
 *   4. Check whether the old Technical Debt Score predicts those future fixes.
 *
 * Also saved for each file, as controls that were known at the old date:
 *   priorCommits, priorFixes  (history up to the old date)
 *
 * How to run (from your td-project folder):
 *   node td-split.js <repoFolder> <sourceSubfolder> [monthsBack]
 * Example:
 *   node td-split.js express lib 24
 *
 * PRE-SPECIFIED ANALYSIS (decided before seeing any results, so we do not "fish"):
 *   - Files used: files that exist at the old date AND still exist (same path) today.
 *   - Main test : Spearman correlation of score vs futureFixes, controlling for file size (loc),
 *                 inside each project, then combined across projects.
 *   - Extra test: same, also controlling for priorFixes.
 *
 * Needs: Node.js and git. First run downloads ESLint and jscpd (needs internet).
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const { execSync, execFileSync } = require('child_process');

// ------------------------------------------------------------------
// Settings (keep the same as td-analyze.js so results are comparable)
// ------------------------------------------------------------------
const COMPLEXITY_LIMIT = 5;
const WEIGHT_COMPLEXITY = 0.6;
const WEIGHT_DUPLICATION = 0.4;
const BUGFIX_KEYWORD = 'fix';
const ESLINT_VERSION = '10.16.0';
const JSCPD_VERSION = '5.4.3';
const SKIP_DIRS = new Set(['node_modules', '.git', 'dist', 'build', 'coverage', 'test', 'tests', '__tests__']);

const toPosix = (p) => p.replace(/\\/g, '/');
const git = (repoAbs, args) =>
  execFileSync('git', ['-C', repoAbs, ...args], { encoding: 'utf8', maxBuffer: 1 << 28 }).trim();

// ------------------------------------------------------------------
// Files, size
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
// Complexity (ESLint)
// ------------------------------------------------------------------
const ESLINT_CONFIG_TEXT = `module.exports = [
  { files: ["**/*.js", "**/*.mjs"], languageOptions: { ecmaVersion: "latest", sourceType: "module" }, rules: { complexity: ["warn", ${COMPLEXITY_LIMIT}] } },
  { files: ["**/*.cjs"], languageOptions: { ecmaVersion: "latest", sourceType: "commonjs" }, rules: { complexity: ["warn", ${COMPLEXITY_LIMIT}] } }
];
`;

function parseEslint(jsonText) {
  const data = JSON.parse(jsonText.slice(jsonText.indexOf('[')));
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
    out = e.stdout;
    if (!out) throw e;
  }
  return parseEslint(out);
}

// ------------------------------------------------------------------
// Duplicate code (jscpd)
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
  if (!fs.existsSync(reportPath)) throw new Error('jscpd did not create its report file. Send a screenshot of this error to your helper.');
  return parseJscpd(JSON.parse(fs.readFileSync(reportPath, 'utf8')), files);
}

// ------------------------------------------------------------------
// Git: snapshot at an old date, and commit counts before / after
// ------------------------------------------------------------------
function findSnapshotCommit(repoAbs, months) {
  const headDate = new Date(git(repoAbs, ['log', '-1', '--format=%cI', 'HEAD']));
  const target = new Date(headDate);
  target.setMonth(target.getMonth() - months);
  const commit = git(repoAbs, ['rev-list', '-1', `--before=${target.toISOString()}`, 'HEAD']);
  if (!commit) throw new Error(`This project has no history older than ${months} months. Try a smaller number.`);
  return { commit, date: git(repoAbs, ['log', '-1', '--format=%cI', commit]), headDate: headDate.toISOString() };
}

function countByFile(output) {
  const counts = new Map();
  for (const line of output.split(/\r?\n/)) {
    const name = line.trim();
    if (name) counts.set(name, (counts.get(name) || 0) + 1);
  }
  return counts;
}

function commitCounts(repoAbs, range, srcRel, onlyFixes) {
  const args = ['log', range];
  if (onlyFixes) args.push('-i', `--grep=${BUGFIX_KEYWORD}`);
  args.push('--name-only', '--pretty=format:', '--', srcRel);
  return countByFile(git(repoAbs, args));
}

function makeSnapshot(repoAbs, commit, name) {
  const snapAbs = path.join(process.cwd(), `_snap_${name}`); // must be inside the current folder for ESLint
  if (fs.existsSync(snapAbs)) {
    try { git(repoAbs, ['worktree', 'remove', '--force', snapAbs]); } catch (e) { /* ignore */ }
    fs.rmSync(snapAbs, { recursive: true, force: true });
    try { git(repoAbs, ['worktree', 'prune']); } catch (e) { /* ignore */ }
  }
  git(repoAbs, ['worktree', 'add', '--detach', snapAbs, commit]);
  return snapAbs;
}

function removeSnapshot(repoAbs, snapAbs) {
  try { git(repoAbs, ['worktree', 'remove', '--force', snapAbs]); }
  catch (e) {
    fs.rmSync(snapAbs, { recursive: true, force: true });
    try { git(repoAbs, ['worktree', 'prune']); } catch (e2) { /* ignore */ }
  }
}

// ------------------------------------------------------------------
// Score and statistics
// ------------------------------------------------------------------
function minMax(values) {
  const min = Math.min(...values), max = Math.max(...values);
  return values.map((v) => (max === min ? 0 : (v - min) / (max - min)));
}

function addScores(rows) {
  for (const r of rows) {
    r.densityComplexity = (r.complexityExcess / r.loc) * 100;
    r.densityDuplication = (r.dupLines / r.loc) * 100;
  }
  const c = minMax(rows.map((r) => r.densityComplexity));
  const d = minMax(rows.map((r) => r.densityDuplication));
  rows.forEach((r, i) => {
    r.score = Math.round(100 * (WEIGHT_COMPLEXITY * c[i] + WEIGHT_DUPLICATION * d[i]) * 10) / 10;
  });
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

const spearman = (x, y) => (x.length < 3 ? NaN : pearson(ranks(x), ranks(y)));

// Spearman correlation of x and y after removing the effect of z (file size)
function partialSpearman(x, y, z) {
  if (x.length < 4) return NaN;
  const rx = ranks(x), ry = ranks(y), rz = ranks(z);
  const rxz = pearson(rx, rz), ryz = pearson(ry, rz), rxy = pearson(rx, ry);
  const denom = Math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2));
  return denom === 0 ? NaN : (rxy - rxz * ryz) / denom;
}

const fmt = (v) => (Number.isNaN(v) ? 'n/a' : v.toFixed(2));

// ------------------------------------------------------------------
// Main
// ------------------------------------------------------------------
function main() {
  const [repoArg, srcArg, monthsArg] = process.argv.slice(2);
  if (!repoArg || !srcArg) {
    console.log('Usage: node td-split.js <repoFolder> <sourceSubfolder> [monthsBack]\nExample: node td-split.js express lib 24');
    process.exit(1);
  }
  const months = Number(monthsArg || 24);
  const repoAbs = path.resolve(repoArg);
  const srcRel = toPosix(path.normalize(srcArg)).replace(/\/$/, '');
  const repoName = path.basename(repoAbs);

  const snap = findSnapshotCommit(repoAbs, months);
  console.log(`Latest commit date : ${snap.headDate}`);
  console.log(`Snapshot commit    : ${snap.commit.slice(0, 10)}  (${snap.date}, about ${months} months earlier)`);

  const snapAbs = makeSnapshot(repoAbs, snap.commit, repoName);
  let rows;
  try {
    const snapSrc = path.join(snapAbs, srcRel);
    if (!fs.existsSync(snapSrc)) throw new Error(`Folder "${srcRel}" did not exist at that old date. Try a smaller number of months.`);
    const files = listFiles(snapSrc);
    console.log(`Found ${files.length} JavaScript files at the snapshot`);
    if (files.length === 0) throw new Error('No JavaScript files found at the snapshot.');

    console.log('Step 1/3: complexity (ESLint) on the OLD code ...');
    const eslint = runEslint(snapSrc);
    console.log('Step 2/3: duplicate code (jscpd) on the OLD code ...');
    const dup = runJscpd(snapSrc, files);
    console.log('Step 3/3: counting commits before and after the snapshot ...');
    const priorAll = commitCounts(repoAbs, snap.commit, srcRel, false);
    const priorFix = commitCounts(repoAbs, snap.commit, srcRel, true);
    const futureAll = commitCounts(repoAbs, `${snap.commit}..HEAD`, srcRel, false);
    const futureFix = commitCounts(repoAbs, `${snap.commit}..HEAD`, srcRel, true);

    rows = files.map((f) => {
      const rel = toPosix(path.relative(snapAbs, f)); // path from the repository root
      const e = eslint.get(path.resolve(f)) || { complexFunctions: 0, complexityExcess: 0, maxComplexity: 0, parseError: false };
      return {
        file: toPosix(path.relative(snapSrc, f)),
        loc: countLoc(f),
        complexFunctions: e.complexFunctions,
        complexityExcess: e.complexityExcess,
        maxComplexity: e.maxComplexity,
        dupLines: dup.get(f) || 0,
        priorCommits: priorAll.get(rel) || 0,
        priorFixes: priorFix.get(rel) || 0,
        futureCommits: futureAll.get(rel) || 0,
        futureFixes: futureFix.get(rel) || 0,
        existsAtHead: fs.existsSync(path.join(repoAbs, rel)),
        parseError: e.parseError
      };
    });
  } finally {
    removeSnapshot(repoAbs, snapAbs);
  }

  addScores(rows);
  rows.sort((a, b) => b.score - a.score);

  const kept = rows.filter((r) => r.existsAtHead);
  console.log(`\nFiles at snapshot: ${rows.length}.  Still present today (used for the test): ${kept.length}`);
  console.log('\nTop 15 files by debt score (measured on the OLD code):');
  console.table(kept.slice(0, 15).map((r) => ({
    file: r.file, loc: r.loc, complexFns: r.complexFunctions, dupLines: r.dupLines,
    score: r.score, priorFixes: r.priorFixes, futureFixes: r.futureFixes
  })));

  const col = (k) => kept.map((r) => r[k]);
  console.log('Does the OLD score predict FUTURE bug-fix commits?  (Spearman, -1 to +1)');
  console.log(`  score vs futureFixes                         : ${fmt(spearman(col('score'), col('futureFixes')))}`);
  console.log(`  score vs futureFixes, size removed (MAIN)    : ${fmt(partialSpearman(col('score'), col('futureFixes'), col('loc')))}`);
  console.log(`  file size vs futureFixes                     : ${fmt(spearman(col('loc'), col('futureFixes')))}`);
  console.log(`  priorFixes vs futureFixes (simple baseline)  : ${fmt(spearman(col('priorFixes'), col('futureFixes')))}`);
  if (kept.length < 30) console.log(`\nNote: only ${kept.length} files. Treat this as a first look, not a result.`);

  const outDir = path.join(process.cwd(), 'results');
  fs.mkdirSync(outDir, { recursive: true });
  const name = `${repoName}_${path.basename(srcRel)}_split${months}m.csv`;
  const header = ['file', 'loc', 'complexFunctions', 'complexityExcess', 'maxComplexity', 'dupLines', 'densityComplexity', 'densityDuplication', 'score', 'priorCommits', 'priorFixes', 'futureCommits', 'futureFixes', 'existsAtHead', 'parseError'];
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

module.exports = { partialSpearman, spearman, addScores, parseEslint, parseJscpd, findSnapshotCommit, commitCounts };
