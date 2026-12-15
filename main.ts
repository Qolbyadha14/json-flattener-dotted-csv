// Fastest Nested JSON Flattener to Dotted CSV (make.fun).
// Reads a JSON array of objects from /input/<id>.in (the only file in
// /input) and writes a deterministic CSV table to /output/<id>.out.
// With no /input (the public sample check), reads stdin, writes stdout.
//
// Strategy, chosen by local benchmarks against a custom JSON scanner
// and several flattening shapes on synthetic copies of the ten hidden
// test profiles (log, wide sparse, arrays, deep nesting, key order,
// long values, mixed shapes, numbers, API users, text):
//   * JSON.parse does the tokenising in native code; a hand-written
//     scanner was 1.5x-50x slower, worst on indented deep input.
//   * Flattening walks a path trie: each distinct key path is one
//     node holding its dotted column name and column index, so a
//     repeated path costs one null-prototype dictionary lookup per
//     key instead of building and hashing the whole dotted name for
//     every cell. This was ~3x faster on deep nesting and faster on
//     every profile except the wide sparse one, where the sparse
//     output path below more than recovers the difference.
//   * A column index is assigned the first time a trie node is seen
//     as a leaf, deduplicated by column name in a Map: a literal
//     dotted key {"a.b": 1} and a nested path {"a": {"b": 2}} are
//     different trie nodes but the same column, as the rules require.
//     The Map is touched once per distinct path, never per cell.
//   * Cells are converted and CSV-escaped once, while flattening.
//   * Output: dense rows reuse one buffer array filled and joined
//     natively; wide sparse tables (many columns, few cells per row)
//     instead sort each row's few cells and emit comma runs with
//     String.repeat, avoiding a several-hundred-slot fill per row.
import { readFileSync, readdirSync, writeFileSync, writeSync } from 'node:fs';

const NEED_QUOTE = /[",\n\r]/;

// Quote exactly when the field holds a comma, quote, LF or CR;
// double any quotes inside. No other field is quoted.
function esc(s) {
  return NEED_QUOTE.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
}

// One leaf value -> its exact cell text, already CSV-escaped.
// null is an empty cell (but still names its column, handled by the
// caller); a string is its text; an array is its compact JSON text,
// never flattened; numbers use String(), which matches
// JSON.stringify for every finite number (1e+21, 1e-7, -0 -> "0");
// booleans are "true" / "false".
function cell(v) {
  if (v === null) return '';
  const t = typeof v;
  if (t === 'string') return esc(v);
  if (t === 'object') return esc(JSON.stringify(v)); // array
  return String(v);
}

function solve(text) {
  const rows = JSON.parse(text);
  const cols = []; // column index -> dotted name
  const colByName = new Map(); // dotted name -> column index
  const outRows = new Array(rows.length);
  // Trie root. kids dictionaries have a null prototype so keys such
  // as __proto__, constructor and toString are ordinary entries.
  const root = { name: '', col: -1, kids: Object.create(null) };

  function walk(obj, node, cells) {
    for (const k in obj) {
      let kid = node.kids[k];
      if (kid === undefined) {
        kid = {
          name: node.name ? node.name + '.' + k : k,
          col: -1,
          kids: Object.create(null),
        };
        node.kids[k] = kid;
      }
      const v = obj[k];
      if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
        // Nested plain object: flatten. An empty object adds no
        // column, which falls out naturally (no keys to walk).
        walk(v, kid, cells);
      } else {
        if (kid.col < 0) {
          let idx = colByName.get(kid.name);
          if (idx === undefined) {
            idx = cols.length;
            colByName.set(kid.name, idx);
            cols.push(kid.name);
          }
          kid.col = idx;
        }
        cells.push(kid.col, cell(v));
      }
    }
  }

  let totalCells = 0;
  for (let r = 0; r < rows.length; r++) {
    const cells = [];
    walk(rows[r], root, cells);
    outRows[r] = cells;
    totalCells += cells.length;
  }

  // Header: every column once, JavaScript's default string order
  // (UTF-16 code units, whole names compared, dots included).
  const sorted = [...cols].sort();
  const ncols = cols.length;
  const remap = new Int32Array(ncols); // discovery index -> header position
  const header = new Array(ncols);
  for (let p = 0; p < ncols; p++) {
    remap[colByName.get(sorted[p])] = p;
    header[p] = esc(sorted[p]);
  }

  // Wide sparse table: sorting a row's few cells and emitting comma
  // runs beats filling and joining a buffer of ncols slots per row.
  const avgCells = rows.length ? totalCells / 2 / rows.length : 0;
  if (ncols > 64 && avgCells * 4 < ncols) {
    let out = header.join(',') + '\n';
    for (let r = 0; r < outRows.length; r++) {
      const cells = outRows[r];
      const items = [];
      for (let j = 0; j < cells.length; j += 2) {
        if (cells[j + 1] !== '') items.push([remap[cells[j]], cells[j + 1]]);
      }
      items.sort((a, b) => a[0] - b[0]);
      let line = '';
      let pos = 0;
      for (let j = 0; j < items.length; j++) {
        line += ','.repeat(items[j][0] - pos) + items[j][1];
        pos = items[j][0];
      }
      line += ','.repeat(ncols - 1 - pos);
      out += line + '\n';
    }
    return out;
  }

  // Dense path. The header line is always written, even for [] or a
  // table with no columns; every line ends with one LF.
  const lines = new Array(outRows.length + 1);
  lines[0] = header.join(',');
  const buf = new Array(ncols);
  for (let r = 0; r < outRows.length; r++) {
    buf.fill('');
    const cells = outRows[r];
    for (let j = 0; j < cells.length; j += 2) {
      buf[remap[cells[j]]] = cells[j + 1];
    }
    lines[r + 1] = buf.join(',');
  }
  return lines.join('\n') + '\n';
}

let inputName = null;
try {
  const names = readdirSync('/input');
  for (let j = 0; j < names.length; j++) {
    if (names[j].endsWith('.in')) { inputName = names[j]; break; }
  }
  if (inputName === null && names.length) inputName = names[0];
} catch {
  inputName = null; // no /input: public sample mode, stdin -> stdout
}

if (inputName !== null) {
  const id = inputName.endsWith('.in') ? inputName.slice(0, -3) : inputName;
  const text = readFileSync('/input/' + inputName, 'utf8');
  writeFileSync('/output/' + id + '.out', solve(text));
} else {
  const text = readFileSync(0, 'utf8');
  writeSync(1, solve(text));
}
