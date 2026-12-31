// Validate LaTeX expressions with KaTeX (batch). Usage: node katex_check.js in.json out.json
const fs = require('fs');
const path = require('path');
const katexPath = process.env.KATEX_NODE_PATH ||
  path.join(__dirname, '..', '..', '..', '..', 'latex_models', 'katex_node', 'node_modules', 'katex');
const katex = require(katexPath);
const input = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = input.map((tex) => {
  try {
    katex.renderToString(tex, { throwOnError: true, displayMode: false, strict: 'ignore' });
    return { tex, valid: true, error: null };
  } catch (e) {
    return { tex, valid: false, error: String(e.message || e).slice(0, 300) };
  }
});
fs.writeFileSync(process.argv[3], JSON.stringify(out, null, 2));
console.log('katex checked', out.length, 'valid', out.filter((x) => x.valid).length);
