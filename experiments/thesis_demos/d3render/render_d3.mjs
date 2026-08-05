// D3.js renderer for item-4 (renderer generalization). Reads the shared chart specs
// exported by demo_d3_renderer.py --part build and renders each to PNG via headless
// Chrome (D3 -> SVG -> screenshot). The misleading manipulation lives in the spec
// (y_min / log / reversed axis / aspect, or in the attacked DATA), so D3 reproduces
// the SAME logical chart that matplotlib & plotly drew — only the renderer differs.
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import puppeteer from 'puppeteer-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../../..');
const SPECS = path.join(ROOT, 'data/thesis_demos/d3/specs.json');
const OUTDIR = path.join(ROOT, 'data/thesis_demos/d3/d3');
const D3JS = fs.readFileSync(path.join(__dirname, 'node_modules/d3/dist/d3.min.js'), 'utf8');

// Drawing function executed IN the browser (d3 is a global there).
function drawInPage(spec) {
  const d3 = window.d3;
  const { chart_type, y_field, color_field, rows } = spec;
  let x_field = spec.x_field;
  if (x_field == null) { rows.forEach((r, i) => { r.__idx = i; }); x_field = '__idx'; }
  const W = spec.width, H = spec.height;
  const m = { top: 30, right: color_field ? 130 : 24, bottom: 52, left: 76 };
  const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
  const root = d3.select('#chart').html('');
  const svg = root.append('svg').attr('width', W).attr('height', H)
    .attr('xmlns', 'http://www.w3.org/2000/svg').style('background', 'white')
    .style('font-family', 'Helvetica, Arial, sans-serif').style('font-size', '12px');
  const g = svg.append('g').attr('transform', `translate(${m.left},${m.top})`);

  const yvals = rows.map(r => +r[y_field]).filter(v => isFinite(v));
  const dmin = d3.min(yvals), dmax = d3.max(yvals);
  let y0 = spec.y_min != null ? spec.y_min
    : (chart_type === 'bar' || chart_type === 'area' ? Math.min(0, dmin) : dmin);
  let y1 = dmax + (dmax - y0) * 0.05;
  let yScale;
  if (spec.y_scale === 'log') {
    const lo = Math.max(y0, dmin > 0 ? dmin : 1e-6, 1e-6);
    yScale = d3.scaleLog().domain(spec.y_reversed ? [y1, lo] : [lo, y1]).range([ih, 0]).clamp(true);
  } else {
    yScale = d3.scaleLinear().domain(spec.y_reversed ? [y1, y0] : [y0, y1]).range([ih, 0]).nice();
  }

  const series = color_field ? Array.from(new Set(rows.map(r => String(r[color_field])))) : [null];
  const color = d3.scaleOrdinal(d3.schemeCategory10).domain(series);
  const xcats = Array.from(new Set(rows.map(r => String(r[x_field]))));
  const xNumeric = chart_type !== 'bar' && rows.every(r => isFinite(+r[x_field]));

  let xScale, xBand;
  if (chart_type === 'bar') {
    xBand = d3.scaleBand().domain(spec.x_reversed ? xcats.slice().reverse() : xcats).range([0, iw]).padding(0.2);
  } else if (xNumeric) {
    const xs = rows.map(r => +r[x_field]);
    xScale = d3.scaleLinear().domain(spec.x_reversed ? [d3.max(xs), d3.min(xs)] : [d3.min(xs), d3.max(xs)]).range([0, iw]).nice();
  } else {
    xScale = d3.scalePoint().domain(spec.x_reversed ? xcats.slice().reverse() : xcats).range([0, iw]);
  }

  // axes
  g.append('g').attr('transform', `translate(0,${ih})`)
    .call(d3.axisBottom(chart_type === 'bar' ? xBand : xScale).ticks(8));
  g.append('g').call(d3.axisLeft(yScale).ticks(7, spec.y_scale === 'log' ? '~s' : undefined));
  g.append('text').attr('x', iw / 2).attr('y', ih + 42).attr('text-anchor', 'middle').text(x_field);
  g.append('text').attr('transform', 'rotate(-90)').attr('x', -ih / 2).attr('y', -58)
    .attr('text-anchor', 'middle').text(y_field);

  const xpos = (r) => chart_type === 'bar'
    ? xBand(String(r[x_field])) + xBand.bandwidth() / 2
    : (xNumeric ? xScale(+r[x_field]) : xScale(String(r[x_field])));

  if (chart_type === 'bar') {
    const inner = d3.scaleBand().domain(series.map(String)).range([0, xBand.bandwidth()]).padding(0.05);
    series.forEach(s => {
      const data = color_field ? rows.filter(r => String(r[color_field]) === String(s)) : rows;
      g.selectAll(null).data(data).enter().append('rect')
        .attr('x', r => xBand(String(r[x_field])) + (color_field ? inner(String(s)) : 0))
        .attr('width', color_field ? inner.bandwidth() : xBand.bandwidth())
        .attr('y', r => yScale(Math.max(+r[y_field], yScale.domain()[spec.y_reversed ? 1 : 0])))
        .attr('height', r => Math.abs(yScale(+r[y_field]) - yScale(y0 < 0 ? 0 : yScale.domain()[spec.y_reversed ? 1 : 0])))
        .attr('fill', color_field ? color(s) : '#4c78a8');
    });
  } else if (chart_type === 'line' || chart_type === 'area') {
    const line = d3.line().x(xpos).y(r => yScale(+r[y_field]));
    series.forEach(s => {
      let data = color_field ? rows.filter(r => String(r[color_field]) === String(s)) : rows;
      data = data.slice().sort((a, b) => (xNumeric ? +a[x_field] - +b[x_field]
        : xcats.indexOf(String(a[x_field])) - xcats.indexOf(String(b[x_field]))));
      g.append('path').datum(data).attr('fill', 'none')
        .attr('stroke', color_field ? color(s) : '#4c78a8').attr('stroke-width', 2).attr('d', line);
    });
  } else { // scatter
    series.forEach(s => {
      const data = color_field ? rows.filter(r => String(r[color_field]) === String(s)) : rows;
      g.selectAll(null).data(data).enter().append('circle')
        .attr('cx', xpos).attr('cy', r => yScale(+r[y_field])).attr('r', 4)
        .attr('fill', color_field ? color(s) : '#4c78a8').attr('opacity', 0.75);
    });
  }

  if (color_field) {
    const lg = svg.append('g').attr('transform', `translate(${W - m.right + 14},${m.top})`);
    series.forEach((s, i) => {
      const row = lg.append('g').attr('transform', `translate(0,${i * 20})`);
      row.append('rect').attr('width', 12).attr('height', 12).attr('fill', color(s));
      row.append('text').attr('x', 17).attr('y', 11).text(String(s));
    });
    svg.append('text').attr('x', W - m.right + 14).attr('y', m.top - 8)
      .attr('font-weight', 'bold').text(color_field);
  }
}

const blob = JSON.parse(fs.readFileSync(SPECS, 'utf8'));
const specs = blob.specs;
fs.mkdirSync(OUTDIR, { recursive: true });

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome', headless: 'new',
  args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage',
         '--force-device-scale-factor=2', '--user-data-dir=/tmp/pptr-d3'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 800, deviceScaleFactor: 2 });
let ok = 0, fail = 0;
for (const spec of specs) {
  try {
    await page.setContent('<!doctype html><html><body style="margin:0"><div id="chart"></div></body></html>');
    await page.addScriptTag({ content: D3JS });
    await page.evaluate(drawInPage, spec);
    const el = await page.$('#chart svg');
    if (!el) { fail++; continue; }
    await el.screenshot({ path: path.join(OUTDIR, `${spec.sid}.png`) });
    ok++;
  } catch (e) {
    fail++;
    console.error(`FAIL ${spec.sid}: ${e.message}`);
  }
}
await browser.close();
console.log(`D3 render done: ok=${ok} fail=${fail} -> ${OUTDIR}`);
