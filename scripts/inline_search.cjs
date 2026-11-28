// Full replacement for MyST book-theme search modal with an inline header search.
// Usage: node scripts/inline_search.cjs book/_build/html
const fs = require('node:fs');
const path = require('node:path');

const root = process.argv[2];
if (!root) throw Error('Usage: node inline_search.cjs <MyST HTML output directory>');

const pages = [
  'index.html',
  'eda-tabular/index.html',
  'preprocessing-tabular/index.html',
  'text-preprocessing/index.html',
  'report/index.html',
];

const patch = String.raw`<style id="tq-inline-search-style">
/* Replace MyST's dialog trigger, including after React hydration. */
button.myst-search-bar { display: none !important; }
#tq-inline-search { position: relative; z-index: 100; width: 16rem; min-width: 0; flex-shrink: 0; font: inherit; }
#tq-inline-search-input { width: 100%; height: 40px; box-sizing: border-box; padding: 0 12px 0 39px; border-radius: 9px; border: 1px solid var(--myst-border-strong,#a5abb8); background: var(--myst-bg-secondary,#fff); color: var(--myst-text,#222); font: inherit; font-size: 15px; outline-offset: 2px; }
#tq-inline-search-input:focus { outline: 2px solid #477ed6; }
#tq-inline-search-icon { position: absolute; left: 13px; top: 11px; width: 18px; height: 18px; opacity: .65; pointer-events: none; }
#tq-inline-search-results { position: absolute; right: 0; top: calc(100% + 5px); width: min(460px,calc(100vw - 24px)); max-height: min(60vh,500px); overflow-y: auto; box-sizing: border-box; padding: 5px; border: 1px solid var(--myst-border-strong,#abb3be); border-radius: 10px; background: var(--myst-bg-primary,#fff); color: var(--myst-text,#222); box-shadow: 0 10px 30px rgba(0,0,0,.2); z-index: 200; }
#tq-inline-search-results[hidden] { display: none !important; }
#tq-inline-search-results a { display: block; padding: 9px 10px; border-radius: 7px; color: inherit; text-decoration: none; font-size: 14px; line-height: 1.4; }
#tq-inline-search-results a:hover, #tq-inline-search-results a:focus { background: rgba(120,140,180,.16); outline: none; }
#tq-inline-search-results .tq-snippet { display: block; font-size: 12px; opacity: .7; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; margin-top: 3px; }
#tq-inline-search-results .tq-message { padding: 8px; margin: 0; font-size: 13px; }
@media(max-width:640px){ #tq-inline-search { width: 10rem; } }
</style>
<script id="tq-inline-search-script">
(() => {
  'use strict';
  const base = '/student-data-preprocessing';
  let wrapper = null;
  let input = null;
  let results = null;
  let records = null;
  let loading = null;
  let matches = [];
  let observerPending = false;

  const fold = value => String(value ?? '')
    .normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd').replace(/Đ/g, 'D').toLowerCase();

  function urlFor(raw) {
    if (typeof raw !== 'string' || !raw.startsWith('/')) return null;
    const hashIndex = raw.indexOf('#');
    const pathname = hashIndex < 0 ? raw : raw.slice(0, hashIndex);
    const hash = hashIndex < 0 ? '' : raw.slice(hashIndex);
    // Every search record belongs to this five-page MyST site.
    const valid = new Set(['/', '/eda-tabular', '/preprocessing-tabular', '/text-preprocessing', '/report']);
    if (!valid.has(pathname.replace(/\/$/, '') || '/')) return null;
    const route = pathname.replace(/^\/+|\/+$/g, '');
    return base + '/' + (route ? route + '/' : '') + hash;
  }

  async function loadIndex() {
    if (records) return records;
    if (!loading) {
      loading = fetch(base + '/myst.search.json')
        .then(response => {
          if (!response.ok) throw Error('HTTP ' + response.status);
          return response.json();
        })
        .then(data => {
          if (!Array.isArray(data.records)) throw Error('Search index invalid');
          records = data.records;
          return records;
        })
        .catch(error => {
          loading = null;
          throw error;
        });
    }
    return loading;
  }

  function message(text) {
    const p = document.createElement('p');
    p.className = 'tq-message';
    p.textContent = text;
    results.appendChild(p);
  }

  function render() {
    if (!input || !results) return;
    const q = fold(input.value.trim());
    results.replaceChildren();
    matches = [];
    if (!q) { results.hidden = true; return; }
    results.hidden = false;
    if (!records) { message('Đang tải dữ liệu tìm kiếm...'); return; }
    const words = q.split(/\s+/).filter(Boolean);
    matches = records.map(record => {
      const url = urlFor(record.url);
      if (!url) return null;
      const title = Object.values(record.hierarchy || {}).filter(Boolean).join(' · ') || 'Trang chủ';
      const body = String(record.content || '');
      const t = fold(title);
      const c = fold(body);
      if (!words.every(word => t.includes(word) || c.includes(word))) return null;
      const score = words.reduce((acc, word) => acc + (t.includes(word) ? 20 : 0) + (c.includes(word) ? 1 : 0), 0);
      const pos = Math.max(0, c.indexOf(words[0]));
      const snippet = body.slice(Math.max(0, pos - 35), pos + 110).replace(/\s+/g, ' ').trim();
      return {url, title, snippet, score};
    }).filter(Boolean).sort((a,b) => b.score-a.score).slice(0, 8);
    if (!matches.length) { message('Không tìm thấy kết quả.'); return; }
    for (const m of matches) {
      const a = document.createElement('a');
      a.href = m.url;
      const strong = document.createElement('strong');
      strong.textContent = m.title;
      a.appendChild(strong);
      if (m.snippet) {
        const snippet = document.createElement('span');
        snippet.className = 'tq-snippet';
        snippet.textContent = m.snippet;
        a.appendChild(snippet);
      }
      results.appendChild(a);
    }
  }

  function createWidget() {
    wrapper = document.createElement('div');
    wrapper.id = 'tq-inline-search';
    wrapper.setAttribute('role', 'search');
    const icon = document.createElement('span');
    icon.id = 'tq-inline-search-icon';
    icon.textContent = '⌕';
    icon.setAttribute('aria-hidden', 'true');
    input = document.createElement('input');
    input.id = 'tq-inline-search-input';
    input.type = 'search';
    input.autocomplete = 'off';
    input.placeholder = 'Tìm trong đồ án...';
    input.setAttribute('aria-label', 'Tìm nội dung trong Jupyter Book');
    results = document.createElement('div');
    results.id = 'tq-inline-search-results';
    results.hidden = true;
    results.setAttribute('aria-label', 'Kết quả tìm kiếm');
    wrapper.append(icon, input, results);

    input.addEventListener('input', () => {
      render();
      if (!records) loadIndex().then(render).catch(() => {
        if (results) { results.replaceChildren(); message('Không tải được dữ liệu tìm kiếm.'); }
      });
    });
    input.addEventListener('focus', () => { if (input.value.trim()) render(); });
    input.addEventListener('keydown', event => {
      if (event.key === 'Escape') { results.hidden = true; input.blur(); }
      if (event.key === 'Enter' && matches.length) {
        event.preventDefault();
        location.assign(matches[0].url);
      }
    });
  }

  function ensureWidget() {
    const original = document.querySelector('button.myst-search-bar');
    if (!original) return;
    if (!wrapper) createWidget();
    // React may replace the header during hydration or navigation.
    if (!wrapper.isConnected || wrapper.previousElementSibling !== original) {
      original.insertAdjacentElement('afterend', wrapper);
    }
  }

  function focusSearch() {
    ensureWidget();
    if (input && input.isConnected) input.focus();
  }

  // Install early, before React event handlers, to prevent MyST's dialog.
  window.addEventListener('click', event => {
    if (event.target instanceof Element && event.target.closest('button.myst-search-bar')) {
      event.preventDefault();
      event.stopImmediatePropagation();
      focusSearch();
    }
  }, true);
  window.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      event.stopImmediatePropagation();
      focusSearch();
    }
  }, true);
  document.addEventListener('pointerdown', event => {
    if (wrapper && !wrapper.contains(event.target) && results) results.hidden = true;
  });

  // Reattach input only when the header is replaced; do not click any buttons.
  function queueEnsure() {
    if (observerPending) return;
    observerPending = true;
    requestAnimationFrame(() => { observerPending = false; ensureWidget(); });
  }
  function init() {
    ensureWidget();
    if (document.body) {
      const observer = new MutationObserver(queueEnsure);
      observer.observe(document.body, {childList:true, subtree:true});
    }
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, {once:true});
  } else {
    init();
  }
})();
</script>`;

for (const relative of pages) {
  const file = path.join(root, relative);
  if (!fs.existsSync(file)) throw Error('Missing MyST page: ' + relative);
  let html = fs.readFileSync(file, 'utf8');
  // Remove all previous search-patch generations from generated HTML.
  html = html.replace(/<style id="tq-inline-search-style">[\s\S]*?<\/style>/g, '');
  html = html.replace(/<script id="tq-inline-search-script">[\s\S]*?<\/script>/g, '');
  if (!html.includes('<head>')) throw Error('Missing HTML <head> in ' + relative);
  html = html.replace('<head>', '<head>' + patch);
  fs.writeFileSync(file, html, 'utf8');
  console.log('PASS inline search:', relative);
}
