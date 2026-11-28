const fs = require('node:fs');
const path = require('node:path');

const root = process.argv[2];
if (!root) throw Error('Missing HTML directory');

const base = '/student-data-preprocessing';

const pages = [
  'index.html',
  'eda-tabular/index.html',
  'preprocessing-tabular/index.html',
  'text-preprocessing/index.html',
  'report/index.html'
];

const patch = `<script id="myst-static-pages-navigation">
(() => {
  const base = '/student-data-preprocessing';

  const paths = new Set([
    '',
    'eda-tabular',
    'preprocessing-tabular',
    'text-preprocessing',
    'report'
  ]);

  const routeFor = (pathname) => {
    if (!pathname.startsWith(base + '/')) return null;

    return pathname
      .slice(base.length + 1)
      .replace(/(?:\\/)?index\\.html$/, '')
      .replace(/^\\/+|\\/+$/g, '');
  };

  // Chuan hoa URL trang chu truoc khi MyST khoi tao
  if (location.pathname === base + '/index.html') {
    history.replaceState(
      history.state,
      '',
      base + '/' + location.search + location.hash
    );
  }

  // Mo cac chuong bang trang HTML tinh
  document.addEventListener('click', (event) => {
    if (
      event.defaultPrevented ||
      event.button !== 0 ||
      event.ctrlKey ||
      event.metaKey ||
      event.altKey ||
      event.shiftKey
    ) return;

    const target = event.target;
    const anchor = target instanceof Element
      ? target.closest('a[href]')
      : null;

    if (!anchor || anchor.hasAttribute('download')) return;
    if (anchor.target && anchor.target !== '_self') return;

    const url = new URL(anchor.href, location.href);
    if (url.origin !== location.origin) return;

    const route = routeFor(url.pathname);
    if (route === null || !paths.has(route)) return;

    if (
      route === routeFor(location.pathname) &&
      url.hash
    ) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    location.assign(
      base + '/' +
      (route ? route + '/' : '') +
      url.search + url.hash
    );
  }, true);
})();
</script>`;

for (const relative of pages) {
  const file = path.join(root, relative);

  if (!fs.existsSync(file)) {
    throw Error('Missing MyST page: ' + relative);
  }

  let html = fs.readFileSync(file, 'utf8');

  if (!html.includes('id="myst-static-pages-navigation"')) {
    if (!html.includes('<head>')) {
      throw Error('Missing HTML head: ' + relative);
    }

    html = html.replace('<head>', '<head>' + patch);
    fs.writeFileSync(file, html, 'utf8');
  }

  console.log('PASS:', relative);
}
