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

  const normalizeHome = () => {
    if (location.pathname === base + '/index.html') {
      history.replaceState(
        history.state,
        '',
        base + '/' + location.search + location.hash
      );
    }
  };

  const openedButtons = new WeakSet();

  const forceSidebarOpen = () => {
    const target = 'Các chương thực nghiệm';

    // Chi mo details cua nhom muc luc
    document.querySelectorAll('aside details').forEach((details) => {
      if ((details.textContent || '').includes(target)) {
        details.open = true;
      }
    });

    // Khong tu dong bam nut Search hay cac nut khac
    const buttons = document.querySelectorAll(
      'button[aria-expanded="false"]'
    );

    for (const btn of buttons) {
      const own = [
        btn.textContent || '',
        btn.getAttribute('aria-label') || '',
        btn.getAttribute('title') || ''
      ].join(' ').trim();

      const parent = (btn.parentElement?.textContent || '')
        .replace(/\s+/g, ' ')
        .trim();

      if (
        own.includes(target) ||
        (parent.includes(target) && parent.length < 100)
      ) {
        if (!openedButtons.has(btn)) {
          openedButtons.add(btn);
          btn.click();
        }
        break;
      }
    }
  };

  const scrollCurrentIntoView = () => {
    const current = document.querySelector(
      'a[aria-current="page"], .current > a, a.current, .active > a, a.active'
    );

    if (current) {
      current.scrollIntoView({
        block: 'nearest',
        inline: 'nearest'
      });
    }
  };

  const enhanceSidebar = () => {
    forceSidebarOpen();
    scrollCurrentIntoView();
  };

  normalizeHome();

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

    if (route === routeFor(location.pathname) && url.hash) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    location.assign(
      base + '/' +
      (route ? route + '/' : '') +
      url.search + url.hash
    );
  }, true);

  const run = () => {
    enhanceSidebar();
    requestAnimationFrame(enhanceSidebar);
    setTimeout(enhanceSidebar, 100);
    setTimeout(enhanceSidebar, 400);
    setTimeout(enhanceSidebar, 1200);
  };

  document.addEventListener('DOMContentLoaded', run);
  window.addEventListener('load', run);
  window.addEventListener('pageshow', run);
  window.addEventListener('hashchange', run);
  window.addEventListener('popstate', run);

  // Khong theo doi va bam nut lien tuc.

})();
</script>

<style id="myst-static-pages-navigation-style">
aside details,
nav details,
.sidebar details,
.bd-sidebar details {
  open: true;
}

a[aria-current="page"],
.current > a,
a.current,
.active > a,
a.active {
  scroll-margin-top: 80px;
}
</style>`;

for (const relative of pages) {
  const file = path.join(root, relative);

  if (!fs.existsSync(file)) {
    throw Error('Missing MyST page: ' + relative);
  }

  let html = fs.readFileSync(file, 'utf8');

  html = html.replace(
    /<script id="myst-static-pages-navigation">[\s\S]*?<\/style>/,
    ''
  );

  if (!html.includes('<head>')) {
    throw Error('Missing HTML head: ' + relative);
  }

  html = html.replace('<head>', '<head>' + patch);
  fs.writeFileSync(file, html, 'utf8');

  console.log('PASS:', relative);
}
