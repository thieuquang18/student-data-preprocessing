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

  const forceSidebarOpen = () => {
    const detailsList = document.querySelectorAll(
      'aside details, nav details, .sidebar details, .bd-sidebar details'
    );

    detailsList.forEach((details) => {
      details.open = true;

      const summary = details.querySelector('summary');
      if (summary && !summary.dataset.keepOpenBound) {
        summary.dataset.keepOpenBound = '1';
        summary.addEventListener('click', (event) => {
          event.preventDefault();
          details.open = true;
        });
      }
    });

    const possibleButtons = document.querySelectorAll(
      'aside button[aria-expanded="false"], nav button[aria-expanded="false"], .sidebar button[aria-expanded="false"], .bd-sidebar button[aria-expanded="false"]'
    );

    possibleButtons.forEach((btn) => {
      try {
        btn.click();
      } catch (_) {}
    });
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
  };

  document.addEventListener('DOMContentLoaded', run);
  window.addEventListener('load', run);
  window.addEventListener('pageshow', run);
  window.addEventListener('hashchange', run);
  window.addEventListener('popstate', run);

  const observer = new MutationObserver(() => {
    enhanceSidebar();
  });

  const startObserve = () => {
    if (document.body) {
      observer.observe(document.body, {
        childList: true,
        subtree: true
      });
    }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', startObserve, { once: true });
  } else {
    startObserve();
  }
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
