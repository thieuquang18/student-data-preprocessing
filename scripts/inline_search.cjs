const fs = require('node:fs');
const path = require('node:path');
const root = process.argv[2];
if (!root) throw new Error('Missing static HTML directory');
const pages = ['index.html','eda-tabular/index.html','preprocessing-tabular/index.html','text-preprocessing/index.html','report/index.html'];
const patch = String.raw`<style id="tq-inline-search-style">
button.myst-search-bar{display:none!important}
#tq-inline-search{position:relative;width:16rem;flex-shrink:0;font:inherit;color:inherit;z-index:50}
#tq-inline-search input{width:100%;height:40px;box-sizing:border-box;border:1px solid #a5aabb;border-radius:9px;background:var(--myst-bg-secondary,#fff);color:var(--myst-text,#222);padding:0 12px 0 38px;outline-offset:1px;font:inherit}
#tq-inline-search input:focus{outline:2px solid #477ed6}
#tq-inline-search .tq-icon{position:absolute;left:12px;top:9px;pointer-events:none;opacity:.55}
#tq-inline-results{position:absolute;right:0;top:calc(100% + 6px);width:min(440px,calc(100vw - 24px));max-height:65vh;overflow:auto;background:var(--myst-bg-primary,#fff);color:var(--myst-text,#222);border:1px solid #b5b5bd;border-radius:10px;box-shadow:0 8px 24px rgba(0,0,0,.16);padding:5px;z-index:60}
#tq-inline-results[hidden]{display:none!important}
#tq-inline-results a{display:block;color:inherit;text-decoration:none;padding:9px 10px;border-radius:7px;line-height:1.45}
#tq-inline-results a:hover,#tq-inline-results a:focus{background:rgba(128,143,175,.16);outline:none}
#tq-inline-results .tq-sub{font-size:12px;opacity:.75;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#tq-inline-results p{margin:5px 10px;font-size:13px}
@media(max-width:640px){#tq-inline-search{width:9rem}}
</style>
<script id="tq-inline-search-script">
(() => {
  const base='/student-data-preprocessing';
  let records=null;
  const fold=s=>String(s||'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
  function init(){
    if(document.getElementById('tq-inline-search'))return;
    const original=document.querySelector('button.myst-search-bar');
    if(!original)return;
    const wrap=document.createElement('div');wrap.id='tq-inline-search';
    const icon=document.createElement('span');icon.className='tq-icon';icon.textContent='⌕';icon.setAttribute('aria-hidden','true');
    const input=document.createElement('input');input.type='search';input.placeholder='Tìm trong đồ án...';input.setAttribute('aria-label','Tìm trong Jupyter Book');input.autocomplete='off';
    const results=document.createElement('div');results.id='tq-inline-results';results.hidden=true;results.setAttribute('role','listbox');
    wrap.append(icon,input,results);
    original.insertAdjacentElement('afterend',wrap);
    let matches=[];
    async function load(){
      if(records)return records;
      const response=await fetch(base+'/myst.search.json');
      if(!response.ok)throw Error('Cannot load search index');
      const data=await response.json();records=data.records||[];return records;
    }
    function render(){
      const q=fold(input.value.trim());results.replaceChildren();matches=[];
      if(!q){results.hidden=true;return;}
      if(!records){results.hidden=false;const p=document.createElement('p');p.textContent='Đang tải dữ liệu tìm kiếm...';results.append(p);return;}
      const words=q.split(/\s+/).filter(Boolean);
      matches=records.map(r=>{
        const title=Object.values(r.hierarchy||{}).filter(Boolean).join(' • ')||'Trang chủ';
        const content=String(r.content||'');
        const t=fold(title),c=fold(content);
        if(!words.every(w=>t.includes(w)||c.includes(w)))return null;
        const score=words.reduce((n,w)=>n+(t.includes(w)?20:0)+(c.includes(w)?1:0),0)+(r.type!=='content'?2:0);
        const pos=Math.max(0,c.indexOf(words[0]));
        const snippet=content.slice(Math.max(0,pos-45),pos+110).replace(/\s+/g,' ').trim();
        return {url:r.url,title,snippet,score};
      }).filter(Boolean).sort((a,b)=>b.score-a.score).slice(0,8);
      results.hidden=false;
      if(!matches.length){const p=document.createElement('p');p.textContent='Không tìm thấy kết quả.';results.append(p);return;}
      for(const m of matches){
        const a=document.createElement('a');a.href=base+m.url;
        const t=document.createElement('strong');t.textContent=m.title;a.append(t);
        if(m.snippet){const sub=document.createElement('span');sub.className='tq-sub';sub.textContent=m.snippet;a.append(sub);}
        results.append(a);
      }
    }
    input.addEventListener('input',()=>{render();if(!records)load().then(render).catch(()=>{records=[];render()});});
    input.addEventListener('focus',()=>{if(input.value.trim())render();});
    input.addEventListener('keydown',e=>{
      if(e.key==='Escape'){results.hidden=true;input.blur();}
      if(e.key==='Enter'&&matches.length){e.preventDefault();location.assign(base+matches[0].url);}
    });
    document.addEventListener('pointerdown',e=>{if(!wrap.contains(e.target))results.hidden=true;});
    window.__tqSearchInput=input;
  }
  window.addEventListener('keydown',e=>{
    if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){
      const input=document.querySelector('#tq-inline-search input');
      if(input){e.preventDefault();e.stopImmediatePropagation();input.focus();}
    }
  },true);
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init,{once:true});else init();
  window.addEventListener('load',init);
  setTimeout(init,500);
  setTimeout(init,1500);

  function watchHeader(){
    if(!document.body)return;

    const observer=new MutationObserver(()=>{
      if(
        document.querySelector('button.myst-search-bar') &&
        !document.getElementById('tq-inline-search')
      ){
        init();
      }
    });

    observer.observe(document.body,{
      childList:true,
      subtree:true
    });

    init();
  }

  if(document.readyState==='loading'){
    document.addEventListener(
      'DOMContentLoaded',
      watchHeader,
      {once:true}
    );
  }else{
    watchHeader();
  }
})();
</script>`;
for (const relative of pages){
 const file=path.join(root,relative);
 if(!fs.existsSync(file))throw Error('Missing HTML '+relative);
 let html=fs.readFileSync(file,'utf8');
 html=html.replace(/<style id="tq-inline-search-style">[\s\S]*?<\/script>/g,'');
 if(!html.includes('<head>'))throw Error('Missing HTML head');
 html=html.replace('<head>','<head>'+patch);
 fs.writeFileSync(file,html,'utf8');
 console.log('PASS',relative);
}
