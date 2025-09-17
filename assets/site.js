document.addEventListener('DOMContentLoaded',()=>{
  const sidebar=document.getElementById('sidebar');
  const toggle=document.getElementById('sidebar-toggle');
  const search=document.getElementById('sidebar-search-input');
  const tree=document.querySelector('.tree-nav');

  if(toggle){toggle.addEventListener('click',()=>sidebar.classList.toggle('active'))}

  // Smooth scroll for in-page anchors
  document.querySelectorAll('a[href^="#"]').forEach(a=>{
    a.addEventListener('click',e=>{const t=document.querySelector(a.getAttribute('href'));if(t){e.preventDefault();t.scrollIntoView({behavior:'smooth',block:'start'})}})
  })

  // Sidebar search (simple filter)
  if(search && tree){
    const filter=()=>{
      const q=(search.value||'').toLowerCase().trim();
      let visible=0;
      const items=[...tree.querySelectorAll('.tree-item')];
      items.forEach(it=>{
        const title=it.querySelector('.tree-title');
        const text=(title?title.textContent:'').toLowerCase();
        const match=!q || text.includes(q);
        it.style.display=match?'':'none';
        if(match) visible++;
      });
      let msg=document.getElementById('no-search-results');
      if(q && visible===0){
        if(!msg){msg=document.createElement('div');msg.id='no-search-results';msg.className='no-results';msg.textContent='没有找到匹配的结果';tree.parentNode.insertBefore(msg,tree)}
        msg.style.display='block';
      }else if(msg){msg.style.display='none'}
    };
    search.addEventListener('input',()=>{window.clearTimeout(search._t);search._t=window.setTimeout(filter,200)})
    search.addEventListener('keydown',e=>{if(e.key==='Escape'){search.value='';filter()}})
  }

  // Build sidebar from manifest.json if present
  if(tree){
    const current=location.pathname.split('/').pop()||'index.html';
    fetch('assets/manifest.json').then(r=>r.ok?r.json():[]).then(list=>{
      if(!Array.isArray(list)) return;
      tree.innerHTML='';
      list.forEach(item=>{
        const li=document.createElement('div');
        li.className='tree-item'+(item.link===current?' active':'');
        const a=document.createElement('a');
        a.className='tree-link';
        a.href=item.link;
        const icon=document.createElement('span');
        icon.className='tree-icon';
        icon.textContent='📄';
        const title=document.createElement('span');
        title.className='tree-title';
        title.textContent=item.title||item.link;
        a.appendChild(icon);a.appendChild(title);
        li.appendChild(a);
        tree.appendChild(li);
      });

      // 触发一次搜索过滤，确保初始输入也能生效
      if(search && search.value){
        const ev=new Event('input');
        search.dispatchEvent(ev);
      }

      // 注入前后页导航
      const main=document.querySelector('main.content');
      if(main){
        const idx=list.findIndex(it=>it.link===current);
        if(idx!==-1){
          const nav=document.createElement('nav');
          nav.className='page-nav';
          const prev=idx>0?list[idx-1]:null;
          const next=idx<list.length-1?list[idx+1]:null;
          if(prev){
            const a=document.createElement('a');
            a.className='nav-link prev';
            a.href=prev.link;
            a.textContent='← '+(prev.title||prev.link);
            nav.appendChild(a);
          }
          if(next){
            const a=document.createElement('a');
            a.className='nav-link next';
            a.href=next.link;
            a.textContent=(next.title||next.link)+' →';
            nav.appendChild(a);
          }
          if(nav.children.length){
            main.appendChild(nav);
          }
        }
      }
    }).catch(()=>{});
  }
});
