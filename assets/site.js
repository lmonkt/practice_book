document.addEventListener('DOMContentLoaded', () => {
  const sidebar = document.getElementById('sidebar');
  const toggle = document.getElementById('sidebar-toggle');
  const search = document.getElementById('sidebar-search-input');
  const tree = document.querySelector('.tree-nav');
  const content = document.querySelector('.content');
  
  // 初始化页面增强功能
  initializePageEnhancements();
  initializeScrollIndicator();
  initializeBackToTop();
  initializeTableWrappers();

  // 侧边栏切换
  if (toggle) {
    toggle.addEventListener('click', (e) => {
      e.stopPropagation();
      sidebar.classList.toggle('active');
    });
    
    // 点击内容区域关闭侧边栏
    if (content) {
      content.addEventListener('click', () => {
        if (window.innerWidth <= 1024) {
          sidebar.classList.remove('active');
        }
      });
    }
    
    // ESC键关闭侧边栏
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && sidebar.classList.contains('active')) {
        sidebar.classList.remove('active');
      }
    });
  }

  // 平滑滚动增强
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', (e) => {
      const target = document.querySelector(anchor.getAttribute('href'));
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ 
          behavior: 'smooth', 
          block: 'start',
          inline: 'nearest'
        });
        
        // 移动端关闭侧边栏
        if (window.innerWidth <= 1024) {
          sidebar.classList.remove('active');
        }
      }
    });
  });

  // 增强搜索功能
  if (search && tree) {
    let searchResults = [];
    let currentIndex = -1;
    
    const highlightText = (element, query) => {
      if (!query) return;
      const text = element.textContent;
      const regex = new RegExp(`(${query})`, 'gi');
      element.innerHTML = text.replace(regex, '<mark>$1</mark>');
    };
    
    const clearHighlights = () => {
      tree.querySelectorAll('mark').forEach(mark => {
        const parent = mark.parentNode;
        parent.replaceChild(document.createTextNode(mark.textContent), mark);
        parent.normalize();
      });
    };
    
    const filter = () => {
      const query = (search.value || '').toLowerCase().trim();
      let visible = 0;
      const items = [...tree.querySelectorAll('.tree-item')];
      
      clearHighlights();
      searchResults = [];
      currentIndex = -1;
      
      items.forEach((item, index) => {
        const title = item.querySelector('.tree-title');
        const text = (title ? title.textContent : '').toLowerCase();
        const match = !query || text.includes(query);
        
        item.style.display = match ? '' : 'none';
        item.classList.remove('search-highlight');
        
        if (match) {
          visible++;
          if (query) {
            searchResults.push(item);
            highlightText(title, query);
          }
        }
      });
      
      let msg = document.getElementById('no-search-results');
      if (query && visible === 0) {
        if (!msg) {
          msg = document.createElement('div');
          msg.id = 'no-search-results';
          msg.className = 'no-results';
          msg.textContent = '没有找到匹配的结果';
          tree.parentNode.insertBefore(msg, tree);
        }
        msg.style.display = 'block';
      } else if (msg) {
        msg.style.display = 'none';
      }
    };
    
    search.addEventListener('input', () => {
      clearTimeout(search._debounceTimer);
      search._debounceTimer = setTimeout(filter, 150);
    });
    
    search.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        search.value = '';
        filter();
        search.blur();
      } else if (e.key === 'ArrowDown' && searchResults.length > 0) {
        e.preventDefault();
        currentIndex = (currentIndex + 1) % searchResults.length;
        updateSearchHighlight();
      } else if (e.key === 'ArrowUp' && searchResults.length > 0) {
        e.preventDefault();
        currentIndex = currentIndex <= 0 ? searchResults.length - 1 : currentIndex - 1;
        updateSearchHighlight();
      } else if (e.key === 'Enter' && searchResults[currentIndex]) {
        e.preventDefault();
        const link = searchResults[currentIndex].querySelector('.tree-link');
        if (link) link.click();
      }
    });
    
    const updateSearchHighlight = () => {
      searchResults.forEach((item, index) => {
        item.classList.toggle('search-highlight', index === currentIndex);
      });
      
      if (searchResults[currentIndex]) {
        searchResults[currentIndex].scrollIntoView({ block: 'nearest' });
      }
    };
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
      if (search && search.value) {
        const ev = new Event('input');
        search.dispatchEvent(ev);
      }

      // 注入前后页导航
      const main = document.querySelector('main.content');
      if (main) {
        const idx = list.findIndex(it => it.link === current);
        if (idx !== -1) {
          const nav = document.createElement('nav');
          nav.className = 'page-nav';
          const prev = idx > 0 ? list[idx - 1] : null;
          const next = idx < list.length - 1 ? list[idx + 1] : null;
          
          if (prev) {
            const a = document.createElement('a');
            a.className = 'nav-link prev';
            a.href = prev.link;
            a.innerHTML = '<span>← 上一页</span><small>' + (prev.title || prev.link) + '</small>';
            nav.appendChild(a);
          }
          
          if (next) {
            const a = document.createElement('a');
            a.className = 'nav-link next';
            a.href = next.link;
            a.innerHTML = '<span>下一页 →</span><small>' + (next.title || next.link) + '</small>';
            nav.appendChild(a);
          }
          
          if (nav.children.length) {
            main.appendChild(nav);
          }
        }
      }
    }).catch(() => {});
  }
  
  // 页面增强功能
  function initializePageEnhancements() {
    // 给代码块添加复制按钮
    document.querySelectorAll('pre code').forEach((block, index) => {
      const button = document.createElement('button');
      button.className = 'copy-btn';
      button.innerHTML = '📋';
      button.title = '复制代码';
      button.onclick = () => copyToClipboard(block.textContent, button);
      
      const wrapper = document.createElement('div');
      wrapper.className = 'code-wrapper';
      block.parentNode.insertBefore(wrapper, block);
      wrapper.appendChild(block);
      wrapper.appendChild(button);
    });
    
    // 为表格添加响应式包装器
    document.querySelectorAll('table').forEach(table => {
      if (!table.parentNode.classList.contains('table-wrapper')) {
        const wrapper = document.createElement('div');
        wrapper.className = 'table-wrapper';
        table.parentNode.insertBefore(wrapper, table);
        wrapper.appendChild(table);
      }
    });
    
    // 图片懒加载和放大
    document.querySelectorAll('img').forEach(img => {
      img.addEventListener('click', () => {
        const modal = createImageModal(img.src, img.alt);
        document.body.appendChild(modal);
      });
      
      img.loading = 'lazy';
      img.style.cursor = 'pointer';
    });
  }
  
  // 滚动指示器
  function initializeScrollIndicator() {
    const indicator = document.createElement('div');
    indicator.className = 'scroll-indicator';
    document.body.appendChild(indicator);
    
    const progressBar = document.createElement('div');
    indicator.appendChild(progressBar);
    
    window.addEventListener('scroll', () => {
      const scrolled = (window.scrollY / (document.documentElement.scrollHeight - window.innerHeight)) * 100;
      progressBar.style.width = Math.min(scrolled, 100) + '%';
    });
  }
  
  // 返回顶部按钮
  function initializeBackToTop() {
    const button = document.createElement('button');
    button.className = 'back-to-top';
    button.title = '返回顶部';
    button.onclick = () => {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    };
    document.body.appendChild(button);
    
    window.addEventListener('scroll', () => {
      button.classList.toggle('visible', window.scrollY > 300);
    });
  }
  
  // 表格包装器初始化
  function initializeTableWrappers() {
    document.querySelectorAll('table:not(.table-wrapper table)').forEach(table => {
      const wrapper = document.createElement('div');
      wrapper.className = 'table-wrapper';
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    });
  }
  
  // 复制到剪贴板
  function copyToClipboard(text, button) {
    navigator.clipboard.writeText(text).then(() => {
      button.innerHTML = '✅';
      button.style.background = '#27ae60';
      setTimeout(() => {
        button.innerHTML = '📋';
        button.style.background = '';
      }, 2000);
    }).catch(() => {
      // 降级方案
      const textArea = document.createElement('textarea');
      textArea.value = text;
      document.body.appendChild(textArea);
      textArea.select();
      document.execCommand('copy');
      document.body.removeChild(textArea);
      
      button.innerHTML = '✅';
      setTimeout(() => {
        button.innerHTML = '📋';
      }, 2000);
    });
  }
  
  // 图片模态框
  function createImageModal(src, alt) {
    const modal = document.createElement('div');
    modal.className = 'image-modal';
    modal.innerHTML = `
      <div class="modal-backdrop">
        <div class="modal-content">
          <img src="${src}" alt="${alt}" />
          <button class="modal-close">×</button>
        </div>
      </div>
    `;
    
    modal.addEventListener('click', (e) => {
      if (e.target === modal || e.target.classList.contains('modal-backdrop') || e.target.classList.contains('modal-close')) {
        modal.remove();
      }
    });
    
    return modal;
  }
});
