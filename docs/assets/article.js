(() => {
  'use strict'
  const $ = (css, ctx = document) => ctx.querySelector(css)
  const $$ = (css, ctx = document) => [...ctx.querySelectorAll(css)]
  const root = document.documentElement
  const tr = (en, zh) => root.lang.startsWith('zh') ? zh : en
  const dark = $('.theme')
  const showTheme = () => dark.setAttribute('aria-pressed', String(root.dataset.theme === 'dark'))
  showTheme()
  dark.addEventListener('click', () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
    showTheme()
    try { localStorage.setItem('fx-scheme', root.dataset.theme) } catch {}
  })
  const small = window.matchMedia('(max-width:920px)')
  const toc = $('.guide')
  const summary = $('summary', toc)
  function adapt() {
    toc.open = !small.matches
    if (!small.matches) summary.tabIndex = -1
    else summary.removeAttribute('tabindex')
  }
  adapt()
  small.addEventListener('change', adapt)
  toc.addEventListener('click', event => {
    if (small.matches && event.target.closest('nav a')) toc.open = false
  })
  const anchors = $$('nav a', toc).map(link => ({link, target: document.getElementById(link.hash.slice(1))}))
  const progress = $('.progress')
  const other = $('.change')
  const base = other.getAttribute('href')
  const header = $('.mast')
  let pending = false
  let prev = ''
  function update() {
    pending = false
    const top = header.offsetHeight + 70
    const at = anchors.filter(a => a.target.getBoundingClientRect().top <= top).at(-1) || anchors[0]
    const max = root.scrollHeight - innerHeight
    const ratio = max <= 0 ? 0 : Math.max(0,Math.min(scrollY / max,1))
    progress.style.transform = 'scaleX(' + ratio.toFixed(5) + ')'
    const active = ratio >= .999 && max>0 ? anchors.at(-1) : at
    const id = active.target.id
    const go = base + (scrollY < 100 ? '' : '#' + id)
    if (other.getAttribute('href') !== go) other.setAttribute('href', go)
    if (prev === id) return
    for (const {link} of anchors) {
      if (link === active.link) link.setAttribute('aria-current','location')
      else link.removeAttribute('aria-current')
    }
    prev = id
  }
  function onChange() {
    if (!pending) requestAnimationFrame(update)
    pending = true
  }
  window.addEventListener('scroll', onChange, {passive:true})
  window.addEventListener('resize', onChange)
  document.fonts.ready.then(onChange)
  update()
  function textCopy(text) {
    const box = document.createElement('textarea')
    box.value = text
    box.readOnly = true
    box.style.cssText = 'position:fixed;opacity:0;top:0;left:0;'
    document.body.appendChild(box)
    box.select()
    const ok = document.execCommand('copy')
    box.remove()
    return ok
  }
  for (const btn of $$('.copy-code')) {
    const label = $('span',btn)
    label.setAttribute('aria-live','polite')
    const original = label.textContent
    let reset
    btn.addEventListener('click', async () => {
      const code = $('pre code',btn.closest('.snippet'))
      let copied = false
      try {
        await navigator.clipboard.writeText(code.textContent)
        copied = true
      } catch { try { copied = textCopy(code.textContent) } catch {} }
      if (!copied) {
        const selection = getSelection()
        selection.removeAllRanges()
        const range = document.createRange()
        range.selectNodeContents(code)
        selection.addRange(range)
      }
      label.textContent = copied ? tr('Copied','已复制') : tr('Selected','已选中')
      clearTimeout(reset)
      reset = setTimeout(() => label.textContent = original, 1600)
    })
  }
})()

;
(() => {
  const tr = (en, zh) => document.documentElement.lang.startsWith('zh') ? zh : en
  for (const demo of document.querySelectorAll('.join')) {
    function update() {
      const stateFirst = demo.querySelector('[name="order"]').checked
      const early = demo.querySelector('[value="early"]').checked
      demo.dataset.fast = String(early)
      demo.dataset.order = stateFirst ? 'state' : 'ids'
      let message
      if (stateFirst)
        message = tr('The state update finishes first. Both versions wait for the IDs and keep the buffers until publication finishes.', '这次 GPU 先更新完状态。两种写法都得等编号读回才能交付，也都要等交付完成才能复用缓冲区。')
      else if (early)
        message = tr('The client gets its token while the GPU is still updating state. The buffers stay in use until the update finishes.', 'GPU 还在更新状态时，客户端就能拿到 token。引擎要等状态更新完才能复用缓冲区。')
      else
        message = tr('The IDs are ready, but publication waits for the state update. The engine can reuse the buffers once publication finishes.', '编号已经到了主机内存。等 GPU 更新完状态以后，引擎才交付 token，随后就能复用缓冲区。')
      demo.querySelector('.explain').textContent = message
    }
    demo.addEventListener('change',update)
    update()
  }
})()
