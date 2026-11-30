// Beyond Feature Fidelity — project page interactions (no dependencies).
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches || /[?&]static\b/.test(location.search);
  if (reduce) document.documentElement.classList.add('static');

  // Main table, transcribed from the manuscript (same values as results.json).
  // Row order: Raw-Frozen, Recovered-Frozen, Raw-Adapted, Recovered-Adapted.
  const DATA = {"LLaVA-1.5":[[58.99,9.96,54.0,82.42,65.45,17.83,27.53,36.12,46.86],[58.82,9.57,49.01,80.91,64.62,17.29,27.38,36.14,45.69],[59.74,10.11,55.29,82.47,66.71,18.38,28.16,35.77,47.42],[59.67,9.97,54.74,82.18,66.53,18.28,27.71,35.12,46.92]],"Qwen2.5-VL":[[48.34,7.62,53.97,75.24,60.83,17.23,34.22,38.52,48.45],[47.48,6.82,48.62,74.73,57.5,13.72,33.84,37.82,46.59],[49.66,8.7,55.38,75.87,63.4,20.06,35.53,38.79,49.61],[49.84,8.17,55.82,76.17,62.97,18.43,35.24,39.05,49.28]],"Qwen3.5":[[54.1,10.87,60.29,83.18,68.63,20.24,39.49,41.47,62.79],[53.79,9.98,58.29,82.87,68.05,17.88,36.91,41.14,61.47],[54.72,11.17,60.84,83.14,69.59,21.46,40.44,42.22,63.3],[54.78,11.23,60.76,83.42,69.37,20.75,39.64,41.07,63.18]],"OneVision-2":[[19.76,10.11,32.77,77.16,23.36,11.3,34.44,24.88,46.77],[21.05,10.19,33.99,77.01,24.57,10.74,33.42,25.58,44.5],[20.93,10.44,35.64,77.84,26.05,12.32,35.8,26.55,47.71],[21.09,10.38,36.67,77.73,26.19,11.54,35.78,25.43,47.16]]};
  const MODELS = Object.keys(DATA);
  const BENCH = ['GQA', 'TextVQA', 'TallyQA', 'POPE', 'VQAv2', 'VizWiz', 'MMStar', 'BLINK', 'NaturalBench'];
  const COND = ['Raw-Frozen', 'Recovered-Frozen', 'Raw-Adapted', 'Recovered-Adapted'];
  const CVAR = ['--c-rf', '--c-recf', '--c-ra', '--c-reca'];
  const css = getComputedStyle(document.documentElement);
  const COL = CVAR.map(v => css.getPropertyValue(v).trim());
  const fmt = v => (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(v).toFixed(2);

  /* ---------- tooltip ---------- */
  const tip = $('#tip');
  const showTip = (html, x, y) => {
    tip.innerHTML = html; tip.classList.add('show');
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > innerHeight - 8) top = y - r.height - 14;
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  };
  const hideTip = () => tip.classList.remove('show');
  const bindTip = (el, html) => {
    el.addEventListener('mousemove', e => showTip(html(), e.clientX, e.clientY));
    el.addEventListener('mouseleave', hideTip);
    el.addEventListener('focus', () => { const r = el.getBoundingClientRect(); showTip(html(), r.right, r.bottom); });
    el.addEventListener('blur', hideTip);
  };

  /* ---------- segmented controls ---------- */
  const seg = (root, items, onPick, initial = 0) => {
    root.innerHTML = items.map((t, i) => `<button type="button" aria-pressed="${i === initial}">${t}</button>`).join('');
    $$('button', root).forEach((b, i) => b.addEventListener('click', () => {
      $$('button', root).forEach(x => x.setAttribute('aria-pressed', x === b));
      onPick(i);
    }));
  };

  /* ---------- dot plot: change vs Raw-Frozen ---------- */
  const DMIN = -6, DMAX = 4;
  const pct = v => ((Math.max(DMIN, Math.min(DMAX, v)) - DMIN) / (DMAX - DMIN)) * 100;
  const dp = $('#dotplot');
  let dpModel = MODELS[0];
  const buildDot = () => {
    let html = '<div class="dp-head"><span></span><span></span><span>Raw-Frozen</span></div>';
    BENCH.forEach((b, j) => {
      html += `<div class="dp-row"><span>${b}</span><div class="dp-track">`;
      for (let t = DMIN; t <= DMAX; t += 2) if (t !== 0) html += `<i class="grid" style="left:${pct(t)}%"></i>`;
      html += `<i class="span" data-j="${j}"></i><i class="zero" style="left:${pct(0)}%"></i>`;
      for (let k = 1; k < 4; k++) html += `<i class="dp-dot" tabindex="0" data-j="${j}" data-k="${k}" style="--c:${COL[k]};left:${pct(0)}%"></i>`;
      html += `</div><em data-base="${j}"></em></div>`;
    });
    html += '<div class="dp-axis"><span></span><div class="ticks">';
    for (let t = DMIN; t <= DMAX; t += 2) html += `<span style="left:${pct(t)}%">${t > 0 ? '+' + t : t === 0 ? '0' : '−' + -t}</span>`;
    html += '</div><span></span><div class="title">Δ vs. Raw-Frozen (percentage points)</div></div>';
    dp.innerHTML = html;
    $$('.dp-dot', dp).forEach(el => bindTip(el, () => {
      const j = +el.dataset.j, k = +el.dataset.k, r = DATA[dpModel];
      return `<b>${dpModel} · ${BENCH[j]}</b><br><span class="sw" style="background:${COL[k]}"></span>${COND[k]}: <b>${r[k][j].toFixed(2)}</b><br><span class="mut">Raw-Frozen ${r[0][j].toFixed(2)} · Δ ${fmt(r[k][j] - r[0][j])} pp</span>`;
    }));
  };
  const drawDot = () => {
    const r = DATA[dpModel];
    BENCH.forEach((_, j) => {
      const ds = [1, 2, 3].map(k => r[k][j] - r[0][j]);
      [1, 2, 3].forEach((k, i) => { $(`.dp-dot[data-j="${j}"][data-k="${k}"]`, dp).style.left = pct(ds[i]) + '%'; });
      const lo = Math.min(0, ...ds), hi = Math.max(0, ...ds), span = $(`.span[data-j="${j}"]`, dp);
      span.style.left = pct(lo) + '%'; span.style.width = (pct(hi) - pct(lo)) + '%';
      $(`[data-base="${j}"]`, dp).textContent = r[0][j].toFixed(2);
    });
    dp.setAttribute('aria-label', `${dpModel}: change versus Raw-Frozen. ` + BENCH.map((b, j) => `${b}: ` + [1, 2, 3].map(k => `${COND[k]} ${fmt(r[k][j] - r[0][j])}`).join(', ')).join('; '));
  };
  if (dp) { buildDot(); drawDot(); seg($('#model-tabs'), MODELS, i => { dpModel = MODELS[i]; drawDot(); }); }

  /* ---------- heatmap ---------- */
  const heat = $('#heat');
  const NEG = css.getPropertyValue('--neg').trim(), POS = css.getPropertyValue('--pos').trim();
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const MID = [42, 33, 64];
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const DESC = { '1,0': 'Recovered-Frozen − Raw-Frozen: does a clean-trained readout benefit from recovery?', '3,1': 'Recovered-Adapted − Recovered-Frozen: same recovered features, adapted readout.', '3,2': 'Recovered-Adapted − Raw-Adapted: does recovery still help once the readout adapts?' };
  const drawHeat = (pair) => {
    const [a, b] = pair.split(',').map(Number);
    const diffs = MODELS.map(m => BENCH.map((_, j) => DATA[m][a][j] - DATA[m][b][j]));
    const max = Math.max(...diffs.flat().map(Math.abs)) || 1;
    if (!heat.childElementCount) {
      let html = '<div class="h" role="columnheader"></div>' + BENCH.map(n => `<div class="h" role="columnheader">${n}</div>`).join('');
      MODELS.forEach((m, i) => { html += `<div class="r" role="rowheader">${m}</div>` + BENCH.map((_, j) => `<div class="c" role="cell" tabindex="0" data-i="${i}" data-j="${j}"></div>`).join(''); });
      heat.innerHTML = html;
    }
    let up = 0;
    $$('.c', heat).forEach(el => {
      const i = +el.dataset.i, j = +el.dataset.j, v = diffs[i][j];
      if (v > 0) up++;
      const t = Math.min(1, Math.abs(v) / max) ** .75;
      const rgb = mix(MID, hex(v >= 0 ? POS : NEG), t);
      el.style.background = `rgb(${rgb})`;
      el.style.color = t > .25 ? '#fff' : '#c9bfe0';
      el.textContent = fmt(v);
      el.dataset.tip = `<b>${MODELS[i]} · ${BENCH[j]}</b><br>${COND[a]} ${DATA[MODELS[i]][a][j].toFixed(2)}<br>${COND[b]} ${DATA[MODELS[i]][b][j].toFixed(2)}<br><span class="mut">Δ ${fmt(v)} pp</span>`;
    });
    $('#heat-count').textContent = `${up} / 36 pairs improve`;
    $('#heat-desc').textContent = DESC[pair];
  };
  if (heat) {
    drawHeat('3,1');
    heat.addEventListener('mousemove', e => { const c = e.target.closest('.c'); c ? showTip(c.dataset.tip, e.clientX, e.clientY) : hideTip(); });
    heat.addEventListener('mouseleave', hideTip);
    heat.addEventListener('focusin', e => { const c = e.target.closest('.c'); if (c) { const r = c.getBoundingClientRect(); showTip(c.dataset.tip, r.right, r.bottom); } });
    heat.addEventListener('focusout', hideTip);
    $$('#contrast-tabs button').forEach(b => b.addEventListener('click', () => {
      $$('#contrast-tabs button').forEach(x => x.setAttribute('aria-pressed', x === b));
      drawHeat(b.dataset.pair);
    }));
  }

  /* ---------- main table ---------- */
  const tbl = $('#table');
  const drawTable = (m) => {
    const r = DATA[m];
    const rank = BENCH.map((_, j) => [...r.map(x => x[j])].sort((p, q) => q - p));
    let h = `<table><caption>${m}: benchmark scores (%) by condition</caption><thead><tr><th>Condition</th>${BENCH.map(b => `<th>${b}</th>`).join('')}</tr></thead><tbody>`;
    r.forEach((row, k) => {
      h += `<tr><th scope="row"><i style="--c:${COL[k]}"></i>${COND[k]}</th>` + row.map((v, j) => `<td class="${v === rank[j][0] ? 'best' : v === rank[j][1] ? 'second' : ''}">${v.toFixed(2)}</td>`).join('') + '</tr>';
    });
    tbl.innerHTML = h + '</tbody></table>';
  };
  if (tbl) { drawTable(MODELS[0]); seg($('#table-tabs'), MODELS, i => drawTable(MODELS[i])); }

  /* ---------- 2x2 matrix ---------- */
  const matrix = $('#matrix');
  const cbtn = $$('.contrast');
  const focus = (btn) => {
    const on = btn && btn.getAttribute('aria-pressed') !== 'true';
    cbtn.forEach(b => { b.classList.toggle('on', b === btn && on); b.setAttribute('aria-pressed', b === btn && on); });
    matrix.classList.toggle('focus', !!on);
    const ks = on ? btn.dataset.pair.split(',') : [];
    $$('.cell', matrix).forEach(c => c.classList.toggle('hl', ks.includes(c.dataset.k)));
  };
  cbtn.forEach(b => {
    b.addEventListener('click', () => focus(b));
    b.addEventListener('mouseenter', () => { if (!cbtn.some(x => x.classList.contains('on'))) { matrix.classList.add('focus'); const ks = b.dataset.pair.split(','); $$('.cell', matrix).forEach(c => c.classList.toggle('hl', ks.includes(c.dataset.k))); } });
    b.addEventListener('mouseleave', () => { if (!cbtn.some(x => x.classList.contains('on'))) { matrix.classList.remove('focus'); $$('.cell', matrix).forEach(c => c.classList.remove('hl')); } });
  });

  /* ---------- 36-pair bars ---------- */
  $$('.bar36').forEach(el => { const n = +el.dataset.on; el.innerHTML = Array.from({ length: 36 }, (_, i) => `<i class="${i < n ? 'on' : ''}"></i>`).join(''); });

  /* ---------- copy buttons ---------- */
  $$('.copy').forEach(b => b.addEventListener('click', async () => {
    const text = $('#' + b.dataset.copy).innerText.replace(/ /g, ' ');
    try { await navigator.clipboard.writeText(text); } catch {
      const t = document.createElement('textarea'); t.value = text; document.body.append(t); t.select(); document.execCommand('copy'); t.remove();
    }
    b.textContent = 'Copied ✓'; b.classList.add('done');
    setTimeout(() => { b.textContent = 'Copy'; b.classList.remove('done'); }, 1800);
  }));

  /* ---------- lightbox ---------- */
  const lb = $('#lb');
  if (lb && lb.showModal) {
    $$('[data-lightbox]').forEach(a => a.addEventListener('click', e => {
      e.preventDefault(); const img = $('img', a);
      $('img', lb).src = a.href; $('img', lb).alt = img.alt; lb.showModal();
    }));
    lb.addEventListener('click', () => lb.close());
  }

  /* ---------- nav state, progress, scroll-spy ---------- */
  const nav = $('.site-header'), bar = $('.progress');
  const links = $$('.site-nav a');
  const secs = links.map(a => $(a.getAttribute('href')));
  const onScroll = () => {
    const y = scrollY, h = document.documentElement.scrollHeight - innerHeight;
    nav.classList.toggle('scrolled', y > 8);
    bar.style.transform = `scaleX(${h > 0 ? y / h : 0})`;
    let cur = -1; secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) cur = i; });
    links.forEach((a, i) => a.classList.toggle('active', i === cur));
  };
  addEventListener('scroll', onScroll, { passive: true }); onScroll();

  /* ---------- reveal + counters ---------- */
  const count = (el) => {
    const end = +el.dataset.count; if (reduce) { el.textContent = end; return; }
    const t0 = performance.now(), d = 1100;
    const step = (t) => { const p = Math.min(1, (t - t0) / d); el.textContent = Math.round(end * (1 - (1 - p) ** 3)); if (p < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  };
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (!e.isIntersecting) return;
      e.target.classList.add('in'); $$('[data-count]', e.target).forEach(count); io.unobserve(e.target);
    }), { rootMargin: '0px 0px -8% 0px', threshold: .08 });
    $$('.reveal').forEach(el => io.observe(el));
  } else $$('.reveal').forEach(el => el.classList.add('in'));

  /* ---------- hero: token field that "recovers" near the cursor ---------- */
  const cv = $('#tokens');
  if (cv && cv.getContext) {
    const ctx = cv.getContext('2d');
    const PAL = [[147, 116, 232], [196, 176, 255], [231, 163, 255], [120, 92, 200], [172, 150, 245]];
    let W, H, dpr, cells = [], mx = -1e4, my = -1e4, raf, visible = true;
    const S = 22, G = 6;
    const resize = () => {
      dpr = Math.min(2, devicePixelRatio || 1);
      const r = cv.getBoundingClientRect(); W = r.width; H = r.height;
      cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      cells = [];
      for (let y = 0; y < H + S; y += S + G) for (let x = 0; x < W + S; x += S + G) {
        const clean = PAL[(Math.floor(x / (S + G)) + Math.floor(y / (S + G))) % PAL.length];
        cells.push({ x, y, clean, ph: Math.random() * 6.28, sp: .4 + Math.random() * .8, n: Math.random() });
      }
    };
    const draw = (t) => {
      ctx.clearRect(0, 0, W, H);
      // with no pointer, a lens drifts slowly across the field
      const auto = mx < -1e3, tt = t * .00012;
      const lx = auto ? W * (.5 + .36 * Math.sin(tt * 1.7)) : mx, ly = auto ? H * (.42 + .26 * Math.sin(tt * 2.3 + 1)) : my;
      for (const c of cells) {
        const dx = c.x + S / 2 - lx, dy = c.y + S / 2 - ly;
        const near = Math.exp(-(dx * dx + dy * dy) / (2 * 170 * 170)); // 1 near cursor
        const noise = (1 - near) * (.5 + .5 * Math.sin(t * .001 * c.sp + c.ph));
        const col = c.clean.map(v => Math.round(v * (1 - noise * .55) + 40 * c.n * noise));
        ctx.globalAlpha = .05 + .5 * near + .07 * (1 - noise);
        ctx.fillStyle = `rgb(${col})`;
        ctx.shadowColor = near > .3 ? 'rgba(196,176,255,.8)' : 'transparent';
        ctx.shadowBlur = 14 * near;
        const s = S * (.78 + .22 * near);
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(c.x + (S - s) / 2, c.y + (S - s) / 2, s, s, 5) : ctx.rect(c.x, c.y, s, s);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (!reduce && visible) raf = requestAnimationFrame(draw);
    };
    resize(); draw(0);
    addEventListener('resize', () => { resize(); if (reduce) draw(0); });
    cv.parentElement.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); mx = e.clientX - r.left; my = e.clientY - r.top; if (reduce) draw(0); });
    cv.parentElement.addEventListener('pointerleave', () => { mx = my = -1e4; });
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible && !reduce) { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); } }).observe(cv);
  }
})();
