import {motionAllowed} from './motion.js';

// A fictional coastline and generated region boundaries. No geographic coordinates.
const width = 1200;
const height = 510;
const outline = [
  [65,253],[107,230],[124,202],[166,196],[153,164],[202,166],[223,144],
  [226,110],[277,104],[296,84],[329,95],[353,129],[383,110],[388,81],
  [427,59],[466,72],[491,45],[520,64],[538,53],[574,78],[568,113],
  [616,132],[655,120],[682,155],[722,152],[750,126],[788,137],[810,102],
  [850,96],[879,115],[895,90],[939,66],[974,76],[1003,108],[1051,101],
  [1069,126],[1037,160],[1055,188],[1097,185],[1116,230],[1156,224],
  [1166,251],[1121,279],[1109,314],[1068,309],[1030,333],[1007,304],
  [971,322],[958,369],[926,384],[896,364],[865,382],[849,365],[824,381],
  [808,418],[775,432],[731,445],[702,419],[678,434],[657,412],[613,420],
  [587,398],[573,434],[529,459],[489,444],[463,467],[431,452],[425,415],
  [388,410],[364,373],[319,383],[290,372],[276,347],[235,353],[212,333],
  [163,343],[147,319],[114,320],[105,285],[82,286],[48,272],
];
const islands = [
  [[100,128],[122,109],[151,111],[158,130],[123,150],[99,145]],
  [[1130,102],[1154,76],[1174,84],[1170,111],[1147,118]],
  [[80,376],[92,362],[114,370],[108,385],[92,390]],
  [[196,411],[218,400],[239,409],[243,423],[218,437],[195,430]],
  [[969,427],[1007,410],[1038,419],[1072,394],[1115,399],[1126,424],[1099,447],
    [1068,446],[1046,470],[1017,469],[981,450]],
  [[1149,354],[1161,344],[1179,354],[1174,369],[1154,370]],
];

function polygon(points) {
  const path = new Path2D();
  for (const [index, [x, y]] of points.entries()) {
    if (!index) path.moveTo(x, y); else path.lineTo(x, y);
  }
  path.closePath();
  return path;
}

// Keep distortion a function of position so neighboring boundaries still meet.
function dottedEdges(points, ripple) {
  const samples = [];
  for (const [index, a] of points.entries()) {
    const b = points[(index + 1) % points.length];
    const steps = Math.max(2, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 5));
    for (let j = 0; j < steps; j++) {
      const t = j / steps;
      const x = a[0] + (b[0] - a[0]) * t;
      const y = a[1] + (b[1] - a[1]) * t;
      samples.push([x + ripple * (Math.sin(x * .17 + y * .11) + Math.cos(y * .29)) / 2,
        y + ripple * (Math.cos(x * .1 - y * .18) + Math.sin(x * .33)) / 2]);
    }
  }
  return samples;
}

function halfPlane(points, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
  const distance = ([x, y]) => dx * (x - mx) + dy * (y - my);
  const clipped = [];
  for (const [index, p] of points.entries()) {
    const q = points[(index + 1) % points.length];
    const u = distance(p), v = distance(q);
    if (u <= 0) clipped.push(p);
    if ((u <= 0) !== (v <= 0)) {
      const t = u / (u - v);
      clipped.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
    }
  }
  return clipped;
}

function makeRegions(context, land, records) {
  const seeds = [[492,260], [1054,433]];
  const candidates = [];
  for (let y = 81; y < 452; y += 43) {
    for (let x = 89; x < 1140; x += 53) {
      const point = [x + 14 * Math.sin(x + y), y + 12 * Math.cos(x * y)];
      if (context.isPointInPath(land, ...point)) candidates.push(point);
    }
  }
  while (seeds.length < records.length) {
    const distance = point => Math.min(...seeds.map(seed => Math.hypot(point[0] - seed[0], point[1] - seed[1])));
    candidates.sort((a, b) => distance(a) - distance(b));
    seeds.push(candidates.pop());
  }
  return records.map((record, index) => {
    const seed = seeds[index];
    const border = seeds.reduce((points, other) => seed === other ? points : halfPlane(points, seed, other),
      [[0,0],[width,0],[width,height],[0,height]]);
    return {...record, seed, border: polygon(dottedEdges(border, 8))};
  });
}

export function createAtlas({select, onSelect}) {
  const canvas = document.querySelector('#zone-map canvas');
  const wrapper = canvas.parentElement;
  const popup = document.querySelector('#zone-detail');
  const hoverPreview = document.querySelector('#map-hover-preview');
  const hoverCount = new Intl.NumberFormat('en-GB');
  const hoverShare = new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 1});
  const ctx = canvas.getContext('2d');
  const land = new Path2D();
  for (const points of [outline, ...islands]) land.addPath(polygon(dottedEdges(points, 9)));

  let items = [];
  let active;
  let hover;
  let zoom = 1, panX = 0, panY = 0;
  let cameraFrame;
  let cameraTarget;
  let pointer;
  let box = {width: 1, height: 1};
  let view = {scaleX: 1, scaleY: 1, x: 0, y: 0};

  function draw() {
    if (!box.width || !box.height) return;
    const density = devicePixelRatio || 1;
    const fit = Math.min(box.width / width, box.height / height);
    // Fit the fictional atlas to the available panel. Picking uses the same
    // horizontal and vertical transforms as the drawing.
    const scaleX = Math.min(box.width / width, fit * 1.28) * zoom;
    const scaleY = Math.min(box.height / height, fit * 1.2) * zoom;
    view = {scaleX, scaleY, x: (box.width - width * scaleX) / 2 + panX,
      y: (box.height - height * scaleY) / 2 + panY};
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.fillStyle = '#a9cad5';
    ctx.fillRect(0, 0, box.width, box.height);
    ctx.translate(view.x, view.y);
    ctx.scale(view.scaleX, view.scaleY);
    // Faint graticule in the sea only, with subtle coastal depth rings.
    ctx.strokeStyle = '#a2c2cf';
    ctx.lineWidth = .45;
    ctx.beginPath();
    for (let x = -width; x <= width * 2; x += 55) { ctx.moveTo(x, -height); ctx.lineTo(x, height * 2); }
    for (let y = -height; y <= height * 2; y += 55) { ctx.moveTo(-width, y); ctx.lineTo(width * 2, y); }
    ctx.stroke();
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#bcd5dd';
    ctx.lineWidth = 7;
    ctx.stroke(land);
    ctx.strokeStyle = '#d9e7ea';
    ctx.lineWidth = 3;
    ctx.stroke(land);
    ctx.fillStyle = '#f3eee1';
    ctx.fill(land);
    ctx.save();
    ctx.clip(land);
    const largest = items[0]?.customers || 1;
    for (const row of items) {
      ctx.fillStyle = row === active ? '#f57931' : row === hover ? '#ffb68a' :
        row.customers ? `rgba(230,107,43,${.035 + .19 * Math.sqrt(row.customers / largest)})` : '#e5e6e3';
      ctx.fill(row.border);
      ctx.strokeStyle = '#66808d';
      ctx.lineWidth = .75;
      ctx.stroke(row.border);
    }
    ctx.restore();
    ctx.strokeStyle = '#456473';
    ctx.lineWidth = 1.15;
    ctx.stroke(land);
    ctx.setTransform(density, 0, 0, density, 0, 0);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const labels = zoom >= 1.6 ? items : items.slice(0, box.width < 600 ? 8 : 20);
    const font = Math.max(box.width < 600 ? 9 : 11, 12 * Math.min(view.scaleY, 1.2));
    ctx.font = `650 ${font}px "Segoe UI", sans-serif`;
    for (const row of new Set(active ? [...labels, active] : labels)) {
      const code = row.region.match(/\bRG\d+/)?.[0] ?? row.region;
      ctx.fillStyle = '#142d42';
      ctx.fillText(code, row.seed[0] * view.scaleX + view.x, row.seed[1] * view.scaleY + view.y);
    }
    if (active && !popup.hidden) {
      const x = active.seed[0] * view.scaleX + view.x;
      const y = active.seed[1] * view.scaleY + view.y;
      const left = Math.max(10, Math.min(box.width - popup.offsetWidth - 61, x + 13));
      const top = Math.max(60, Math.min(box.height - popup.offsetHeight - 38, y - 54));
      popup.style.left = `${left}px`;
      popup.style.top = `${top}px`;
    }
  }

  function resize() {
    stopCamera();
    box = wrapper.getBoundingClientRect();
    if (!box.width || !box.height) return;
    constrainPan();
    canvas.width = Math.round(box.width * (devicePixelRatio || 1));
    canvas.height = Math.round(box.height * (devicePixelRatio || 1));
    draw();
  }

  function register(records) {
    // Region geometry is initialized even when the Overview starts hidden.
    hoverPreview.hidden = true;
    delete hoverPreview.dataset.region;
    const geometry = document.createElement('canvas').getContext('2d');
    items = makeRegions(geometry, land, records.filter(row => row.region !== null));
    select.replaceChildren(new Option('Find a region', ''));
    for (const item of items) select.add(new Option(item.region, item.region));
    draw();
  }

  function choose(row) {
    hoverPreview.hidden = true;
    active = row;
    select.value = row?.region ?? '';
    onSelect(row);
    draw();
  }

  function hit(event) {
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left - view.x) / view.scaleX;
    const y = (event.clientY - bounds.top - view.y) / view.scaleY;
    ctx.save();
    ctx.resetTransform();
    const result = ctx.isPointInPath(land, x, y) && items.find(row => ctx.isPointInPath(row.border, x, y));
    ctx.restore();
    return result || undefined;
  }

  function setCamera(state) {
    zoom = state.zoom;
    panX = state.panX;
    panY = state.panY;
    canvas.classList.toggle('is-zoomed', zoom > 1);
    constrainPan();
    draw();
  }

  function stopCamera() {
    cancelAnimationFrame(cameraFrame);
    cameraFrame = undefined;
    cameraTarget = undefined;
  }

  function moveCamera(target) {
    stopCamera();
    hoverPreview.hidden = true;
    const maxX = box.width * (target.zoom - 1) / 2;
    const maxY = box.height * (target.zoom - 1) / 2;
    target.panX = Math.max(-maxX, Math.min(maxX, target.panX));
    target.panY = Math.max(-maxY, Math.min(maxY, target.panY));
    if (!motionAllowed()) {
      setCamera(target);
      return;
    }
    const from = {zoom, panX, panY};
    if (from.zoom === target.zoom && from.panX === target.panX && from.panY === target.panY) return;
    cameraTarget = target;
    const start = performance.now();
    function frame(now) {
      const progress = motionAllowed() ? Math.min(1, (now - start) / 230) : 1;
      const eased = 1 - (1 - progress) ** 3;
      setCamera({zoom: from.zoom + (target.zoom - from.zoom) * eased,
        panX: from.panX + (target.panX - from.panX) * eased,
        panY: from.panY + (target.panY - from.panY) * eased});
      if (progress < 1) cameraFrame = requestAnimationFrame(frame);
      else stopCamera();
    }
    cameraFrame = requestAnimationFrame(frame);
  }

  function alterZoom(multiplier, x = box.width / 2, y = box.height / 2) {
    const from = cameraTarget ?? {zoom, panX, panY};
    const updated = Math.max(1, Math.min(4, from.zoom * multiplier));
    const ratio = updated / from.zoom;
    moveCamera({zoom: updated,
      panX: (from.panX + box.width / 2 - x) * ratio - box.width / 2 + x,
      panY: (from.panY + box.height / 2 - y) * ratio - box.height / 2 + y});
  }

  function previewRegion(row, event) {
    if (!row || row === active || cameraTarget || event.pointerType !== 'mouse') {
      hoverPreview.hidden = true;
      return;
    }
    if (hoverPreview.dataset.region !== row.region) {
      hoverPreview.dataset.region = row.region;
      hoverPreview.querySelector('strong').textContent = row.region;
      hoverPreview.querySelector('span').textContent = `${hoverCount.format(row.customers)} customers · ${hoverShare.format(row.share)}`;
    }
    hoverPreview.hidden = false;
    const position = wrapper.getBoundingClientRect();
    const x = event.clientX - position.left, y = event.clientY - position.top;
    const left = Math.max(8, Math.min(box.width - hoverPreview.offsetWidth - 8, x + 14));
    const top = y + hoverPreview.offsetHeight + 20 < box.height ? y + 14 : y - hoverPreview.offsetHeight - 14;
    hoverPreview.style.left = `${left}px`;
    hoverPreview.style.top = `${Math.max(8, top)}px`;
  }

  function constrainPan() {
    const maxX = box.width * (zoom - 1) / 2;
    const maxY = box.height * (zoom - 1) / 2;
    panX = Math.max(-maxX, Math.min(maxX, panX));
    panY = Math.max(-maxY, Math.min(maxY, panY));
  }

  canvas.addEventListener('pointerdown', event => {
    stopCamera();
    hoverPreview.hidden = true;
    pointer = {id: event.pointerId, x: event.clientX, y: event.clientY, panX, panY, moved: false};
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (pointer?.id === event.pointerId) {
      const dx = event.clientX - pointer.x, dy = event.clientY - pointer.y;
      if (Math.hypot(dx, dy) > 5) pointer.moved = true;
      if (pointer.moved && zoom > 1) {
        panX = pointer.panX + dx;
        panY = pointer.panY + dy;
        constrainPan();
        draw();
      }
    } else {
      const target = hit(event);
      if (target !== hover) {
        hover = target;
        canvas.style.cursor = hover ? 'pointer' : zoom > 1 ? 'grab' : 'default';
        draw();
      }
      previewRegion(target, event);
    }
  });
  canvas.addEventListener('pointerup', event => {
    if (pointer?.id !== event.pointerId) return;
    if (!pointer.moved) choose(hit(event));
    pointer = undefined;
  });
  canvas.addEventListener('pointercancel', () => { pointer = undefined; hoverPreview.hidden = true; });
  canvas.addEventListener('pointerleave', () => { hover = undefined; hoverPreview.hidden = true; draw(); });
  canvas.addEventListener('dblclick', event => {
    if (hit(event)) alterZoom(1.3, event.offsetX, event.offsetY);
  });
  canvas.addEventListener('wheel', event => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    alterZoom(event.deltaY < 0 ? 1.12 : 1 / 1.12, event.offsetX, event.offsetY);
  }, {passive: false});
  document.querySelector('#map-zoom-in').addEventListener('click', () => alterZoom(1.3));
  document.querySelector('#map-zoom-out').addEventListener('click', () => alterZoom(1 / 1.3));
  document.querySelector('#map-reset').addEventListener('click', () => moveCamera({zoom: 1, panX: 0, panY: 0}));
  document.querySelector('#map-close-popup').addEventListener('click', () => { choose(); select.focus(); });
  select.addEventListener('change', () => choose(items.find(row => row.region === select.value)));
  new ResizeObserver(resize).observe(wrapper);
  return {register};
}
