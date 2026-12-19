const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
const reveals = new WeakMap();
const counters = new WeakMap();

export function motionAllowed() {
  return !reducedMotion.matches;
}

export function revealValue(element, delay = 0) {
  if (!element) return;
  reveals.get(element)?.cancel();
  if (!motionAllowed() || !element.getClientRects().length) return;
  const animation = element.animate([
    {opacity: .45, transform: 'translateY(7px) scale(.96)'},
    {opacity: 1, transform: 'translateY(0) scale(1)'},
  ], {duration: 440, delay, easing: 'cubic-bezier(.16, 1, .3, 1)', fill: 'backwards'});
  reveals.set(element, animation);
}

// The actual total remains available in the DOM and to assistive technology
// throughout the decorative count-up. Predictions never display intermediate values.
export function animateCount(element, value, formatter) {
  counters.get(element)?.();
  element.textContent = value == null ? '—' : formatter.format(value);
  if (!motionAllowed() || !Number.isSafeInteger(value) || value <= 0 || !element.getClientRects().length) return;

  const counter = document.createElement('span');
  counter.className = 'metric-ticker';
  counter.setAttribute('aria-hidden', 'true');
  counter.textContent = formatter.format(0);
  element.after(counter);
  element.classList.add('metric-counting');
  const start = performance.now();
  let frame;
  const finish = () => {
    cancelAnimationFrame(frame);
    element.classList.remove('metric-counting');
    counter.remove();
    counters.delete(element);
  };
  counters.set(element, finish);

  function tick(now) {
    const progress = Math.min(1, (now - start) / 720);
    if (progress === 1 || !motionAllowed() || !element.isConnected) {
      finish();
      return;
    }
    const eased = 1 - (1 - progress) ** 3;
    counter.textContent = formatter.format(Math.round(value * eased));
    frame = requestAnimationFrame(tick);
  }
  frame = requestAnimationFrame(tick);
}

export function initializePointerMotion() {
  let artwork;
  let primaryButton;
  let queued;
  let frame;

  function resetArtwork() {
    if (!artwork) return;
    for (const property of ['--motion-x', '--motion-y', '--motion-turn']) artwork.style.removeProperty(property);
    artwork = null;
  }

  function resetButton() {
    if (!primaryButton) return;
    primaryButton.style.removeProperty('--button-x');
    primaryButton.style.removeProperty('--button-y');
    primaryButton = null;
  }

  function update() {
    frame = undefined;
    const event = queued;
    if (!motionAllowed() || !finePointer.matches || event.pointerType !== 'mouse') {
      resetArtwork();
      resetButton();
      return;
    }
    const target = event.target instanceof Element ? event.target : null;
    const nextArtwork = target?.closest('.brand-hero, .lab-heading, .campaign-hero, .atlas-card');
    const nextButton = target?.closest('.primary-button:not(:disabled)');
    if (artwork !== nextArtwork) resetArtwork();
    if (primaryButton !== nextButton) resetButton();
    artwork = nextArtwork;
    primaryButton = nextButton;

    if (artwork) {
      const bounds = artwork.getBoundingClientRect();
      const x = Math.max(-1, Math.min(1, 2 * (event.clientX - bounds.left) / bounds.width - 1));
      const y = Math.max(-1, Math.min(1, 2 * (event.clientY - bounds.top) / bounds.height - 1));
      artwork.style.setProperty('--motion-x', `${x * 9}px`);
      artwork.style.setProperty('--motion-y', `${y * 6}px`);
      artwork.style.setProperty('--motion-turn', `${x * 2.5}deg`);
    }
    if (primaryButton) {
      const bounds = primaryButton.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width - .5;
      const y = (event.clientY - bounds.top) / bounds.height - .5;
      primaryButton.style.setProperty('--button-x', `${x * 5}px`);
      primaryButton.style.setProperty('--button-y', `${y * 4}px`);
    }
  }

  document.addEventListener('pointermove', event => {
    queued = event;
    if (frame === undefined) frame = requestAnimationFrame(update);
  }, {passive: true});
  document.documentElement.addEventListener('pointerleave', () => {
    cancelAnimationFrame(frame);
    frame = undefined;
    resetArtwork();
    resetButton();
  });
  window.addEventListener('hashchange', () => {
    resetArtwork();
    resetButton();
  });
  reducedMotion.addEventListener('change', () => {
    if (!motionAllowed()) {
      resetArtwork();
      resetButton();
    }
  });
}
