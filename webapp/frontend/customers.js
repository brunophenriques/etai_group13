import {revealValue} from './motion.js';

export const money = new Intl.NumberFormat('en-GB', {style: 'currency', currency: 'EUR'});
export const readableDate = new Intl.DateTimeFormat('en-GB', {dateStyle: 'medium', timeZone: 'UTC'});
const byId = id => document.getElementById(id);
const showMoney = value => value == null ? '—' : money.format(value);
const showDate = value => readableDate.format(new Date(value));
const showProbability = new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 2});

function decisionText(forecast) {
  if (forecast?.status === 'incomplete') return 'Insufficient data';
  if (forecast?.status !== 'available') return 'Unavailable';
  return forecast.classification.decision ? 'Return predicted' : 'No return predicted';
}

function spendText(forecast) {
  if (forecast?.regression?.status === 'not_applicable') return 'Not applicable';
  if (forecast?.regression?.status === 'available') return showMoney(forecast.regression.conditional_spend_90d);
  return 'Unavailable';
}

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

export function createCustomerExplorer({fetchJSON, onPredictor}) {
  const profile = byId('customer-profile');
  const results = byId('customer-results');
  const more = byId('customer-more');
  const status = byId('customer-result-count');
  let version = 0;
  let next = null;
  let selected;
  let opener;
  let profileRequest;
  let searchTimer;
  let sortBy;
  let direction;

  async function search(start = 0) {
    clearTimeout(searchTimer);
    const token = ++version;
    const params = new URLSearchParams({history: 'observed', limit: '50', offset: String(start),
      query: byId('customer-query').value.trim()});
    const region = byId('customer-territory-filter').value;
    if (region !== 'all') params.set('territory', region);
    if (sortBy) {
      params.set('sort_by', sortBy);
      params.set('direction', direction);
    }
    more.disabled = true;
    byId('customer-retry').hidden = true;
    if (!start) {
      results.replaceChildren();
      status.textContent = 'Loading customers…';
      more.hidden = true;
    }
    try {
      const {response, data} = await fetchJSON(`/api/portfolio/customers?${params}`);
      if (token !== version) return;
      if (!response.ok) throw new Error();
      const fragment = document.createDocumentFragment();
      const forecastCells = new Map();
      for (const item of data.items) {
        const row = element('tr', '');
        row.className = 'row-entrance';
        row.style.setProperty('--row-delay', `${Math.min(fragment.childElementCount, 8) * 16}ms`);
        const button = element('button', item.company_name ?? `Customer ${item.customer_id}`);
        button.type = 'button';
        button.className = 'text-button row-link';
        button.setAttribute('aria-haspopup', 'dialog');
        button.addEventListener('click', () => selectCustomer(item.customer_id, button));
        const first = element('td', '');
        first.append(button);
        row.append(first);
        const regionCode = item.commercial_region?.match(/\bRG\d+/)?.[0];
        for (const [label, value] of [
          ['Region', regionCode ?? item.commercial_region ?? 'Region not recorded'],
          ['Purchases', item.history.purchase_count],
          ['Days since last purchase', item.history.demo_recency_days ?? '—'],
          ['Observed 365-day spend', showMoney(item.history.value_365d)],
        ]) {
          const cell = element('td', value);
          cell.dataset.label = label;
          if (label === 'Region' && item.commercial_region) cell.title = item.commercial_region;
          row.append(cell);
        }
        const resolved = Object.hasOwn(item, 'forecast');
        const decision = element('td', resolved ? decisionText(item.forecast) : 'Loading…');
        const spend = element('td', resolved ? spendText(item.forecast) : 'Loading…');
        decision.dataset.label = '90-day return decision';
        spend.dataset.label = 'Predicted spend if they return';
        if (!resolved) forecastCells.set(item.customer_id, {decision, spend});
        row.append(decision, spend);
        fragment.append(row);
      }
      results.append(fragment);
      next = data.next_offset;
      more.hidden = next === null;
      status.textContent = data.total_matches ? `${results.children.length} of ${data.total_matches} customers` :
        'No customers match these filters.';
      if (forecastCells.size) loadForecasts(params, forecastCells);
    } catch {
      if (token !== version) return;
      status.textContent = 'Could not load customers. Try again.';
      byId('customer-retry').hidden = false;
    } finally {
      if (token === version) more.disabled = false;
    }
  }

  async function loadForecasts(params, cells) {
    params.set('include_forecast', 'true');
    try {
      const {response, data} = await fetchJSON(`/api/portfolio/customers?${params}`, {signal: AbortSignal.timeout(30000)});
      if (!response.ok) throw new Error();
      for (const item of data.items) {
        const cell = cells.get(item.customer_id);
        if (!cell) continue;
        cell.decision.textContent = decisionText(item.forecast);
        cell.spend.textContent = spendText(item.forecast);
      }
    } catch {
      for (const {decision, spend} of cells.values()) {
        decision.textContent = 'Unavailable';
        spend.textContent = 'Unavailable';
      }
    }
  }

  async function selectCustomer(identifier, trigger, campaign = null) {
    profileRequest?.abort();
    const controller = new AbortController();
    profileRequest = controller;
    opener?.closest('tr')?.classList.remove('is-selected');
    opener = trigger;
    const row = opener?.closest('tr');
    row?.classList.add('is-selected');
    if (row && matchMedia('(min-width: 761px)').matches) {
      const heroBottom = document.querySelector('.customers-heading').getBoundingClientRect().bottom;
      // Preserve the banner when visible, but provide a tall panel if the
      // manager has scrolled down the directory.
      profile.style.setProperty('--profile-top', `${Math.max(12, Math.min(heroBottom + 14, innerHeight - 475))}px`);
    } else {
      profile.style.removeProperty('--profile-top');
    }
    selected = null;
    byId('customer-open-predictor').disabled = true;
    byId('customer-clear-selection').textContent = campaign ? 'Back to campaign' : 'Back to customers';
    byId('customer-profile-title').textContent = 'Loading customer…';
    byId('customer-profile-region').textContent = '';
    byId('customer-profile-fields').replaceChildren();
    byId('customer-purchases').replaceChildren();
    byId('customer-observed-return').textContent = '';
    byId('customer-forecast').hidden = true;
    byId('customer-campaign-evidence').hidden = true;
    if (!profile.open) {
      profile.hidden = false;
      profile.showModal();
    }
    byId('customer-clear-selection').focus({preventScroll: true});
    profile.scrollTop = 0;
    try {
      const {response, data} = await fetchJSON(`/api/portfolio/customers/${encodeURIComponent(identifier)}`, {signal: controller.signal});
      if (controller.signal.aborted) return;
      if (!response.ok) throw new Error();
      selected = data.customer;
      byId('customer-profile-title').textContent = selected.company_name ?? `Customer ${identifier}`;
      byId('customer-profile-region').textContent = selected.commercial_region ?? 'Region not recorded';
      const history = data.history;
      if (campaign && history) {
        const evidence = byId('customer-campaign-evidence');
        evidence.replaceChildren(element('strong', campaign.name), element('p', campaign.reason),
          element('p', campaign.action));
        evidence.hidden = false;
      }
      for (const [label, value] of [
        ['Purchases', history?.purchase_count ?? 0], ['Days since last purchase · 24 May', history?.demo_recency_days ?? '—'],
        ['Observed 365-day spend', showMoney(history?.value_365d)],
      ]) {
        const stat = element('div', '');
        stat.append(element('dt', label), element('dd', value));
        byId('customer-profile-fields').append(stat);
      }
      byId('customer-profile-fields').querySelectorAll('dd').forEach((value, index) => revealValue(value, index * 55));
      const forecast = data.forecast;
      if (forecast) {
        const reference = forecast.reference;
        byId('customer-forecast-reference').textContent = reference?.amount_paid != null && reference?.line_count != null
          ? `Order based on ${showDate(reference.source_date)} · ${showMoney(reference.amount_paid)} · ${reference.line_count} order lines.`
          : 'Enter the missing order or history details in Purchase Lab.';
        if (forecast.status === 'incomplete' && reference?.amount_paid != null && reference?.line_count != null) {
          byId('customer-forecast-reference').append(' Some purchase history needs review in Purchase Lab.');
        }
        const fields = byId('customer-forecast-fields');
        fields.replaceChildren();
        for (const [label, value] of [
          ['Return probability', forecast.classification ? showProbability.format(forecast.classification.probability) : 'Unavailable'],
          ['Decision', forecast.classification ? (forecast.classification.decision ? 'Return' : 'No return') : decisionText(forecast)],
          ['Spend if they return', spendText(forecast)],
        ]) {
          const stat = element('div', '');
          const display = element('dd', value);
          if (label === 'Decision') display.className = 'profile-decision';
          stat.append(element('dt', label), display);
          fields.append(stat);
        }
        byId('customer-forecast').hidden = false;
        fields.querySelectorAll('dd').forEach((value, index) => revealValue(value, index * 65));
      }
      const latest = data.purchases[0];
      if (latest?.observed_return != null) {
        byId('customer-observed-return').textContent =
          `Recorded outcome for ${showDate(latest.date)} · Returned within 90 days: ${latest.observed_return ? 'Yes' : 'No'}`;
      }
      for (const purchase of data.purchases) {
        const item = element('li', '');
        const place = element('div', '');
        place.append(element('time', showDate(purchase.date)));
        if (purchase.zone) place.append(element('small', purchase.zone));
        item.append(place, element('strong', showMoney(purchase.amount)));
        byId('customer-purchases').append(item);
      }
      byId('customer-open-predictor').disabled = !history;
    } catch {
      if (!controller.signal.aborted) byId('customer-profile-title').textContent = 'Could not load customer. Close and try again.';
    }
  }

  function initialize() {
    byId('customer-search-form').addEventListener('submit', event => { event.preventDefault(); search(); });
    byId('customer-query').addEventListener('input', () => {
      clearTimeout(searchTimer);
      ++version;
      more.disabled = true;
      searchTimer = setTimeout(() => search(), 230);
    });
    byId('customer-territory-filter').addEventListener('change', () => search());
    const headings = [...document.querySelectorAll('.sort-heading')];
    for (const heading of headings) {
      heading.addEventListener('click', () => {
        direction = sortBy === heading.dataset.sort && direction === 'desc' ? 'asc' : 'desc';
        sortBy = heading.dataset.sort;
        for (const candidate of headings) {
          const cell = candidate.closest('th');
          const arrow = candidate.querySelector('span');
          if (candidate === heading) {
            cell.setAttribute('aria-sort', direction === 'desc' ? 'descending' : 'ascending');
            arrow.textContent = direction === 'desc' ? '↓' : '↑';
          } else {
            cell.removeAttribute('aria-sort');
            arrow.textContent = '↕';
          }
        }
        search();
      });
    }
    more.addEventListener('click', () => { if (next !== null) search(next); });
    byId('customer-retry').addEventListener('click', () => search());
    byId('customer-clear-selection').addEventListener('click', () => profile.close());
    profile.addEventListener('close', () => {
      profileRequest?.abort();
      profile.hidden = true;
      opener?.closest('tr')?.classList.remove('is-selected');
      opener?.focus({preventScroll: true});
    });
    byId('customer-open-predictor').addEventListener('click', () => {
      if (!selected) return;
      profile.close();
      onPredictor(selected, 'returning');
    });
    return search();
  }

  function setRegions(regions) {
    const select = byId('customer-territory-filter');
    const previous = select.value;
    select.replaceChildren(new Option('All regions', 'all'));
    for (const region of regions) select.add(new Option(region ?? 'Region not recorded', region ?? ''));
    if ([...select.options].some(option => option.value === previous)) select.value = previous;
  }

  function filterRegion(region) {
    byId('customer-territory-filter').value = region ?? '';
    byId('customer-query').value = '';
    return search();
  }

  return {initialize, selectCustomer, filterRegion, setRegions};
}
