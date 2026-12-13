// Read-only directory UI. The callback hands off identity/context, never history.
export function createCustomerExplorer({fetchJSON, onPredictor, onSelectionChange, document = globalThis.document}) {
  const el = id => document.querySelector(`#${id}`);
  let ready = false;
  let territories = [];
  let sourceHash = null;
  let selected = null;
  let searchVersion = 0;
  let profileVersion = 0;
  let territoryVersion = 0;
  let searchController = null;
  let profileController = null;
  let territoryController = null;
  let lastOffset = 0;
  let nextOffset = null;
  const limit = 20;

  function message(data) { return data.error?.message || 'Customer catalogue request failed.'; }
  async function request(url, controller) {
    const timer = setTimeout(() => controller.abort(), 10000);
    try { return await fetchJSON(url, {signal: controller.signal}); }
    finally { clearTimeout(timer); }
  }
  function syncHandoff() {
    el('customer-open-predictor').disabled = !selected || !['new', 'returning'].includes(el('customer-purchase-kind').value);
  }
  function clearProfile() {
    profileVersion += 1;
    profileController?.abort();
    profileController = null;
    selected = null;
    el('customer-profile').hidden = true;
    el('customer-profile-fields').replaceChildren();
    el('customer-purchase-kind').value = '';
    syncHandoff();
  }
  function criteriaChanged() {
    searchVersion += 1;
    searchController?.abort();
    searchController = null;
    clearProfile();
    el('customer-results').replaceChildren();
    el('customer-result-count').textContent = 'Search by exact ID or company name, or select a commercial territory.';
    nextOffset = null;
    lastOffset = 0;
    el('customer-next').disabled = true;
    el('customer-previous').disabled = true;
    el('customer-search-button').disabled = !ready;
    if (ready) el('customer-status').textContent = 'Search criteria changed. Run Search or choose a territory.';
  }
  async function loadTerritories() {
    const version = ++territoryVersion;
    territoryController?.abort();
    const controller = new AbortController();
    territoryController = controller;
    ready = false;
    criteriaChanged();
    el('customer-status').textContent = 'Loading read-only catalogue totals…';
    try {
      const {response, data} = await request('/api/customers/territories', controller);
      if (version !== territoryVersion) return;
      if (!response.ok) throw new Error(message(data));
      territories = data.items;
      sourceHash = data.source.sha256;
      el('customer-territory-totals').textContent = `${data.total_customers} catalogue customers; ${data.represented_territories} represented commercial territories; ${data.missing_territory_customers} customers without a territory.`;
      el('customer-territory-denominator').textContent = 'Every share uses all catalogue customers, including missing commercial_region. These are coded commercial territories, not countries or real-world mapped locations. No transaction or prediction metrics are shown.';
      const all = document.createElement('option');
      all.value = 'all'; all.textContent = 'All territories';
      el('customer-territory-filter').replaceChildren(all);
      el('customer-territory-list').replaceChildren();
      territories.forEach((item, index) => {
        const label = item.territory ?? 'Territory unavailable';
        const share = new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 2}).format(item.share);
        const option = document.createElement('option');
        option.value = String(index); option.textContent = `${label} (${item.customer_count})`;
        el('customer-territory-filter').append(option);
        const row = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'text-button';
        button.textContent = `${label}: ${item.customer_count} customers (${share})`;
        button.addEventListener('click', () => {
          el('customer-territory-filter').value = String(index);
          criteriaChanged();
          search();
        });
        const bar = document.createElement('meter');
        bar.min = 0; bar.max = 1; bar.value = item.share;
        bar.setAttribute('aria-label', `${label}: ${share} of all catalogue customers`);
        row.append(button, bar);
        el('customer-territory-list').append(row);
      });
      el('customer-territory-filter').value = 'all';
      ready = true;
      el('customer-search-button').disabled = false;
      el('customer-status').textContent = 'Catalogue ready. Geographic labels are fictionalized codes; the source snapshot date is unknown.';
    } catch (error) {
      if (version !== territoryVersion) return;
      territories = [];
      el('customer-territory-list').replaceChildren();
      el('customer-territory-filter').replaceChildren();
      el('customer-territory-totals').textContent = 'Territory totals unavailable.';
      el('customer-status').textContent = error.name === 'AbortError' ? 'Catalogue request canceled or timed out. Retry loading.' : error.message;
    } finally {
      if (version === territoryVersion) territoryController = null;
    }
  }
  async function search(offset = 0) {
    if (!ready) return;
    criteriaChanged();
    const version = searchVersion;
    const controller = new AbortController();
    searchController = controller;
    const params = new URLSearchParams({query: el('customer-query').value.trim(), limit: String(limit), offset: String(offset)});
    const filter = el('customer-territory-filter').value;
    if (filter !== 'all') {
      const item = territories[Number(filter)];
      if (!item) return;
      if (item.territory === null) params.set('missing_territory', 'true');
      else params.set('territory', item.territory);
    }
    el('customer-search-button').disabled = true;
    el('customer-status').textContent = 'Searching the catalogue…';
    try {
      const {response, data} = await request(`/api/customers?${params}`, controller);
      if (version !== searchVersion) return;
      if (!response.ok) throw new Error(message(data));
      if (data.source.sha256 !== sourceHash) throw new Error('Catalogue changed. Reload the directory before selecting a customer.');
      el('customer-results').replaceChildren();
      data.items.forEach(item => {
        const row = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'text-button';
        button.textContent = `${item.customer_id} — ${item.company_name ?? 'Company name unavailable'} — ${item.commercial_region ?? 'Territory unavailable'}`;
        button.addEventListener('click', () => selectCustomer(item.customer_id));
        row.append(button); el('customer-results').append(row);
      });
      lastOffset = data.offset;
      nextOffset = data.next_offset;
      el('customer-next').disabled = nextOffset === null;
      el('customer-previous').disabled = lastOffset === 0;
      el('customer-result-count').textContent = data.total_matches
        ? `${data.total_matches} matches; showing ${data.offset + 1}–${data.offset + data.items.length}.`
        : 'No results. Enter an exact ID, partial company name or a territory filter. An empty unfiltered search does not list the whole catalogue.';
      el('customer-status').textContent = 'Search complete. Select a result to inspect its verified catalogue fields.';
    } catch (error) {
      if (version !== searchVersion) return;
      el('customer-status').textContent = error.name === 'AbortError' ? 'Search canceled or timed out. Retry.' : error.message;
    } finally {
      if (version === searchVersion) { searchController = null; el('customer-search-button').disabled = false; }
    }
  }
  async function selectCustomer(identifier) {
    clearProfile();
    onSelectionChange?.();
    const version = profileVersion;
    const controller = new AbortController();
    profileController = controller;
    el('customer-status').textContent = 'Loading verified catalogue profile…';
    try {
      const {response, data} = await request(`/api/customers/${encodeURIComponent(identifier)}`, controller);
      if (version !== profileVersion) return;
      if (!response.ok) throw new Error(message(data));
      if (data.source.sha256 !== sourceHash) throw new Error('Catalogue changed. Reload the directory.');
      selected = structuredClone(data.customer);
      const labels = {customer_id: 'Customer identifier', company_name: 'Company name', commercial_region: 'Commercial territory (coded)',
        country_or_region: 'Country/region (coded)', municipality: 'Municipality (coded)', city: 'City (coded)',
        island: 'Island (coded)', postal_area: 'Postal area (coded)', customer_since_year: 'Registration year (not tenure)'};
      for (const [key, label] of Object.entries(labels)) {
        const term = document.createElement('dt'); term.textContent = label;
        const detail = document.createElement('dd'); detail.textContent = selected[key] ?? 'Unavailable';
        el('customer-profile-fields').append(term, detail);
      }
      el('customer-source-notes').textContent = data.source.notes.join(' ');
      el('customer-profile').hidden = false;
      el('customer-status').textContent = 'Choose explicitly whether this is a first or returning purchase before opening Predictor. Catalogue membership does not decide that.';
      syncHandoff();
    } catch (error) {
      if (version !== profileVersion) return;
      el('customer-status').textContent = error.name === 'AbortError' ? 'Profile request canceled or timed out. Retry.' : error.message;
    } finally {
      if (version === profileVersion) profileController = null;
    }
  }
  function handoff() {
    const kind = el('customer-purchase-kind').value;
    if (!selected || !['new', 'returning'].includes(kind)) return;
    onPredictor(structuredClone(selected), kind);
  }
  function initialize() {
    el('customer-search-form').addEventListener('submit', event => { event.preventDefault(); search(); });
    el('customer-query').addEventListener('input', criteriaChanged);
    el('customer-territory-filter').addEventListener('change', () => { criteriaChanged(); search(); });
    el('customer-next').addEventListener('click', () => { if (nextOffset !== null) search(nextOffset); });
    el('customer-previous').addEventListener('click', () => search(Math.max(0, lastOffset - limit)));
    el('customer-purchase-kind').addEventListener('change', syncHandoff);
    el('customer-open-predictor').addEventListener('click', handoff);
    el('customer-clear-selection').addEventListener('click', () => {
      clearProfile();
      onSelectionChange?.();
      el('customer-status').textContent = 'Explorer profile selection cleared. Any separately opened purchase context is shown in Predictor.';
    });
    el('customer-retry').addEventListener('click', loadTerritories);
    return loadTerritories();
  }
  return {initialize, loadTerritories, search, selectCustomer, criteriaChanged, handoff};
}
