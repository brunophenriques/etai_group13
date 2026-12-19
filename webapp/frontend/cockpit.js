import {createAtlas} from './atlas.js';
import {money, readableDate} from './customers.js';
import {animateCount, motionAllowed, revealValue} from './motion.js';

const el = id => document.getElementById(id);
const integer = new Intl.NumberFormat('en-GB');
const percent = new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 2});
const rules = {
  'win-back': 'Last purchase was more than 90 days before the snapshot.',
  'second-purchase': 'One recorded purchase in the 90 days before the snapshot.',
  retention: 'Active repeat customers in the upper quartile of recorded 365-day value.',
};

function node(tag, className = '', value = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}

function routeFor(campaign, region) {
  return `#campaigns/${campaign}${region ? `?region=${encodeURIComponent(region)}` : ''}`;
}

export function createCockpit({fetchJSON, customerExplorer}) {
  let overview;
  let activeRegion;
  let currentKey;
  let currentCampaign;
  let campaignRequest = 0;
  let searchTimer;
  let next = null;
  let selectedButton;
  const review = el('campaign-review');
  const catalogueTrigger = el('catalogue-metric-trigger');
  const catalogueDetail = el('catalogue-metric-detail');
  const atlas = createAtlas({
    select: el('map-region-select'),
    onSelect(region) {
      activeRegion = region;
      el('zone-detail').hidden = !region;
      if (!region) return;
      el('zone-title').textContent = region.region.split(':', 1)[0];
      el('zone-description').textContent = region.region.split(': ')[1] ?? '';
      el('zone-count').textContent = `${integer.format(region.customers)} customers · ${percent.format(region.share)}`;
      el('zone-campaigns').href = routeFor('win-back', region.region);
    },
  });

  function campaignCard(campaign) {
    const link = node('a', `atlas-card art-${campaign.id}`);
    link.href = routeFor(campaign.id);
    const art = node('div', 'atlas-card-art');
    art.setAttribute('aria-hidden', 'true');
    const copy = node('div', 'atlas-card-copy');
    const count = node('p', 'atlas-card-count');
    count.append(node('strong', '', campaign.customers == null ? '—' : integer.format(campaign.customers)),
      node('span', '', ' eligible customers'));
    copy.append(node('h3', '', campaign.name), count, node('p', 'atlas-card-action', campaign.action));
    const arrow = node('span', 'atlas-card-arrow', 'View campaign');
    link.append(art, copy, arrow);
    return link;
  }

  async function loadOverview() {
    const status = el('portfolio-status');
    status.textContent = 'Loading historical portfolio…';
    try {
      const {response, data} = await fetchJSON('/api/portfolio');
      if (!response.ok) throw new Error();
      overview = data;
      const snapshot = data.snapshot ? readableDate.format(new Date(data.snapshot)) : null;
      el('portfolio-date').textContent = snapshot ?? 'Unavailable';
      el('portfolio-date').dateTime = data.snapshot || '';
      el('customer-snapshot').textContent = snapshot ? `Recorded purchase history · ${snapshot}` : 'Recorded purchase history';
      animateCount(el('metric-catalogue'), data.catalogue_total, integer);
      animateCount(el('metric-history'), data.history_total, integer);
      catalogueTrigger.disabled = false;
      const coverage = data.history_total == null || !data.catalogue_total ? null : data.history_total / data.catalogue_total;
      el('catalogue-metric-summary').textContent = coverage == null ? 'Recorded purchase history is unavailable.' :
        `${integer.format(data.history_total)} customers have recorded purchases (${percent.format(coverage)} of the catalogue). ${integer.format(data.catalogue_total - data.history_total)} have no recorded purchases.`;
      el('catalogue-coverage-bar').style.width = coverage == null ? '0%' : `${100 * coverage}%`;
      const regions = data.regions.filter(row => row.region !== null);
      el('directory-total').textContent = data.history_total == null ? '—' : integer.format(data.history_total);
      const audienceDate = snapshot ? `Last available audience · ${snapshot}` : 'Campaign audience unavailable';
      for (const id of ['campaign-list-date', 'preview-campaign-date', 'campaign-audience-date']) {
        el(id).textContent = audienceDate;
      }
      const active = regions.filter(row => row.customers > 0);
      const missing = data.regions.find(row => row.region === null)?.customers ?? 0;
      el('region-remainder').textContent = `${active.length} regions with recorded purchases · ${regions.length - active.length} without · ${missing} customers without a recorded region.`;
      atlas.register(data.regions);
      customerExplorer.setRegions(data.regions.map(row => row.region));
      el('campaign-preview').replaceChildren(...data.campaigns.map(campaignCard));
      el('campaign-cards').replaceChildren(...data.campaigns.map(campaignCard));
      el('campaign-cards-status').textContent = data.snapshot ? '' : 'Campaign history unavailable.';
      status.textContent = data.snapshot ? '' : 'Recorded purchase history is unavailable.';
      syncRoute(location.hash);
    } catch {
      el('portfolio-date').textContent = 'Unavailable';
      catalogueTrigger.disabled = true;
      el('campaign-cards-status').textContent = 'Campaigns unavailable. Retry loading the Overview.';
      status.replaceChildren(node('span', '', 'Could not load the portfolio.'));
      const retry = node('button', 'text-button', 'Retry');
      retry.type = 'button';
      retry.addEventListener('click', loadOverview);
      status.append(retry);
    }
  }

  function syncRoute(hash) {
    if (!hash.startsWith('#campaigns') || !overview) return;
    const [path, query] = hash.slice(1).split('?');
    const [, id] = path.split('/');
    const campaign = overview.campaigns.find(item => item.id === id);
    el('campaign-cards').hidden = Boolean(campaign);
    el('campaign-detail').hidden = !campaign;
    el('campaigns-heading').hidden = Boolean(campaign);
    el('view-campaigns').setAttribute('aria-labelledby', campaign ? 'campaign-detail-title' : 'campaigns-title');
    if (!campaign) {
      ++campaignRequest;
      currentKey = undefined;
      return;
    }
    if (currentKey === hash) return;
    currentKey = hash;
    currentCampaign = campaign;
    const region = new URLSearchParams(query).get('region');
    const filter = el('campaign-zone');
    filter.replaceChildren(new Option('All regions', 'all'));
    for (const {region: name} of overview.regions) filter.add(new Option(name ?? 'Region not recorded', name ?? ''));
    filter.value = [...filter.options].some(option => option.value === region) ? region : 'all';
    el('campaign-query').value = '';
    el('campaign-detail-title').textContent = campaign.name;
    el('campaign-total').textContent = campaign.customers == null ? '—' : integer.format(campaign.customers);
    el('campaign-hero').className = `campaign-hero art-${campaign.id}`;
    el('campaign-action').textContent = campaign.action;
    el('campaign-rule').textContent = rules[campaign.id];
    el('win-back-priority').hidden = campaign.id !== 'win-back';
    const links = overview.campaigns.filter(item => item.id !== id).map(item => {
      const link = node('a', 'text-button', `${item.name} →`);
      link.href = routeFor(item.id);
      return link;
    });
    el('campaign-switcher').replaceChildren(...links);
    loadCampaign();
  }

  function customerSignal(item, campaign) {
    const history = item.history;
    if (campaign.id === 'retention') return money.format(history.value_365d);
    if (campaign.id === 'win-back') {
      const spend = history[el('campaign-priority').value];
      return spend == null ? 'Spend unavailable' : money.format(spend);
    }
    return history.observed_total_spend == null ? 'Spend unavailable' : money.format(history.observed_total_spend);
  }

  function showCampaignCustomer(item, button, campaign, scroll) {
    selectedButton?.setAttribute('aria-pressed', 'false');
    selectedButton = button;
    button.setAttribute('aria-pressed', 'true');
    const history = item.history;
    const name = item.company_name || `Customer ${item.customer_id}`;
    const heading = node('h3', '', name);
    heading.tabIndex = -1;
    const metadata = node('p', 'campaign-review-meta', item.commercial_region ?? 'Region not recorded');
    const evidence = node('div', 'campaign-review-evidence');
    if (campaign.id === 'retention') {
      const threshold = Number(overview.retention_threshold_eur);
      const spend = Number(history.value_365d);
      const meter = node('meter', 'campaign-spend-meter');
      meter.min = 0;
      meter.max = Math.max(spend, threshold, 1) * 1.15;
      meter.value = spend;
      meter.setAttribute('aria-label', 'Observed 365-day spend');
      meter.setAttribute('aria-valuetext', money.format(spend));
      const scale = node('div', 'campaign-spend-scale');
      scale.append(meter, node('span', 'campaign-threshold-marker'));
      scale.style.setProperty('--threshold', `${threshold / meter.max * 100}%`);
      evidence.append(node('p', 'review-display', money.format(spend)),
        node('p', '', 'Observed 365-day spend'), scale,
        node('p', '', `Eligibility threshold · ${money.format(threshold)}`),
        node('p', '', `${history.purchase_count} recorded orders · last order ${history.recency_days} days before the audience date`));
    } else {
      const steps = node('ol', 'campaign-timeline');
      const lastOrder = new Date(history.last_purchase);
      const audience = new Date(overview.snapshot);
      const winBack = campaign.id === 'win-back';
      const milestone = new Date(lastOrder);
      milestone.setUTCDate(milestone.getUTCDate() + 90);
      const dates = winBack ? [['Last order', lastOrder], ['90-day mark', milestone], ['Audience date', audience]]
        : [['Only recorded order', lastOrder], ['Review follow-up', audience]];
      for (const [label, date] of dates) {
        const step = node('li');
        step.append(node('strong', '', label), node('span', '', readableDate.format(date)));
        steps.append(step);
      }
      evidence.append(steps,
        node('p', 'review-display', `${integer.format(winBack ? history.recency_days - 90 : history.recency_days)} days`),
        node('p', '', winBack ? 'Beyond the 90-day mark' : 'Since the only recorded order'));
      if (!winBack && history.observed_total_spend != null) {
        evidence.append(node('p', 'first-order-value', `First recorded order · ${money.format(history.observed_total_spend)}`));
      }
    }
    if (campaign.id === 'win-back' || campaign.id === 'retention') {
      const moneyValue = value => value == null ? 'Unavailable' : money.format(value);
      const spend = node('dl', campaign.id === 'retention' ? 'campaign-spend-facts retention-spend-facts' : 'campaign-spend-facts');
      for (const [label, value] of [
        ['Total recorded spend', moneyValue(history.observed_total_spend)],
        ['Average order value', moneyValue(history.observed_average_spend)],
        ['Recorded orders', integer.format(history.purchase_count)],
      ]) {
        const stat = node('div');
        stat.append(node('dt', '', label), node('dd', '', value));
        spend.append(stat);
      }
      evidence.append(spend);
    }
    const action = node('p', 'campaign-recommended-action', campaign.action);
    const open = node('button', 'primary-button', 'View customer →');
    open.type = 'button';
    open.addEventListener('click', () => customerExplorer.selectCustomer(item.customer_id, open,
      {name: campaign.name, reason: item.reason, action: campaign.action}));
    review.replaceChildren(heading, metadata, evidence, action, open);
    review.hidden = false;
    revealValue(evidence.querySelector('.review-display'));
    if (scroll && matchMedia('(max-width: 760px)').matches) {
      heading.focus();
      review.scrollIntoView({block: 'nearest', behavior: motionAllowed() ? 'smooth' : 'auto'});
    }
  }

  async function loadCampaign(start = 0) {
    if (!currentCampaign || el('campaign-detail').hidden) return;
    clearTimeout(searchTimer);
    const version = ++campaignRequest;
    const campaign = currentCampaign;
    const status = el('campaign-status');
    const body = el('campaign-results');
    const more = el('campaign-more');
    el('campaign-retry').hidden = true;
    if (!start) {
      body.replaceChildren();
      selectedButton = undefined;
      review.hidden = true;
      more.hidden = true;
    }
    more.disabled = true;
    status.textContent = 'Loading eligible customers…';
    const query = new URLSearchParams({campaign: campaign.id, limit: '50', offset: String(start),
      query: el('campaign-query').value.trim()});
    const region = el('campaign-zone').value;
    if (region !== 'all') query.set('territory', region);
    if (campaign.id === 'win-back' || campaign.id === 'second-purchase') {
      query.set('sort_by', campaign.id === 'win-back' ? el('campaign-priority').value : 'observed_total_spend');
      query.set('direction', 'desc');
    }
    try {
      const {response, data} = await fetchJSON(`/api/portfolio/customers?${query}`);
      if (version !== campaignRequest) return;
      if (!response.ok) throw new Error();
      next = data.next_offset;
      for (const item of data.items) {
        const row = node('li');
        const button = node('button', 'campaign-customer');
        button.type = 'button';
        button.setAttribute('aria-pressed', 'false');
        button.append(node('strong', '', item.company_name || `Customer ${item.customer_id}`),
          node('span', 'campaign-customer-signal', customerSignal(item, campaign)),
          node('small', '', campaign.id === 'retention' ? 'Recorded 365-day spend'
            : campaign.id === 'win-back'
              ? `${integer.format(item.history.purchase_count)} orders · ${integer.format(item.history.recency_days)} days since last order`
              : `${integer.format(item.history.recency_days)} days since first recorded order`));
        button.addEventListener('click', () => showCampaignCustomer(item, button, campaign, true));
        row.append(button);
        body.append(row);
        if (!selectedButton) showCampaignCustomer(item, button, campaign, false);
      }
      more.hidden = next === null;
      more.disabled = false;
      status.textContent = data.total_matches ?
        `${integer.format(body.children.length)} of ${integer.format(data.total_matches)} eligible customers` :
        'No eligible customers match these filters.';
    } catch {
      if (version === campaignRequest) {
        status.textContent = 'Could not load this campaign. Try again.';
        el('campaign-retry').hidden = false;
        more.hidden = true;
      }
    }
  }

  function initialize() {
    function closeCatalogueDetail() {
      catalogueDetail.hidden = true;
      catalogueTrigger.setAttribute('aria-expanded', 'false');
    }
    catalogueTrigger.addEventListener('click', () => {
      const open = catalogueDetail.hidden;
      catalogueDetail.hidden = !open;
      catalogueTrigger.setAttribute('aria-expanded', String(open));
    });
    document.addEventListener('click', event => {
      if (!catalogueDetail.hidden && !catalogueDetail.contains(event.target) && !catalogueTrigger.contains(event.target)) closeCatalogueDetail();
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && !catalogueDetail.hidden) {
        closeCatalogueDetail();
        catalogueTrigger.focus();
      }
    });
    window.addEventListener('hashchange', closeCatalogueDetail);
    for (const link of [el('metric-history').closest('a'), catalogueDetail.querySelector('a')]) {
      link.addEventListener('click', () => customerExplorer.filterRegion('all'));
    }
    el('zone-customers').addEventListener('click', () => customerExplorer.filterRegion(activeRegion.region));
    el('campaign-filters').addEventListener('submit', event => { event.preventDefault(); loadCampaign(); });
    el('campaign-query').addEventListener('input', () => {
      clearTimeout(searchTimer);
      ++campaignRequest;
      el('campaign-more').disabled = true;
      searchTimer = setTimeout(() => loadCampaign(), 230);
    });
    el('campaign-zone').addEventListener('change', () => loadCampaign());
    el('campaign-priority').addEventListener('change', () => loadCampaign());
    el('campaign-more').addEventListener('click', () => { if (next !== null) loadCampaign(next); });
    el('campaign-retry').addEventListener('click', () => loadCampaign());
    return loadOverview();
  }

  return {initialize, syncRoute};
}
