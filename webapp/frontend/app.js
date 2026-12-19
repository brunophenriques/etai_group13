// UI envelopes and presentation only. All inference uses the saved backend pipeline.
import {createCustomerExplorer} from './customers.js';
import {createCockpit} from './cockpit.js';
import {initializePointerMotion, motionAllowed, revealValue} from './motion.js';
const form = document.querySelector('#purchase-form');
const submit = document.querySelector('#submit-purchase');
const summary = document.querySelector('#form-errors');
let pendingPrediction = null;
let requestVersion = 0;
let lastSuccessfulPrediction = null;
let pendingExplanation = null;
let explanationVersion = 0;
let scenarioVersion = 0;
let scenarioBaseline = null;
let scenarioOptions = null;
let pendingScenario = null;
let catalogueContext = null;
let historyIdentity = null;
let historyRequest = null;
let historyPreparedFor = null;
const scenarioFactors = new Map();

const purchaseFields = [
  ['gross_amount', 'Gross amount', 'EUR'], ['net_amount', 'Net amount', 'EUR'],
  ['tax_amount', 'Tax amount', 'EUR'], ['shipping_amount', 'Shipping amount', 'EUR'],
  ['global_discount', 'Global discount', 'EUR'], ['line_discount', 'Line discount', 'EUR'],
  ['cost', 'Purchase cost', 'EUR'], ['invoice_count', 'Invoice count', 'count'],
  ['salesperson', 'Salesperson', 'text'], ['commercial_zone', 'Commercial zone', 'text'],
  ['transport_method', 'Transport method', 'text'], ['warehouse', 'Warehouse', 'text'],
  ['document_series', 'Document series', 'text'],
];
const historyFields = [
  ['recency_days', 'Days since previous purchase', 'days'], ['tenure_days', 'Customer tenure', 'days'],
  ['prior_count', 'Prior purchase count', 'count'], ['prior_total', 'Prior total spend', 'EUR'],
  ['prior_mean', 'Prior mean purchase value', 'EUR'], ['prior_std', 'Prior purchase value deviation', 'EUR'],
  ['prior_min', 'Prior minimum purchase value', 'EUR'], ['prior_max', 'Prior maximum purchase value', 'EUR'],
  ['prior_mean_gap', 'Prior mean purchase gap', 'days'], ['prior_std_gap', 'Prior purchase gap deviation', 'days'],
  ['count_30d', 'Prior purchases · 30 days', 'count'], ['spend_30d', 'Prior spend · 30 days', 'EUR'],
  ['count_90d', 'Prior purchases · 90 days', 'count'], ['spend_90d', 'Prior spend · 90 days', 'EUR'],
  ['count_180d', 'Prior purchases · 180 days', 'count'], ['spend_180d', 'Prior spend · 180 days', 'EUR'],
  ['count_365d', 'Prior purchases · 365 days', 'count'], ['spend_365d', 'Prior spend · 365 days', 'EUR'],
];

function addFields(container, group, fields) {
  for (const [key, title, kind] of fields) {
    const label = document.createElement('label');
    label.className = 'field';
    label.append(document.createTextNode(title));
    const note = document.createElement('span');
    note.className = 'required-note';
    note.textContent = `Optional${kind === 'EUR' ? ' · EUR' : kind === 'days' ? ' · days' : ''}`;
    const input = document.createElement('input');
    input.name = `${group}.${key}`;
    input.type = kind === 'text' ? 'text' : 'number';
    if (kind === 'text') input.maxLength = 80;
    else {
      input.min = key === 'invoice_count' ? '1' : '0';
      input.step = kind === 'count' ? '1' : (kind === 'days' || group === 'history') ? 'any' : '0.01';
      input.inputMode = kind === 'count' ? 'numeric' : 'decimal';
    }
    input.placeholder = 'Not provided';
    label.append(note, input);
    container.append(label);
  }
}
addFields(document.querySelector('#purchase-advanced'), 'purchase', purchaseFields);
addFields(document.querySelector('#history-advanced'), 'history', historyFields);
for (const input of form.querySelectorAll('input, select')) {
  input.id ||= `field-${input.name.replaceAll('.', '-')}${input.type === 'radio' ? `-${input.value}` : ''}`;
}

function customerMode() { return form.elements.namedItem('customer.kind').value; }
function field(name) { return form.elements.namedItem(name); }
function setBusy(busy) {
  submit.disabled = busy;
  form.setAttribute('aria-busy', String(busy));
  submit.firstChild.textContent = busy ? 'Running prediction…' : 'Run prediction';
}
function clearErrors() {
  summary.hidden = true;
  summary.replaceChildren();
  form.querySelectorAll('.field-error').forEach(element => element.remove());
  form.querySelectorAll('[aria-invalid]').forEach(element => {
    element.removeAttribute('aria-invalid');
    const described = (element.getAttribute('aria-describedby') || '').split(' ').filter(id => !id.startsWith('error-'));
    if (described.length) element.setAttribute('aria-describedby', described.join(' '));
    else element.removeAttribute('aria-describedby');
  });
}
function showErrors(message, fields = {}) {
  clearErrors();
  const heading = document.createElement('strong');
  heading.textContent = message;
  summary.append(heading);
  const list = document.createElement('ul');
  for (const [name, text] of Object.entries(fields)) {
    const input = field(name);
    const item = document.createElement('li');
    const label = input?.closest?.('label');
    const title = label?.firstChild?.textContent?.trim() || 'Purchase details';
    item.textContent = `${title} — ${text}`;
    list.append(item);
    if (input instanceof HTMLElement) {
      const error = document.createElement('span');
      error.id = `error-${input.id}`;
      error.className = 'field-error';
      error.textContent = text;
      input.setAttribute('aria-invalid', 'true');
      input.setAttribute('aria-describedby', `${input.getAttribute('aria-describedby') || ''} ${error.id}`.trim());
      (input.closest('.field') || input.parentElement).append(error);
      const details = input.closest('details');
      if (details) details.open = true;
    }
  }
  if (list.childElementCount) summary.append(list);
  summary.hidden = false;
  summary.focus();
}
function setResult(title, message) {
  document.querySelector('#result-title').textContent = title;
  document.querySelector('#result-message').textContent = message;
}
function resetResult() {
  const tools = document.querySelector('#prediction-tools');
  if (tools) tools.hidden = true;
  document.querySelector('#probability-value').textContent = '—';
  document.querySelector('#decision-value').textContent = '—';
  document.querySelector('#spend-value').textContent = '-';
  document.querySelector('#spend-note').textContent = 'Awaiting a model prediction';
  document.querySelector('#threshold-note').textContent = 'Saved decision threshold will be used';
  document.querySelector('#probability-note').textContent = 'Awaiting a model prediction';
  document.querySelector('#prediction-gauge').hidden = true;
  document.querySelector('#prediction-diagnostics').replaceChildren();
  setResult('Ready for a purchase', 'Enter the order details to see a prediction.');
}
function renderProbabilityGauge(gauge, probability, threshold) {
  const percent = new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 2});
  gauge.style.setProperty('--gauge-probability', String(probability));
  gauge.style.setProperty('--gauge-threshold', `${100 * threshold}%`);
  gauge.querySelector('.probability-threshold-label').textContent = `${percent.format(threshold)} threshold`;
  gauge.setAttribute('aria-label', `Return probability ${percent.format(probability)}, decision threshold ${percent.format(threshold)}`);
  gauge.hidden = false;
}
function renderPrediction(result) {
  const value = result.classification;
  if (value?.status !== 'available' || typeof value.probability !== 'number' || !Number.isFinite(value.probability)
      || value.probability < 0 || value.probability > 1 || typeof value.threshold !== 'number'
      || !Number.isFinite(value.threshold) || value.threshold < 0 || value.threshold > 1
      || typeof value.decision !== 'boolean' || value.decision !== (value.probability >= value.threshold)
      || typeof value.model_id !== 'string' || !value.model_id) {
    throw new Error('The server returned an invalid prediction contract. No values were displayed.');
  }
  document.querySelector('#probability-value').textContent = new Intl.NumberFormat('en-GB', {
    style: 'percent', maximumFractionDigits: 2,
  }).format(value.probability);
  document.querySelector('#probability-note').textContent = 'Model estimate · not a confidence interval';
  document.querySelector('#decision-value').textContent = value.decision ? 'Repeat purchase predicted' : 'No repeat purchase predicted';
  document.querySelector('#threshold-note').textContent = `Return expected at ${new Intl.NumberFormat('en-GB', {style: 'percent', maximumFractionDigits: 2}).format(value.threshold)} or higher`;
  const regression = result.regression;
  if (regression?.status === 'available' && value.decision && regression.currency === 'EUR'
      && Number.isFinite(regression.conditional_spend_90d) && regression.conditional_spend_90d >= 0) {
    document.querySelector('#spend-value').textContent = euro(regression.conditional_spend_90d);
    document.querySelector('#spend-note').textContent = 'Conditional on a repeat purchase';
  } else if (regression?.status === 'not_applicable' && !value.decision && regression.conditional_spend_90d == null) {
    document.querySelector('#spend-value').textContent = 'Not applicable';
    document.querySelector('#spend-note').textContent = 'No repeat purchase predicted';
  } else if (regression?.status === 'unavailable' && value.decision && regression.conditional_spend_90d == null) {
    document.querySelector('#spend-value').textContent = 'Unavailable';
    document.querySelector('#spend-note').textContent = 'Classification remains available';
  } else throw new Error('The server returned an invalid spending contract. No values were displayed.');
  renderProbabilityGauge(document.querySelector('#prediction-gauge'), value.probability, value.threshold);
  ['#probability-value', '#decision-value', '#spend-value'].forEach((selector, index) => {
    revealValue(document.querySelector(selector), index * 75);
  });
  setResult('Prediction complete', 'An estimate for the 90 days after this purchase.');
}
const mandatoryHistory = new Set(['tenure_days', 'prior_count', 'prior_total',
  'count_30d', 'spend_30d', 'count_90d', 'spend_90d',
  'count_180d', 'spend_180d', 'count_365d', 'spend_365d']);
function syncCustomerIdentity() {
  // History belongs to a purchase mode and identity, never to the form itself.
  const identity = JSON.stringify([customerMode(), customerMode() === 'returning'
    ? field('customer.customer_id').value.trim() : null]);
  if (historyIdentity !== null && historyIdentity !== identity) {
    document.querySelectorAll('#manual-history input').forEach(input => { input.value = ''; });
    field('history.source').value = 'not_provided';
    clearCatalogueContext();
  }
  historyIdentity = identity;
}
function syncContext() {
  syncCustomerIdentity();
  const returning = customerMode() === 'returning';
  document.querySelector('#returning-fields').hidden = !returning;
  document.querySelector('#history-details').hidden = !returning;
  field('customer.customer_id').disabled = !returning;
  field('customer.customer_id').required = returning;
  field('history.source').disabled = !returning;
  document.querySelector('#customer-help').textContent = returning
    ? 'Choose a customer and review their past purchases.'
    : 'A first purchase: no prior purchase history is declared.';
  const manual = returning && field('history.source').value === 'manual_snapshot';
  document.querySelector('#manual-history').hidden = !manual;
  document.querySelectorAll('#manual-history input').forEach(input => {
    input.disabled = !manual;
    if (input.name.startsWith('history.') && input.name !== 'history.as_of') {
      const required = mandatoryHistory.has(input.name.split('.')[1]);
      input.required = manual && required;
      if (input.name === 'history.prior_count') input.min = '1';
      input.closest('.field').querySelector('.required-note').textContent = required ? 'Required historical fact' : 'Optional; saved preprocessing handles missing values';
    }
  });
  field('history.as_of').required = manual;
  syncHistoryConfirmation();
}

function syncHistoryConfirmation() {
  const hasDraft = historyPreparedFor !== null && historyPreparedFor === field('purchase.purchase_date').value
    && field('history.source').value === 'manual_snapshot';
  document.querySelector('#purchase-confirmation').hidden = hasDraft;
  document.querySelector('#history-gap').hidden = !hasDraft;
  field('available_at_purchase').required = !hasDraft;
}
function invalidateResult() {
  resetScenarioBaseline();
  invalidateExplanation();
  requestVersion += 1;
  pendingPrediction?.abort();
  pendingPrediction = null;
  setBusy(false);
  clearErrors();
  resetResult();
}
form.addEventListener('input', event => {
  if (event.target.id === 'lab-customer-query') return;
  if (['customer.customer_id', 'customer.kind'].includes(event.target.name)) syncContext();
  invalidateResult();
  if (event.target.name === 'purchase.purchase_date') {
    syncPurchaseDate();
    field('available_at_purchase').checked = false;
    if (catalogueContext) prepareHistory();
    else if (customerMode() === 'returning') {
      document.querySelectorAll('#manual-history input').forEach(input => { input.value = ''; });
      if (field('history.source').value === 'manual_snapshot') field('history.as_of').value = event.target.value;
      syncContext();
    }
  }
});
form.addEventListener('change', () => { invalidateResult(); syncContext(); });
form.addEventListener('reset', () => {
  historyIdentity = null; // Native reset clears history; the next sync binds the new identity.
  clearCatalogueContext();
  invalidateResult();

  // Reset defaults are applied after the reset event.
  queueMicrotask(() => {
    syncContext();
    syncPurchaseDate();
  });
});

function requestEnvelope() {
  const result = {
    schema_version: '1.0',
    available_at_purchase: field('available_at_purchase').checked || !document.querySelector('#history-gap').hidden,
    customer: {kind: customerMode()},
    purchase: {},
    history: {source: customerMode() === 'new' ? 'none' : field('history.source').value},
  };
  for (const input of form.querySelectorAll('input:not([type=radio]):not([type=checkbox]), select')) {
    if (!input.name || input.disabled || input.value.trim() === '') continue;
    const [group, key] = input.name.split('.');
    result[group][key] = input.type === 'number' ? input.valueAsNumber : input.value.trim();
  }
  return result;
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, {...options, signal: options.signal || AbortSignal.timeout(10000)});
  let data;
  try { data = await response.json(); }
  catch { throw new Error('The server returned an unexpected response. Please retry.'); }
  return {response, data};
}
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (historyRequest) {
    setResult('Preparing purchase history', 'Run the prediction once the history is ready.');
    return;
  }
  resetScenarioBaseline();
  invalidateExplanation();
  clearErrors();
  resetResult();
  const invalid = {};
  for (const input of form.querySelectorAll('input, select')) {
    if (input.willValidate && !input.validity.valid) invalid[input.name] = input.validationMessage;
  }
  if (Object.keys(invalid).length) {
    showErrors('Please review the highlighted fields.', invalid);
    return;
  }
  const version = ++requestVersion;
  const controller = new AbortController();
  pendingPrediction = controller;
  const timer = setTimeout(() => controller.abort(), 10000);
  setBusy(true);
  setResult('Checking this purchase', 'Your estimate will appear here.');
  try {
    const snapshot = requestEnvelope();
    let {response, data} = await fetchJSON('/api/predict/combined', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(snapshot), signal: controller.signal,
    });
    if (!response.ok && response.status !== 422) {
      ({response, data} = await fetchJSON('/api/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(snapshot), signal: controller.signal,
      }));
      if (response.ok) data.regression = {status: data.classification.decision ? 'unavailable' : 'not_applicable', conditional_spend_90d: null};
    }
    if (version !== requestVersion) return;
    if (response.status === 422) {
      showErrors(data.error?.message || 'Please review your purchase.', data.error?.fields || {});
      setResult('Purchase needs attention', 'Review the validation messages. No prediction was generated.');
    } else if (response.status === 503 && data.error?.code === 'CLASSIFIER_UNAVAILABLE') {
      setResult('Prediction unavailable', 'Try again in a moment.');
    } else if (!response.ok) {
      throw new Error(data.error?.message || 'The request could not be completed. Please retry.');
    } else {
      renderPrediction(data);
      lastSuccessfulPrediction = {purchase: structuredClone(snapshot), classification: structuredClone(data.classification), regression: structuredClone(data.regression)};
      const tools = document.querySelector('#prediction-tools');
      if (tools) tools.hidden = false;
      document.querySelector('#purchase-explanations').hidden = false;
      document.querySelector('#driver-purchase').textContent =
        `Purchase on ${snapshot.purchase.purchase_date} · ${euro(snapshot.purchase.amount_paid)}`;
      document.querySelector('#explain-regression').disabled = data.regression.status !== 'available';
      document.querySelector('#regression-explanation-status').textContent = data.regression.status === 'available' ? 'Ready to explain conditional spending.' : data.regression.status === 'not_applicable' ? 'Not applicable: no repeat purchase predicted.' : 'Conditional spending is unavailable.';
      document.querySelector('#explain-last').disabled = false;
      document.querySelector('#local-explanation-status').textContent = 'Ready to explain this successful prediction.';
      useScenarioBaseline();
      explainLastPrediction();
      explainRegression();
    }
  } catch (error) {
    if (version !== requestVersion) return;
    const message = error.name === 'AbortError' ? 'The purchase check took too long. Try again.'
      : error instanceof TypeError ? 'Purchase check unavailable. Try again in a moment.' : error.message;
    resetResult();
    setResult('Request could not be completed', message);
    showErrors(message);
  } finally {
    clearTimeout(timer);
    if (version === requestVersion) { setBusy(false); pendingPrediction = null; }
  }
});

const viewTitles = {overview: 'Overview', customers: 'Customers', campaigns: 'Campaigns',
  predictor: 'Purchase Lab', insights: 'Model insights'};
let activeView;
function navigate() {
  const requested = location.hash.slice(1);
  if (requested === 'main') return;
  const route = requested.split('/')[0];
  const name = route === 'explainability' ? 'insights' : route === 'scenarios' ? 'predictor' :
    Object.hasOwn(viewTitles, route) ? route : 'overview';
  const changed = activeView !== requested;
  activeView = requested;
  document.querySelectorAll('.view').forEach(view => { view.hidden = view.id !== `view-${name}`; });
  document.querySelectorAll('[data-view]').forEach(link => {
    const selected = link.dataset.view === name || (name === 'insights' && link.dataset.view === 'predictor');
    link.classList.toggle('active', selected);
    if (selected) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  document.title = `${viewTitles[name]} · Everything & Then Some More`;
  if (changed) window.scrollTo(0, 0);
  cockpit.syncRoute(location.hash);
  if (requested === 'scenarios') {
    const target = document.querySelector('#view-scenarios');
    if (lastSuccessfulPrediction) target.hidden = false;
  }
  if (name === 'insights' && changed) {
    if (document.querySelector('#global-explanation').hidden) loadGlobalExplanation();
    if (document.querySelector('#regression-global').hidden) loadRegressionGlobal();
  }
}
window.addEventListener('hashchange', navigate);

// Purchase snapshots stay in memory only. Any Predictor edit invalidates local XAI.
function invalidateExplanation() {
  explanationVersion += 1;
  pendingExplanation?.abort();
  pendingExplanation = null;
  lastSuccessfulPrediction = null;
  scenarioFactors.clear();
  document.querySelector('#scenario-return-factors').replaceChildren();
  document.querySelector('#scenario-spend-factors').replaceChildren();
  document.querySelector('#scenario-suggestion').hidden = true;
  document.querySelector('#purchase-explanations').hidden = true;
  document.querySelector('#view-scenarios').hidden = true;
  document.querySelector('#explain-last').disabled = true;
  document.querySelector('#explain-regression').disabled = true;
  document.querySelector('#regression-local').hidden = true;
  document.querySelector('#regression-explanation-status').textContent = 'Submit a valid purchase in Predictor first.';
  document.querySelector('#local-explanation').hidden = true;
  for (const id of ['local-shap-chart', 'local-shap-groups', 'local-shap-details']) {
    document.querySelector(`#${id}`).replaceChildren();
  }
  document.querySelector('#local-explanation-status').textContent = 'Submit a valid purchase in Predictor first.';
}

function explanationIsCurrent(version, snapshot) {
  return version === explanationVersion && snapshot === lastSuccessfulPrediction;
}

function shapNumber(value) {
  if (!Number.isFinite(value)) throw new Error('Invalid explanation value.');
  return new Intl.NumberFormat('en-GB', {maximumSignificantDigits: 6}).format(value);
}

function renderShapList(id, items, describe) {
  const list = document.querySelector(id);
  list.replaceChildren();
  for (const item of items) {
    const row = document.createElement('li');
    row.textContent = describe(item);
    list.append(row);
  }
}

function renderShapBars(id, items, key, signed, units = 'log-odds') {
  // SVG is supplementary: the expandable lists contain every exact numeric value.
  const rows = [...items].sort((a, b) => Math.abs(b[key]) - Math.abs(a[key])).slice(0, 12);
  if (!rows.length || rows.some(row => !Number.isFinite(row[key]))) throw new Error('Invalid explanation chart.');
  const namespace = 'http://www.w3.org/2000/svg';
  function node(name, attributes, text) {
    const item = document.createElementNS(namespace, name);
    for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, String(value));
    if (text !== undefined) item.textContent = text;
    return item;
  }
  const svg = node('svg', {viewBox: `0 0 900 ${rows.length * 38 + 40}`, width: '100%', role: 'img'});
  svg.append(node('title', {}, `${signed ? 'Signed local' : 'Mean absolute global'} SHAP ${units} contributions; largest twelve shown`));
  const maximum = Math.max(...rows.map(row => Math.abs(row[key])), Number.EPSILON);
  const origin = signed ? 590 : 430;
  svg.append(node('line', {x1: origin, x2: origin, y1: 10, y2: rows.length * 38 + 10, stroke: 'currentColor'}));
  rows.forEach((row, index) => {
    const y = index * 38 + 25;
    const width = Math.abs(row[key]) / maximum * (signed ? 140 : 280);
    svg.append(node('text', {x: 4, y, fill: 'currentColor', 'font-size': 14}, row.label));
    svg.append(node('rect', {x: row[key] < 0 ? origin - width : origin, y: y - 15,
      width, height: 20, class: row[key] < 0 ? 'shap-bar shap-negative' : 'shap-bar',
      fill: row[key] < 0 ? '#644c62' : '#b54c12'}));
    svg.append(node('text', {x: 750, y, fill: 'currentColor', 'font-size': 14}, shapNumber(row[key])));
  });
  document.querySelector(id).replaceChildren(svg);
}

function renderPlainDrivers(selector, groups, outcome, model) {
  const selected = [...groups].filter(item => item.contribution !== 0)
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 3);
  const scale = Math.abs(selected[0]?.contribution) || 1;
  const rows = selected.map(item => {
    const row = document.createElement('li');
    const factorKey = `factor:${model}:${item.group_id}`;
    const plan = scenarioFactors.get(factorKey);
    const canCompare = plan && plan.operation !== 'locked_factor';
    const label = document.createElement('strong');
    label.textContent = item.label;
    let heading = label;
    if (canCompare) {
      heading = document.createElement('button');
      heading.type = 'button';
      heading.className = 'driver-action';
      heading.setAttribute('aria-label', `Compare an alternative for ${item.label}`);
      const hint = document.createElement('span');
      hint.className = 'driver-action-hint';
      hint.textContent = 'Compare ↗';
      hint.setAttribute('aria-hidden', 'true');
      heading.append(label, hint);
      heading.addEventListener('click', () => openScenario(factorKey));
    }
    const direction = document.createElement('small');
    direction.textContent = `${item.contribution > 0 ? 'Raised' : 'Lowered'} the ${outcome} estimate`;
    const track = document.createElement('span');
    track.className = 'driver-track';
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('span');
    bar.setAttribute('class', item.contribution > 0 ? 'driver-up' : 'driver-down');
    bar.setAttribute('style', `--impact: ${Math.abs(item.contribution) / scale * 48}%`);
    track.append(bar);
    row.append(heading, direction, track);
    return row;
  });
  document.querySelector(selector).replaceChildren(...rows);
}
function renderLocalExplanation(data, prediction, request) {
  const actual = data.classification;
  if (data.output_scale !== 'log_odds' || data.method !== 'shap.LinearExplainer/independent'
      || data.model_id !== prediction.model_id || actual.model_id !== prediction.model_id
      || actual.probability !== prediction.probability || actual.decision !== prediction.decision
      || actual.threshold !== prediction.threshold || !data.reference_id
      || data.contributions.length !== 38 || !data.groups.length) {
    throw new Error('Explanation does not match the submitted prediction. Predict again.');
  }
  const total = data.contributions.reduce((sum, item) => sum + item.contribution, 0);
  if (!Number.isFinite(total) || Math.abs(data.baseline.log_odds + total - data.log_odds) > 1e-10
      || Math.abs(data.groups.reduce((sum, item) => sum + item.contribution, 0) - total) > 1e-10) {
    throw new Error('Explanation reconstruction failed.');
  }
  document.querySelector('#explanation-prediction').textContent =
    `Repeat-purchase probability: ${shapNumber(actual.probability * 100)}%. ${actual.decision ? 'Repeat purchase predicted' : 'No repeat purchase predicted'}; decision threshold: ${actual.threshold}.`;
  document.querySelector('#explanation-baseline').textContent =
    `Reference log-odds: ${shapNumber(data.baseline.log_odds)}; sigmoid(reference): ${shapNumber(data.baseline.reference_probability * 100)}%. Final log-odds: ${shapNumber(data.log_odds)}. The reference is not an average predicted probability.`;
  registerScenarioFactors('return', data.groups, request);
  renderPlainDrivers('#return-drivers', data.groups, 'return', 'return');
  renderShapBars('#local-shap-chart', data.groups, 'contribution', true);
  renderShapList('#local-shap-groups', data.groups, item => `${item.label}: ${shapNumber(item.contribution)} log-odds`);
  renderShapList('#local-shap-details', data.contributions, item =>
    `${item.label} [${item.feature_id}]: SHAP ${shapNumber(item.contribution)} log-odds; transformed value ${shapNumber(item.transformed_value)}, reference mean ${shapNumber(item.reference_mean)}, coefficient ${shapNumber(item.coefficient)}. Transformed values are not raw amounts.`);
  document.querySelector('#explanation-identity').textContent = `${data.model_id}; ${data.reference_id}. Reconstruction residual: ${shapNumber(data.reconstruction.log_odds_residual)}.`;
  document.querySelector('#local-explanation').hidden = false;
}

async function explainLastPrediction() {
  if (!lastSuccessfulPrediction) return;
  const snapshot = lastSuccessfulPrediction;
  const version = ++explanationVersion;
  pendingExplanation?.abort();
  const controller = new AbortController();
  pendingExplanation = controller;
  const timer = setTimeout(() => controller.abort(), 10000);
  document.querySelector('#explain-last').disabled = true;
  document.querySelector('#explain-last').hidden = true;
  document.querySelector('#local-explanation').hidden = true;
  document.querySelector('#local-explanation-status').textContent = 'Finding what influenced the return estimate…';
  try {
    const {response, data} = await fetchJSON('/api/explain/classification', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(snapshot.purchase), signal: controller.signal,
    });
    if (!explanationIsCurrent(version, snapshot)) return;
    if (!response.ok) throw new Error(data.error?.message || 'Explanation unavailable.');
    renderLocalExplanation(data, snapshot.classification, snapshot.purchase);
    document.querySelector('#local-explanation-status').textContent = '';
  } catch (error) {
    if (!explanationIsCurrent(version, snapshot)) return;
    document.querySelector('#local-explanation').hidden = true;
    document.querySelector('#explain-last').hidden = false;
    document.querySelector('#local-explanation-status').textContent = error.name === 'AbortError' ? 'Explanation timed out. Retry.' : error.message;
  } finally {
    clearTimeout(timer);
    if (explanationIsCurrent(version, snapshot)) {
      document.querySelector('#explain-last').disabled = false;
      pendingExplanation = null;
    }
  }
}

function renderInsightRanking(selector, groups, metric, format) {
  const values = [...groups].sort((a, b) => b[metric] - a[metric]).slice(0, 6);
  const max = values[0]?.[metric] || 1;
  const rows = values.map(item => {
    const row = document.createElement('li');
    const label = document.createElement('strong');
    label.textContent = item.label;
    const value = document.createElement('span');
    value.textContent = format(item[metric]);
    const track = document.createElement('div');
    track.className = 'insight-track';
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('span');
    bar.setAttribute('style', `--weight: ${100 * item[metric] / max}%`);
    track.append(bar);
    row.append(label, value, track);
    return row;
  });
  document.querySelector(selector).replaceChildren(...rows);
}

function renderGlobalExplanation(data) {
  if (data.method !== 'shap.LinearExplainer/independent' || data.output_scale !== 'log_odds'
      || !data.model_id || !data.reference_id || !data.groups.length || data.importance.length !== 38) {
    throw new Error('Invalid global explanation contract.');
  }
  document.querySelector('#global-reference-info').textContent =
    `${data.cohort.row_count} development purchases, ${data.cohort.date_min} to ${data.cohort.date_max}; ${data.cohort.weighting}. ${data.model_id}; ${data.reference_id}.`;
  renderInsightRanking('#global-shap-chart', data.groups, 'mean_absolute_shap', value => value.toFixed(3));
  renderShapList('#global-shap-groups', data.groups, item => `${item.label}: ${shapNumber(item.mean_absolute_shap)} mean absolute log-odds`);
  renderShapList('#global-shap-details', data.importance, item => `${item.label} [${item.feature_id}]: ${shapNumber(item.mean_absolute_shap)} mean absolute log-odds`);
  renderShapList('#global-methodology', data.notes, item => item);
  document.querySelector('#global-explanation').hidden = false;
}

async function loadGlobalExplanation() {
  document.querySelector('#load-global-explanation').disabled = true;
  document.querySelector('#global-explanation').hidden = true;
  document.querySelector('#global-explanation-status').textContent = 'Loading verified reference summary…';
  try {
    const {response, data} = await fetchJSON('/api/explain/classification/global');
    if (!response.ok) throw new Error(data.error?.message || 'Global explanation unavailable.');
    renderGlobalExplanation(data);
    document.querySelector('#global-explanation-status').textContent = '';
    document.querySelector('#load-global-explanation').hidden = true;
  } catch (error) {
    document.querySelector('#global-explanation').hidden = true;
    document.querySelector('#global-explanation-status').textContent = error.message;
    document.querySelector('#load-global-explanation').hidden = false;
  } finally {
    document.querySelector('#load-global-explanation').disabled = false;
  }
}

function euro(value) {
  if (!Number.isFinite(value)) throw new Error('Invalid EUR amount.');
  return new Intl.NumberFormat('en-GB', {style: 'currency', currency: 'EUR'}).format(value);
}
function exactEuro(value) {
  if (!Number.isFinite(value)) throw new Error('Invalid EUR contribution.');
  return `EUR ${value.toFixed(10)}`;
}
function regressionLabel(value) {
  const key = value.replace(/^(numeric|categorical|rare_categorical|frequency)__/, '');
  const labels = {
    'Total Desc_ Linha': 'Line discount',
    spend_365d: 'Spend in the past 365 days',
    spend_90d: 'Spend in the past 90 days',
    recent_count_x_value: 'Recent order count × typical order value',
    spend_per_year: 'Historical spend per year',
    expected_spend_90d: '90-day spend based on past order cadence',
    prior_total_spend: 'Total spend before this order',
    days_until_black_friday: 'Days until Black Friday',
  };
  return labels[key] ?? key.replaceAll('_', ' ');
}
async function explainRegression() {
  const snapshot = lastSuccessfulPrediction;
  if (!snapshot || snapshot.regression.status !== 'available') return;
  const version = explanationVersion;
  const button = document.querySelector('#explain-regression');
  const status = document.querySelector('#regression-explanation-status');
  button.disabled = true;
  document.querySelector('#regression-local').hidden = true;
  button.hidden = true;
  status.textContent = 'Finding what influenced the spending estimate…';
  try {
    const {response, data} = await fetchJSON('/api/explain/regression', {method: 'POST',
      headers: {'Content-Type': 'application/json'}, body: JSON.stringify(snapshot.purchase)});
    if (!explanationIsCurrent(version, snapshot)) return;
    if (!response.ok || data.status !== 'available' || !data.explanation) throw new Error('Regression explanation unavailable.');
    const e = data.explanation, c = data.classification, expected = snapshot.classification;
    if (c.model_id !== expected.model_id || c.probability !== expected.probability || c.decision !== expected.decision
        || c.threshold !== expected.threshold || e.model_id !== snapshot.regression.model_id || e.currency !== 'EUR'
        || !e.reference_id || !Array.isArray(e.contributions) || e.contributions.length !== 34
        || !e.groups || !Number.isFinite(e.baseline_eur) || !Number.isFinite(e.raw_prediction_eur)
        || !Number.isFinite(e.clipping_adjustment_eur) || !Number.isFinite(e.conditional_spend_90d))
      throw new Error('Explanation does not match the submitted prediction.');
    const sum = e.contributions.reduce((total, item) => total + item.contribution_eur, 0);
    const groups = Object.entries(e.groups).map(([label, contribution]) => ({group_id: label, label: regressionLabel(label), contribution}));
    const groupSum = groups.reduce((total, item) => total + item.contribution, 0);
    if (!Number.isFinite(sum) || !Number.isFinite(groupSum) || Math.abs(sum - groupSum) > 1e-8
        || Math.abs(e.baseline_eur + sum - e.raw_prediction_eur) > 1e-8
        || Math.abs(e.raw_prediction_eur + e.clipping_adjustment_eur - e.conditional_spend_90d) > 1e-8
        || Math.abs(Math.max(0, e.raw_prediction_eur) - e.conditional_spend_90d) > 1e-8
        || Math.abs(e.conditional_spend_90d - snapshot.regression.conditional_spend_90d) > 1e-8)
      throw new Error('Regression explanation reconstruction failed.');
    document.querySelector('#regression-local-summary').textContent = `Baseline: ${exactEuro(e.baseline_eur)}; raw Lasso: ${exactEuro(e.raw_prediction_eur)}; nonnegative clipping adjustment: ${exactEuro(e.clipping_adjustment_eur)}; final conditional spend: ${exactEuro(e.conditional_spend_90d)}.`;
    registerScenarioFactors('spend', groups, snapshot.purchase);
    renderPlainDrivers('#spend-drivers', groups, 'spending', 'spend');
    renderShapBars('#regression-local-chart', groups, 'contribution', true, 'EUR');
    renderShapList('#regression-local-groups', groups, item => `${item.label}: ${exactEuro(item.contribution)}`);
    renderShapList('#regression-local-details', e.contributions, item => `${regressionLabel(item.feature)} [${item.feature}]: ${exactEuro(item.contribution_eur)}`);
    document.querySelector('#regression-local').hidden = false;
    status.textContent = '';
  } catch (error) {
    if (explanationIsCurrent(version, snapshot)) {
      status.textContent = 'Spending explanation unavailable. Try again.';
      button.hidden = false;
    }
  } finally {
    if (explanationIsCurrent(version, snapshot)) button.disabled = false;
  }
}
async function loadRegressionGlobal() {
  const button = document.querySelector('#load-regression-global');
  const status = document.querySelector('#regression-global-status');
  button.disabled = true;
  document.querySelector('#regression-global').hidden = true;
  status.textContent = 'Loading historical reference summary...';
  try {
    const {response, data} = await fetchJSON('/api/explain/regression/global');
    if (!response.ok || data.units !== 'EUR' || data.method !== 'shap.LinearExplainer/independent'
        || data.cohort?.rows !== 2997 || data.cohort.date_max !== '2023-12-31' || !data.reference_id
        || !data.global_group_importance_eur) throw new Error('Regression global explanation unavailable.');
    const groups = Object.entries(data.global_group_importance_eur).map(([label, importance]) => ({label: regressionLabel(label), importance}));
    if (!groups.length || groups.some(item => !Number.isFinite(item.importance) || item.importance < 0)) throw new Error('Invalid Regression importance.');
    document.querySelector('#regression-global-reference').textContent = `${data.cohort.rows.toLocaleString('en-GB')} historical observed returner purchases, ${data.cohort.date_min} to ${data.cohort.date_max}; ${data.cohort.weighting} weighted. The candidate was fitted on later eligible data too.`;
    renderInsightRanking('#regression-global-chart', groups, 'importance', euro);
    renderShapList('#regression-global-groups', groups, item => `${item.label}: ${exactEuro(item.importance)} mean absolute SHAP`);
    document.querySelector('#regression-global').hidden = false;
    status.textContent = '';
    button.hidden = true;
  } catch (error) {
    status.textContent = error.message || 'Regression global explanation unavailable.';
    button.hidden = false;
  }
  finally { button.disabled = false; }
}
document.querySelector('#explain-regression').addEventListener('click', explainRegression);
document.querySelector('#load-regression-global').addEventListener('click', loadRegressionGlobal);

document.querySelector('#explain-last').addEventListener('click', explainLastPrediction);
document.querySelector('#load-global-explanation').addEventListener('click', loadGlobalExplanation);

function freezeScenarioSnapshot(value) {
  if (value && typeof value === 'object') {
    Object.values(value).forEach(freezeScenarioSnapshot);
    Object.freeze(value);
  }
  return value;
}

function invalidateScenarioComparison() {
  scenarioVersion += 1;
  pendingScenario?.abort();
  pendingScenario = null;
  document.querySelector('#scenario-result').hidden = true;
  document.querySelector('#scenario-status').textContent = '';
  syncScenarioReadiness();
}

function syncScenarioReadiness() {
  const operation = scenarioOperation();
  const category = document.querySelector('#scenario-category');
  const amount = document.querySelector('#scenario-amount');
  const scalar = document.querySelector('#scenario-value');
  const date = document.querySelector('#scenario-date');
  const orderCount = document.querySelector('#scenario-history-count');
  const orderAmount = document.querySelector('#scenario-history-amount');
  const orderDays = document.querySelector('#scenario-history-days');
  const terms = document.querySelector('#scenario-terms');
  const loaded = Boolean(scenarioBaseline && scenarioOptions);
  const matched = loaded && scenarioOptions.model_id === scenarioBaseline.classification.model_id
    && scenarioOptions.threshold === scenarioBaseline.classification.threshold;
  const request = scenarioBaseline?.purchase;
  const returning = request?.customer?.kind === 'returning';
  const identity = operation === 'identity';
  const historyOrders = operation === 'prior_orders';
  const dateEdit = operation === 'purchase_date';
  const historySpend = /^(prior_total|spend_(30|90|180|365)d)$/.test(operation);
  const lineCount = operation === 'line_count';
  const component = ['line_discount', 'net_amount', 'tax_amount', 'cost'].includes(operation);
  const scalarEdit = historySpend || lineCount || component;
  const amountEdit = operation === 'amount_paid';
  const categoryEdit = ['payment_type', 'transport_method', 'salesperson'].includes(operation);
  const choices = categoryEdit && matched ? scenarioOptions.categories[operation] : [];
  const original = historySpend ? request?.history?.[operation] : request?.purchase?.[operation];
  const supplement = scenarioFactors.has(document.querySelector('#scenario-operation').value) && original == null;
  const editableCategory = Boolean(matched && Array.isArray(choices) && (supplement || choices.includes(original)));
  const enabled = Boolean(matched && (historyOrders ? returning : historySpend ? returning && original > 0
    : lineCount || component || dateEdit || (amountEdit && original > 0) || editableCategory));
  const differentNumber = (input, min, integer) => Number.isFinite(input.valueAsNumber)
    && input.valueAsNumber >= min && (!integer || Number.isInteger(input.valueAsNumber)) && input.valueAsNumber !== original;
  const replacement = historyOrders
    ? Number.isInteger(orderCount.valueAsNumber) && orderCount.valueAsNumber >= 1 && orderCount.valueAsNumber <= 20
      && Number.isFinite(orderAmount.valueAsNumber) && orderAmount.valueAsNumber >= 0.01
      && Number.isInteger(orderDays.valueAsNumber) && orderDays.valueAsNumber >= 1 && orderDays.valueAsNumber <= (scenarioFactors.get(document.querySelector('#scenario-operation').value)?.maxDays ?? 365)
    : dateEdit ? date.value !== original && date.value >= '2025-05-24' && date.value <= '9999-12-31'
    : scalarEdit ? differentNumber(scalar, lineCount ? 1 : 0, lineCount)
    : amountEdit ? differentNumber(amount, 0.01, false) : editableCategory && choices.includes(category.value) && category.value !== original;
  const ready = Boolean(matched && !pendingScenario && (identity || (enabled && replacement && terms.checked)));
  document.querySelector('#scenario-operation').disabled = !matched;
  category.disabled = !editableCategory;
  amount.disabled = !(enabled && amountEdit);
  scalar.disabled = !(enabled && scalarEdit);
  date.disabled = !(enabled && dateEdit);
  document.querySelector('#scenario-date-field').hidden = !dateEdit;
  for (const input of [orderCount, orderAmount, orderDays]) input.disabled = !(enabled && historyOrders);
  document.querySelector('#scenario-amount-field').hidden = !amountEdit;
  document.querySelector('#scenario-category-field').hidden = !categoryEdit;
  document.querySelector('#scenario-value-field').hidden = !scalarEdit;
  document.querySelector('#scenario-history-fields').hidden = !historyOrders;
  const scalarLabels = {line_count: 'New number of lines', prior_total: 'New total historical spend (€)',
    spend_30d: 'New 30-day spending (€)', spend_90d: 'New 90-day spending (€)',
    spend_180d: 'New 180-day spending (€)', spend_365d: 'New 365-day spending (€)',
    line_discount: 'New line discount (€)', net_amount: 'New net amount (€)',
    tax_amount: 'New tax amount (€)', cost: 'New cost (€)'};
  document.querySelector('#scenario-value-label').textContent = scalarLabels[operation] ?? '';
  scalar.min = lineCount ? '1' : '0';
  scalar.step = lineCount ? '1' : '0.01';
  terms.disabled = !enabled;
  if (terms.disabled) terms.checked = false;
  document.querySelector('#scenario-terms-label').textContent = historyOrders || historySpend
    ? 'Keep today’s order fixed and compare the hypothetical history' : 'Keep the other purchase details fixed';
  document.querySelector('#compare-scenario').disabled = !ready;
  document.querySelector('#scenario-original-category').textContent = historyOrders
    ? 'The added orders share one earlier date. The rolling windows and lifetime totals update together.'
    : historySpend && enabled ? `Original amount · ${euro(original)}. Known historical amounts scale together.`
    : dateEdit ? `Original purchase date · ${original}. Recorded history will be recalculated.`
    : component && enabled ? `Original component · ${original == null ? 'Unknown' : euro(original)}. Related known totals are reconciled.`
    : lineCount && enabled ? `Original order · ${original} lines`
    : amountEdit && enabled ? `Original amount · ${euro(original)}. Known amounts change proportionally; shipping stays fixed.`
    : editableCategory ? `Original category · ${original ?? 'Unknown'}` : '';

  let reason = '';
  if (!scenarioBaseline) reason = 'Run a prediction before comparing scenarios.';
  else if (!scenarioOptions) reason = 'Preparing comparison options.';
  else if (!matched) reason = 'Run a fresh prediction for this comparison.';
  else if (!pendingScenario && !identity) {
    if (!enabled) {
      reason = operation === 'locked_factor' ? 'This factor needs a different purchase date or additional source facts. Edit the purchase in the Lab and run a new prediction.'
        : historySpend ? 'Choose positive historical spend or try adding past orders.'
        : historyOrders ? 'Past-order scenarios require a returning customer.'
        : amountEdit ? 'Set a positive amount on the original purchase before comparing.'
        : 'Enter a known payment or delivery method on the original purchase and run it again.';
    } else if (!replacement) reason = historyOrders ? 'Enter a number of orders, an amount and a date offset.'
      : categoryEdit ? 'Choose a different option.' : 'Enter a valid value different from the original.';
    else if (!terms.checked) reason = 'Confirm the details to keep fixed.';
  }
  document.querySelector('#scenario-requirements').textContent = reason;
  return ready;
}

function resetScenarioBaseline() {
  invalidateScenarioComparison();
  scenarioBaseline = null;
  scenarioOptions = null;
  document.querySelector('#scenario-operation').value = 'amount_paid';
  document.querySelector('#scenario-category').replaceChildren();
  const amount = document.querySelector('#scenario-amount');
  if (amount) amount.value = '';
  document.querySelector('#scenario-value').value = '';
  document.querySelector('#scenario-date').value = '';
  document.querySelector('#scenario-history-amount').value = '';
  document.querySelector('#scenario-history-count').value = '2';
  document.querySelector('#scenario-history-days').value = '14';
  document.querySelector('#scenario-history-days').max = '365';
  document.querySelector('#scenario-terms').checked = false;
  document.querySelector('#scenario-baseline-summary').textContent = '';
  document.querySelector('#scenario-baseline-inputs').textContent = '';
  document.querySelector('#scenario-status').textContent = 'Run a valid prediction before comparing scenarios.';
  syncScenarioReadiness();
}

function scenarioIsCurrent(version, snapshot) {
  return version === scenarioVersion && snapshot === scenarioBaseline;
}

async function useScenarioBaseline() {
  resetScenarioBaseline();
  if (!lastSuccessfulPrediction) return;
  scenarioBaseline = freezeScenarioSnapshot(structuredClone(lastSuccessfulPrediction));
  const snapshot = scenarioBaseline;
  const version = scenarioVersion;
  document.querySelector('#scenario-baseline-summary').textContent =
    `Original purchase · ${snapshot.purchase.purchase.purchase_date} · ${euro(snapshot.purchase.purchase.amount_paid)}`;
  const purchase = snapshot.purchase.purchase;
  const returning = snapshot.purchase.customer?.kind === 'returning';
  for (const key of ['prior_orders', 'spend_365d']) {
    document.querySelector(`#scenario-operation option[value="${key}"]`).hidden = !returning;
  }
  if (returning) {
    document.querySelector('#scenario-operation').value = 'prior_orders';
    const average = snapshot.purchase.history.prior_total / snapshot.purchase.history.prior_count;
    document.querySelector('#scenario-history-amount').value = Math.max(average, 0.01).toFixed(2);
  } else {
    document.querySelector('#scenario-operation').value = 'line_count';
    document.querySelector('#scenario-value').value = purchase.line_count + 2;
  }
  const facts = document.querySelector('#scenario-baseline-inputs');
  facts.replaceChildren();
  for (const [label, value] of [
    ['Amount payable', euro(purchase.amount_paid)], ['Order lines', purchase.line_count],
    ['Payment', purchase.payment_type ?? 'Not recorded'], ['Delivery', purchase.transport_method ?? 'Not recorded'],
  ]) {
    const term = document.createElement('dt');
    const definition = document.createElement('dd');
    term.textContent = label;
    definition.textContent = value;
    facts.append(term, definition);
  }
  document.querySelector('#scenario-status').textContent = 'Preparing comparison…';
  const controller = new AbortController();
  pendingScenario = controller;
  syncScenarioReadiness();
  const timer = setTimeout(() => controller.abort(), 10000);
  try {
    const {response, data} = await fetchJSON('/api/scenarios/classification/options', {signal: controller.signal});
    if (!scenarioIsCurrent(version, snapshot)) return;
    if (!response.ok) throw new Error(data.error?.message || 'Scenario Lab unavailable.');
    if (data.model_id !== snapshot.classification.model_id || data.threshold !== snapshot.classification.threshold) {
      throw new Error('The saved model differs from this baseline. Run a fresh prediction.');
    }
    if (!Array.isArray(data.categories?.payment_type) || !Array.isArray(data.categories?.transport_method)) {
      throw new Error('Invalid scenario options contract.');
    }
    scenarioOptions = data;
    document.querySelector('#scenario-status').textContent = '';
    if (scenarioFactors.has(document.querySelector('#scenario-operation').value)
        || ['payment_type', 'transport_method', 'salesperson'].includes(scenarioOperation())) {
      pendingScenario = null;
      scenarioOperationChanged();
    }
  } catch (error) {
    if (!scenarioIsCurrent(version, snapshot)) return;
    document.querySelector('#scenario-status').textContent = error.name === 'AbortError' ? 'Scenario options timed out. Run a fresh prediction to retry.' : error.message;
  } finally {
    clearTimeout(timer);
    if (scenarioIsCurrent(version, snapshot)) { pendingScenario = null; syncScenarioReadiness(); }
  }
}

function scenarioOperationChanged() {
  invalidateScenarioComparison();
  const operation = scenarioOperation();
  const select = document.querySelector('#scenario-category');
  document.querySelector('#scenario-value').value = '';
  select.replaceChildren();
  document.querySelector('#scenario-terms').checked = false;
  const placeholder = document.createElement('option');
  placeholder.value = '';
  placeholder.textContent = 'Choose an alternative category';
  placeholder.disabled = true;
  placeholder.selected = true;
  select.append(placeholder);
  select.value = '';
  if (scenarioBaseline && scenarioOptions && ['payment_type', 'transport_method', 'salesperson'].includes(operation)) {
    const original = scenarioBaseline.purchase.purchase[operation];
    const choices = scenarioOptions.categories[operation];
    for (const value of Array.isArray(choices) && (choices.includes(original) || (original == null && scenarioFactors.has(document.querySelector('#scenario-operation').value))) ? choices : []) {
      if (value === original) continue; // Use the explicit identity operation for no-op controls.
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      select.append(option);
    }
  }
  applyScenarioFactor();
  syncScenarioReadiness();
}

function scenarioCategoryChanged() {
  document.querySelector('#scenario-terms').checked = false;
  invalidateScenarioComparison();
}

function scenarioErrorMessage(data) {
  const message = data.error?.message || 'Scenario comparison rejected.';
  const fields = data.error?.fields;
  return fields && typeof fields === 'object'
    ? [message, ...Object.entries(fields).map(([field, reason]) => `${field}: ${reason}`)].join(' ')
    : message;
}

async function loadPurchaseCategorySuggestions() {
  // Suggestions never assign input values or change the submitted purchase.
  try {
    const {response, data} = await fetchJSON('/api/scenarios/classification/options');
    if (!response.ok) throw new Error('Suggestions unavailable');
    for (const name of ['payment_type', 'transport_method']) {
      if (!Array.isArray(data.categories?.[name])) throw new Error('Invalid category suggestions');
    }
    for (const name of ['payment_type', 'transport_method']) {
      const list = document.querySelector(`#purchase-${name}-suggestions`);
      list.replaceChildren();
      for (const value of data.categories[name]) {
        const option = document.createElement('option');
        option.value = value;
        list.append(option);
      }
      field(`purchase.${name}`).setAttribute('list', list.id);
      field(`purchase.${name}`).setAttribute('aria-describedby', 'purchase-category-help');
    }
    document.querySelector('#purchase-category-help').textContent = 'Add a known payment or delivery method to compare alternatives later.';
  } catch {
    document.querySelector('#purchase-category-help').textContent = 'Category suggestions are unavailable. Known values can still be entered manually; nothing has been filled automatically.';
  }
}

function renderScenarioComparison(data, snapshot) {
  const before = data.baseline;
  const after = data.alternative;
  const expected = snapshot.classification;
  if (data.model_id !== expected.model_id || before.model_id !== expected.model_id || after.model_id !== expected.model_id
      || before.probability !== expected.probability || before.decision !== expected.decision
      || data.threshold !== expected.threshold || before.threshold !== data.threshold || after.threshold !== data.threshold
      || !Number.isFinite(before.probability) || !Number.isFinite(after.probability)
      || before.probability < 0 || before.probability > 1 || after.probability < 0 || after.probability > 1
      || before.decision !== (before.probability >= data.threshold) || after.decision !== (after.probability >= data.threshold)
      || !Number.isFinite(data.delta_probability_pp)
      || Math.abs(data.delta_probability_pp - 100 * (after.probability - before.probability)) > 1e-10
      || data.representation_changed !== (data.selected_features_changed.length > 0)) {
    throw new Error('Scenario result does not match the successful baseline or saved-model contract. Predict again.');
  }
  const crossing = before.decision === after.decision ? 'none' : after.decision ? 'negative_to_positive' : 'positive_to_negative';
  if (crossing !== data.threshold_crossing) throw new Error('Invalid threshold-crossing result.');
  for (const [selector, value, spend] of [
    ['#scenario-before', before, data.baseline_spend], ['#scenario-after', after, data.alternative_spend],
  ]) {
    const panel = document.querySelector(selector);
    panel.querySelector('.comparison-probability').textContent = `${(value.probability * 100).toFixed(2)}%`;
    panel.querySelector('.comparison-decision').textContent = value.decision ? 'Return expected' : 'Return unlikely';
    panel.querySelector('.comparison-spend strong').textContent = spend?.status === 'available'
      ? euro(spend.conditional_spend_90d) : value.decision ? 'Unavailable' : 'Not applicable';
    renderProbabilityGauge(panel.querySelector('.probability-gauge'), value.probability, data.threshold);
  }
  document.querySelector('#scenario-delta').textContent = `Return chance: ${data.delta_probability_pp > 0 ? '+' : ''}${data.delta_probability_pp.toFixed(2)} percentage points.` +
    (Number.isFinite(data.delta_spend_eur) ? ` Conditional spend: ${data.delta_spend_eur > 0 ? '+' : ''}${euro(data.delta_spend_eur)}.` : '');
  document.querySelector('#scenario-crossing').textContent = crossing === 'none' ? 'The return decision stayed the same.' : 'The estimate crossed the return threshold.';
  document.querySelector('#scenario-representation').textContent = !data.representation_changed && data.changes.length
    ? 'This change left the inputs used by the return model unchanged.' : '';
  renderShapList('#scenario-changes', data.changes, item => {
    const [group, key] = item.public_field.split('.');
    const [, label, kind] = (group === 'history' ? historyFields.find(field => field[0] === key) : null) ?? [];
    const format = value => kind === 'EUR' && Number.isFinite(Number(value)) ? euro(Number(value)) : value;
    return `${label ?? key.replaceAll('_', ' ')} · ${format(item.before)} → ${format(item.after)}`;
  });
  renderShapList('#scenario-selected-changes', data.selected_features_changed, item => item);
  renderShapList('#scenario-warnings', data.warnings, item => item);
  document.querySelector('#scenario-result').hidden = false;
  document.querySelectorAll('.comparison-probability').forEach((element, index) => revealValue(element, index * 90));
}

async function compareScenario() {
  if (!scenarioBaseline || !scenarioOptions) return;
  invalidateScenarioComparison();
  if (!syncScenarioReadiness()) return;
  const snapshot = scenarioBaseline;
  const version = scenarioVersion;
  const operation = scenarioOperation();
  const confirmed = document.querySelector('#scenario-terms').checked;
  let modification = null;
  if (operation === 'prior_orders') {
    modification = {field: operation, count: document.querySelector('#scenario-history-count').valueAsNumber,
      amount: document.querySelector('#scenario-history-amount').valueAsNumber,
      days_before: document.querySelector('#scenario-history-days').valueAsNumber};
  } else if (operation !== 'identity') {
    const input = operation === 'purchase_date' ? '#scenario-date' : operation === 'amount_paid' ? '#scenario-amount'
      : ['prior_total', 'spend_30d', 'spend_90d', 'spend_180d', 'spend_365d', 'line_count', 'line_discount', 'net_amount', 'tax_amount', 'cost'].includes(operation) ? '#scenario-value' : '#scenario-category';
    const control = document.querySelector(input);
    modification = {field: operation, value: ['#scenario-category', '#scenario-date'].includes(input) ? control.value : control.valueAsNumber};
    if (input === '#scenario-category' && scenarioFactors.has(document.querySelector('#scenario-operation').value)) modification.supplement_missing = true;
  }
  const request = {baseline: snapshot.purchase, expected_model_id: snapshot.classification.model_id,
    modification, terms_unchanged_confirmed: confirmed};
  const controller = new AbortController();
  pendingScenario = controller;
  const timer = setTimeout(() => controller.abort(), 10000);
  syncScenarioReadiness();
  document.querySelector('#scenario-status').textContent = 'Comparing both purchases…';
  try {
    const {response, data} = await fetchJSON('/api/scenarios/classification?include_spend=true', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(request), signal: controller.signal,
    });
    if (!scenarioIsCurrent(version, snapshot)) return;
    if (response.status === 409) {
      resetScenarioBaseline();
      document.querySelector('#scenario-status').textContent = data.error?.message || 'Model changed. Run a fresh prediction.';
      return;
    }
    if (!response.ok) throw new Error(scenarioErrorMessage(data));
    renderScenarioComparison(data, snapshot);
    document.querySelector('#scenario-status').textContent = '';
  } catch (error) {
    if (!scenarioIsCurrent(version, snapshot)) return;
    document.querySelector('#scenario-result').hidden = true;
    document.querySelector('#scenario-status').textContent = error.name === 'AbortError' ? 'Scenario comparison timed out. Retry.' : error.message;
  } finally {
    clearTimeout(timer);
    if (scenarioIsCurrent(version, snapshot)) {
      pendingScenario = null;
      syncScenarioReadiness();
    }
  }
}

function scenarioOperation() {
  const selection = document.querySelector('#scenario-operation').value;
  return scenarioFactors.get(selection)?.operation ?? selection;
}

function scenarioPlan(group, request) {
  const feature = group.group_id;
  const returning = request.customer.kind === 'returning';
  const window = /(?:purchase_count|spend)_(30|90|180|365)d/.exec(feature);
  const lookback = window ? Number(window[1]) : 365;
  const days = {30: 14, 90: 60, 180: 120, 365: 270}[lookback];
  const orders = {operation: 'prior_orders', days: window ? days : 14, maxDays: lookback,
    description: 'Add hypothetical past orders to change this factor and the related history totals.'};
  const spend = key => request.history[key] > 0
    ? {operation: key, value: (request.history[key] * 1.25).toFixed(2), description: 'Rescale the known historical amounts consistently to change this factor.'}
    : orders;
  if (returning && window && feature.startsWith('spend_')) return spend(feature);
  if (returning && feature === 'customer_tenure_days') {
    const earlier = Math.min(36500, Math.ceil(request.history.tenure_days) + 30);
    return {...orders, days: earlier, maxDays: 36500,
      description: 'Add a hypothetical order before the current customer tenure to change it.'};
  }
  if (returning && feature === 'avg_purchase_value_90d') return spend('spend_90d');
  if (returning && feature === 'avg_purchase_value_365d') return spend('spend_365d');
  if (returning && /^(prior_total_spend|prior_mean_purchase_value|prior_max_purchase_value|prior_min_purchase_value|prior_std_purchase_value|spend_per_year)$/.test(feature)) {
    return spend('prior_total');
  }
  if (returning && feature === 'days_since_previous_purchase') return {...orders, days: Math.max(1, Math.min(14, Math.floor(request.history.recency_days ?? 15) - 1))};
  if (returning && /^(purchase_count_|days_since_previous_purchase|prior_purchase_count|purchases_per_year|recent_count_share|recency_ratio|recent_count_x_value|expected_spend_90d|customer_tenure_days|prior_mean_gap_days|prior_std_gap_days|gap_cv|value_cv|max_vs_mean|min_vs_mean|avg_purchase_value_ratio)/.test(feature)) return orders;
  if (feature === 'value_per_line' || feature === 'N_ Detalhes') {
    return {operation: 'line_count', value: request.purchase.line_count + 2, description: 'Change the number of order lines; the model recalculates net value per line.'};
  }
  const components = {'Total Desc_ Linha': 'line_discount', discount_pct: 'line_discount', 'Total Liquido': 'net_amount',
    'Total Imp_': 'tax_amount', margin_pct: 'cost'};
  const component = components[feature];
  if (component) {
    const original = request.purchase[component];
    return {operation: component, value: original == null ? '10.00' : (original * 1.1 + 1).toFixed(2),
      description: 'Change this order component. Related known totals will be reconciled.'};
  }
  if (/^(purchase_(year|month|day_of_week)|days_until_)/.test(feature)) {
    const date = new Date(request.purchase.purchase_date);
    date.setUTCDate(date.getUTCDate() + (feature === 'purchase_year' ? 365 : feature === 'purchase_day_of_week' ? 1 : 35));
    return {operation: 'purchase_date', value: date.toISOString().slice(0, 10),
      description: 'Change the purchase date; customer history will be prepared for that date when possible.'};
  }
  if (['payment_type', 'transport_method', 'salesperson'].includes(feature)) {
    return {operation: feature, description: 'Choose a different recorded category for this order.'};
  }
  return {operation: 'locked_factor', description: 'This factor depends on the purchase date or information that must be prepared in the Lab.'};
}

function registerScenarioFactors(model, groups, request) {
  const displayed = [...groups].filter(group => group.contribution !== 0)
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 3);
  const options = displayed.map(group => {
    const option = document.createElement('option');
    option.value = `factor:${model}:${group.group_id}`;
    option.textContent = group.label;
    scenarioFactors.set(option.value, {...scenarioPlan(group, request), label: group.label});
    return option;
  });
  const control = document.querySelector('#scenario-operation');
  const previous = control.value;
  document.querySelector(`#scenario-${model}-factors`).replaceChildren(...options);
  if (scenarioFactors.has(previous)) control.value = previous;
}

function applyScenarioFactor() {
  const choice = scenarioFactors.get(document.querySelector('#scenario-operation').value);
  const note = document.querySelector('#scenario-suggestion');
  note.hidden = !choice;
  document.querySelector('#scenario-history-days').max = String(choice?.maxDays ?? 365);
  if (!choice) {
    document.querySelector('#scenario-history-days').value = '14';
    return;
  }
  note.textContent = `${choice.label} · ${choice.description}`;
  if (choice.operation === 'prior_orders') {
    document.querySelector('#scenario-history-count').value = '2';
    document.querySelector('#scenario-history-days').value = String(choice.days ?? 14);
    const history = scenarioBaseline.purchase.history;
    document.querySelector('#scenario-history-amount').value = Math.max(history.prior_total / history.prior_count, 0.01).toFixed(2);
  } else if (choice.value != null) {
    document.querySelector(choice.operation === 'purchase_date' ? '#scenario-date' : '#scenario-value').value = choice.value;
  }
}

for (const id of ['scenario-date', 'scenario-value', 'scenario-history-count', 'scenario-history-amount', 'scenario-history-days']) {
  document.getElementById(id).addEventListener('input', scenarioCategoryChanged);
}
document.querySelector('#scenario-operation').addEventListener('change', scenarioOperationChanged);
document.querySelector('#scenario-category').addEventListener('change', scenarioCategoryChanged);
document.querySelector('#scenario-amount').addEventListener('input', scenarioCategoryChanged);
document.querySelector('#scenario-terms').addEventListener('change', invalidateScenarioComparison);
document.querySelector('#compare-scenario').addEventListener('click', compareScenario);
function openScenario(factorKey = null) {
  const section = document.querySelector('#view-scenarios');
  const select = document.querySelector('#scenario-operation');
  if (factorKey) {
    const factor = scenarioFactors.get(factorKey);
    if (!scenarioBaseline || !factor || factor.operation === 'locked_factor') return;
    select.value = factorKey;
    if (scenarioOptions) scenarioOperationChanged();
    else { applyScenarioFactor(); syncScenarioReadiness(); }
  } else if (section.hidden && !scenarioFactors.has(select.value)) {
    const first = [...scenarioFactors].find(([, plan]) => plan.operation !== 'locked_factor');
    if (first) {
      select.value = first[0];
      if (scenarioOptions) scenarioOperationChanged();
      else { applyScenarioFactor(); syncScenarioReadiness(); }
    }
  }
  section.hidden = false;
  document.querySelector('#scenarios-title').focus({preventScroll: true});
  section.scrollIntoView({block: 'start', behavior: motionAllowed() ? 'smooth' : 'auto'});
}
document.querySelector('#open-scenario').addEventListener('click', () => openScenario());

document.querySelector('#close-scenario').addEventListener('click', () => {
  document.querySelector('#view-scenarios').hidden = true;
  document.querySelector('#open-scenario').focus();
});

function syncPurchaseDate() {
  const selectedDate = field('purchase.purchase_date').value;
  const heading = document.querySelector('#lab-selected-date');
  heading.dateTime = selectedDate;
  heading.textContent = selectedDate
    ? new Intl.DateTimeFormat('en-GB', {dateStyle: 'medium', timeZone: 'UTC'}).format(new Date(selectedDate))
    : 'Select a purchase date';
}

function clearCatalogueContext() {
  catalogueContext = null;
  historyRequest?.abort();
  historyRequest = null;
  document.querySelector('#catalogue-predictor-context').hidden = true;
  document.querySelector('#catalogue-predictor-description').textContent = '';
  document.querySelector('#history-status').hidden = true;
  historyPreparedFor = null;
  syncHistoryConfirmation();
  form.classList.remove('has-selected-customer');
}

async function prepareHistory() {
  historyRequest?.abort();
  historyRequest = null;
  const purchaseDate = field('purchase.purchase_date').value;
  document.querySelectorAll('#manual-history input').forEach(input => { input.value = ''; });
  field('history.source').value = 'not_provided';
  historyPreparedFor = null;
  field('available_at_purchase').checked = false;
  const status = document.querySelector('#history-status');
  status.hidden = !catalogueContext;
  syncContext();
  if (!catalogueContext || !purchaseDate || !field('purchase.purchase_date').validity.valid) {
    status.hidden = true;
    return;
  }
  const controller = new AbortController();
  historyRequest = controller;
  status.textContent = 'Preparing recorded purchase history…';
  const query = new URLSearchParams({as_of: purchaseDate});
  try {
    const {response, data} = await fetchJSON(
      `/api/portfolio/customers/${encodeURIComponent(catalogueContext.customer_id)}/history?${query}`,
      {signal: controller.signal});
    if (controller.signal.aborted) return;
    if (!response.ok) throw new Error();
    if (data.reference) {
      for (const key of ['amount_paid', 'line_count']) {
        const input = field(`purchase.${key}`);
        if (!input.value && data.reference[key] != null) input.value = data.reference[key];
      }
    }
    const history = data.history;
    field('history.source').value = 'manual_snapshot';
    field('history.as_of').value = history.as_of;
    for (const [key] of historyFields) field(`history.${key}`).value = history[key] ?? '';
    const missing = [...mandatoryHistory].filter(key => history[key] == null);
    const coverage = new Intl.DateTimeFormat('en-GB', {dateStyle: 'long', timeZone: 'UTC'})
      .format(new Date(data.coverage_through));
    const note = document.createElement('span');
    note.textContent = missing.length
      ? `Recorded through ${coverage}. Review the required fields we could not reconstruct.`
      : `Recorded history ready · through ${coverage}.`;
    const review = document.createElement('button');
    review.type = 'button';
    review.className = 'text-button';
    review.textContent = 'Review history';
    review.setAttribute('aria-controls', 'history-details');
    review.addEventListener('click', () => {
      const details = document.querySelector('#history-details');
      details.open = true;
      details.querySelector('summary').focus();
    });
    status.replaceChildren(note, review);
    historyPreparedFor = history.as_of;
    document.querySelector('#history-gap').textContent =
      `This simulation assumes no further purchases after ${coverage}. Review the history to include any you know about.`;
    document.querySelector('#history-details').open = missing.length > 0;
    syncContext();
  } catch {
    if (controller.signal.aborted) return;
    status.textContent = 'Recorded history unavailable. Enter the facts you know under Review purchase history.';
    field('history.source').value = 'manual_snapshot';
    field('history.as_of').value = purchaseDate;
    document.querySelector('#history-details').open = true;
    syncContext();
  } finally {
    if (historyRequest === controller) historyRequest = null;
  }
}

function openCustomerPredictor(profile) {
  form.reset();
  invalidateResult();
  form.classList.add('has-selected-customer');
  catalogueContext = {customer_id: profile.customer_id, company_name: profile.company_name};
  field('customer.kind').value = 'returning';
  field('customer.customer_id').value = profile.customer_id;
  syncContext();
  document.querySelector('#catalogue-predictor-description').textContent =
    [profile.company_name ?? profile.customer_id, profile.commercial_region?.match(/\bRG\d+/)?.[0]].filter(Boolean).join(' · ');
  document.querySelector('#catalogue-predictor-context').hidden = false;
  location.hash = 'predictor';
  navigate();
  prepareHistory();
}

const labSearch = document.querySelector('#lab-customer-query');
const labResults = document.querySelector('#lab-customer-results');
let labTimer;
let labVersion = 0;
labSearch.addEventListener('input', () => {
  clearTimeout(labTimer);
  const version = ++labVersion;
  labResults.replaceChildren();
  const query = labSearch.value.trim();
  if (!query) return;
  labTimer = setTimeout(async () => {
    try {
      const params = new URLSearchParams({query, history: 'observed', limit: '8'});
      const {response, data} = await fetchJSON(`/api/portfolio/customers?${params}`);
      if (labVersion !== version) return;
      if (!response.ok) throw new Error();
      for (const customer of data.items) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'text-button';
        button.textContent = customer.company_name ?? customer.customer_id;
        button.addEventListener('click', () => {
          labSearch.value = '';
          labResults.replaceChildren();
          openCustomerPredictor(customer);
        });
        labResults.append(button);
      }
      if (!data.items.length) labResults.textContent = 'No customers found.';
    } catch {
      if (labVersion === version) labResults.textContent = 'Customer search unavailable. Try again.';
    }
  }, 230);
});

document.querySelector('#clear-catalogue-context').addEventListener('click', () => {
  form.reset();
  field('customer.kind').value = 'returning';
  syncContext();
  labSearch.focus();
});
const customerExplorer = createCustomerExplorer({fetchJSON, onPredictor: openCustomerPredictor});
const cockpit = createCockpit({fetchJSON, customerExplorer});
initializePointerMotion();
cockpit.initialize();
customerExplorer.initialize();
syncContext();
resetResult();
navigate();
loadPurchaseCategorySuggestions();
