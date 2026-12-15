// UI envelopes and presentation only. All inference uses the saved backend pipeline.
import {createCustomerExplorer} from './customers.js';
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
      input.step = kind === 'count' ? '1' : kind === 'days' ? 'any' : '0.01';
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
  submit.firstChild.textContent = busy ? 'Processing purchase…' : 'Predict repeat purchase';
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
    item.textContent = `${name || 'Purchase context'}: ${text}`;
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
  document.querySelector('#probability-value').textContent = '—';
  document.querySelector('#decision-value').textContent = '—';
  document.querySelector('#spend-value').textContent = '-';
  document.querySelector('#spend-note').textContent = 'Awaiting a model prediction';
  document.querySelector('#threshold-note').textContent = 'Saved decision threshold will be used';
  document.querySelector('#probability-note').textContent = 'Awaiting a model prediction';
  document.querySelector('#prediction-diagnostics').replaceChildren();
  setResult('Ready for a purchase', 'Predictions require the approved fitted classifier. Its readiness is shown below.');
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
  document.querySelector('#threshold-note').textContent = `Decision threshold: ${value.threshold}`;
  const diagnostics = document.querySelector('#prediction-diagnostics');
  diagnostics.replaceChildren();
  for (const note of result.diagnostics || []) {
    const item = document.createElement('li');
    item.textContent = note;
    diagnostics.append(item);
  }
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
  setResult('Prediction complete', 'Repeat probability and conditional spending are separate model outputs.');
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
    ? 'A returning customer needs historical context, not just a customer reference.'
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
  if (['customer.customer_id', 'customer.kind'].includes(event.target.name)) syncContext();
  invalidateResult();
  document.querySelector('#example-notice').hidden = true;
});
form.addEventListener('change', () => { invalidateResult(); syncContext(); });
form.addEventListener('reset', () => {
  historyIdentity = null; // Native reset clears history; the next sync binds the new identity.
  clearCatalogueContext();
  invalidateResult();
  document.querySelector('#example-notice').hidden = true;
  // Reset defaults are applied after the reset event.
  queueMicrotask(syncContext);
});

function requestEnvelope() {
  const result = {
    schema_version: '1.0',
    available_at_purchase: field('available_at_purchase').checked,
    customer: {kind: customerMode()},
    purchase: {},
    history: {source: customerMode() === 'new' ? 'none' : field('history.source').value},
  };
  for (const input of form.querySelectorAll('input:not([type=radio]):not([type=checkbox]), select')) {
    if (input.disabled || input.value.trim() === '') continue;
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
  setResult('Processing your purchase', 'Validating inputs and requesting the saved classifier. No training takes place.');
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
      setResult('Purchase details validated', data.error.message);
    } else if (!response.ok) {
      throw new Error(data.error?.message || 'The request could not be completed. Please retry.');
    } else {
      renderPrediction(data);
      lastSuccessfulPrediction = {purchase: structuredClone(snapshot), classification: structuredClone(data.classification), regression: structuredClone(data.regression)};
      document.querySelector('#explain-regression').disabled = data.regression.status !== 'available';
      document.querySelector('#regression-explanation-status').textContent = data.regression.status === 'available' ? 'Ready to explain conditional spending.' : data.regression.status === 'not_applicable' ? 'Not applicable: no repeat purchase predicted.' : 'Conditional spending is unavailable.';
      document.querySelector('#explain-last').disabled = false;
      document.querySelector('#local-explanation-status').textContent = 'Ready to explain this successful prediction.';
      useScenarioBaseline();
    }
  } catch (error) {
    if (version !== requestVersion) return;
    const message = error.name === 'AbortError' ? 'The request timed out. Check the backend connection and retry.'
      : error instanceof TypeError ? 'Cannot reach the API. Check the server is running and retry.' : error.message;
    resetResult();
    setResult('Request could not be completed', message);
    showErrors(message);
  } finally {
    clearTimeout(timer);
    if (version === requestVersion) { setBusy(false); pendingPrediction = null; }
  }
});

document.querySelector('#load-example').addEventListener('click', () => {
  form.reset();
  field('customer.kind').value = 'new';
  field('purchase.purchase_date').value = '2025-06-02';
  field('purchase.amount_paid').value = '1250.00';
  field('purchase.line_count').value = '8';
  syncContext();
  document.querySelector('#example-notice').hidden = false;
});

function navigate() {
  const name = ['customers', 'predictor', 'explainability', 'scenarios'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'predictor';
  document.querySelectorAll('.view').forEach(view => { view.hidden = view.id !== `view-${name}`; });
  document.querySelectorAll('[data-view]').forEach(link => {
    const selected = link.dataset.view === name;
    link.classList.toggle('active', selected);
    if (selected) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  const title = {customers: 'Customer Explorer', predictor: 'Purchase Predictor', explainability: 'Model Explainability', scenarios: 'Scenario Lab'}[name];
  document.querySelector('#breadcrumb').textContent = title;
  document.title = `${title} · Everything & Then Some`;
}
window.addEventListener('hashchange', navigate);
function statusLabel(status) {
  return {available: 'Available', unavailable: 'Unavailable', not_implemented: 'Not implemented'}[status] || 'Unknown';
}
async function refreshCapabilities() {
  const text = document.querySelector('#connection-text');
  const retry = document.querySelector('#retry-connection');
  text.textContent = 'Connecting to backend';
  retry.hidden = true;
  try {
    const [health, capabilities] = await Promise.all([fetchJSON('/api/health'), fetchJSON('/api/capabilities')]);
    if (!health.response.ok || health.data.status !== 'ok' || !capabilities.response.ok || capabilities.data.schema_version !== '1.0') throw new Error('Unexpected status response');
    const data = capabilities.data;
    if (!data.classification || !data.regression || !data.explainability || !data.scenario_lab) throw new Error('Incomplete capability response');
    text.textContent = 'Backend connected';
    document.querySelector('#api-readiness').textContent = 'Available';
    document.querySelector('#classification-readiness').textContent = statusLabel(data.classification.status);
    document.querySelector('#regression-readiness').textContent = 'See prediction';
    const researchStates = [data.scenario_lab.status, ...Object.values(data.explainability).map(value => value.status)];
    document.querySelector('#research-readiness').textContent = researchStates.every(state => state === 'not_implemented') ? 'Not implemented' : 'See capabilities';
    for (const id of ['connection-dot', 'api-dot']) document.querySelector(`#${id}`).className = 'status-dot online';
  } catch {
    text.textContent = 'Backend unreachable';
    document.querySelector('#api-readiness').textContent = 'Unavailable';
    for (const id of ['classification-readiness', 'regression-readiness', 'research-readiness']) document.querySelector(`#${id}`).textContent = 'Unknown';
    for (const id of ['connection-dot', 'api-dot']) document.querySelector(`#${id}`).className = 'status-dot offline';
    retry.hidden = false;
  }
}
document.querySelector('#retry-connection').addEventListener('click', refreshCapabilities);

// Purchase snapshots stay in memory only. Any Predictor edit invalidates local XAI.
function invalidateExplanation() {
  explanationVersion += 1;
  pendingExplanation?.abort();
  pendingExplanation = null;
  lastSuccessfulPrediction = null;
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
      width, height: 20, fill: row[key] < 0 ? '#b54b43' : '#287a70'}));
    svg.append(node('text', {x: 750, y, fill: 'currentColor', 'font-size': 14}, shapNumber(row[key])));
  });
  document.querySelector(id).replaceChildren(svg);
}

function renderLocalExplanation(data, prediction) {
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
  document.querySelector('#local-explanation').hidden = true;
  document.querySelector('#local-explanation-status').textContent = 'Computing verified SHAP for the submitted purchase…';
  try {
    const {response, data} = await fetchJSON('/api/explain/classification', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(snapshot.purchase), signal: controller.signal,
    });
    if (!explanationIsCurrent(version, snapshot)) return;
    if (!response.ok) throw new Error(data.error?.message || 'Explanation unavailable.');
    renderLocalExplanation(data, snapshot.classification);
    document.querySelector('#local-explanation-status').textContent = 'Verified actual-model SHAP. No causal interpretation.';
  } catch (error) {
    if (!explanationIsCurrent(version, snapshot)) return;
    document.querySelector('#local-explanation').hidden = true;
    document.querySelector('#local-explanation-status').textContent = error.name === 'AbortError' ? 'Explanation timed out. Retry.' : error.message;
  } finally {
    clearTimeout(timer);
    if (explanationIsCurrent(version, snapshot)) {
      document.querySelector('#explain-last').disabled = false;
      pendingExplanation = null;
    }
  }
}

function renderGlobalExplanation(data) {
  if (data.method !== 'shap.LinearExplainer/independent' || data.output_scale !== 'log_odds'
      || !data.model_id || !data.reference_id || !data.groups.length || data.importance.length !== 38) {
    throw new Error('Invalid global explanation contract.');
  }
  document.querySelector('#global-reference-info').textContent =
    `${data.cohort.row_count} development purchases, ${data.cohort.date_min} to ${data.cohort.date_max}; ${data.cohort.weighting}. ${data.model_id}; ${data.reference_id}.`;
  renderShapBars('#global-shap-chart', data.groups, 'mean_absolute_shap', false);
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
    document.querySelector('#global-explanation-status').textContent = 'Actual final-classifier reference summary. Descriptive, not performance evaluation.';
  } catch (error) {
    document.querySelector('#global-explanation').hidden = true;
    document.querySelector('#global-explanation-status').textContent = error.message;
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
  return value.replace(/^(numeric|categorical|rare_categorical|frequency)__/, '').replaceAll('_', ' ');
}
async function explainRegression() {
  const snapshot = lastSuccessfulPrediction;
  if (!snapshot || snapshot.regression.status !== 'available') return;
  const version = explanationVersion;
  const button = document.querySelector('#explain-regression');
  const status = document.querySelector('#regression-explanation-status');
  button.disabled = true;
  document.querySelector('#regression-local').hidden = true;
  status.textContent = 'Computing verified conditional spending SHAP...';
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
    const groups = Object.entries(e.groups).map(([label, contribution]) => ({label: regressionLabel(label), contribution}));
    const groupSum = groups.reduce((total, item) => total + item.contribution, 0);
    if (!Number.isFinite(sum) || !Number.isFinite(groupSum) || Math.abs(sum - groupSum) > 1e-8
        || Math.abs(e.baseline_eur + sum - e.raw_prediction_eur) > 1e-8
        || Math.abs(e.raw_prediction_eur + e.clipping_adjustment_eur - e.conditional_spend_90d) > 1e-8
        || Math.abs(Math.max(0, e.raw_prediction_eur) - e.conditional_spend_90d) > 1e-8
        || Math.abs(e.conditional_spend_90d - snapshot.regression.conditional_spend_90d) > 1e-8)
      throw new Error('Regression explanation reconstruction failed.');
    document.querySelector('#regression-local-summary').textContent = `Baseline: ${exactEuro(e.baseline_eur)}; raw Lasso: ${exactEuro(e.raw_prediction_eur)}; nonnegative clipping adjustment: ${exactEuro(e.clipping_adjustment_eur)}; final conditional spend: ${exactEuro(e.conditional_spend_90d)}.`;
    renderShapBars('#regression-local-chart', groups, 'contribution', true, 'EUR');
    renderShapList('#regression-local-groups', groups, item => `${item.label}: ${exactEuro(item.contribution)}`);
    renderShapList('#regression-local-details', e.contributions, item => `${regressionLabel(item.feature)} [${item.feature}]: ${exactEuro(item.contribution_eur)}`);
    document.querySelector('#regression-local').hidden = false;
    status.textContent = 'Verified raw-model SHAP; clipping is reported separately. Not causal.';
  } catch (error) {
    if (explanationIsCurrent(version, snapshot)) status.textContent = error.message || 'Regression explanation unavailable.';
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
    renderShapBars('#regression-global-chart', groups, 'importance', false, 'EUR');
    renderShapList('#regression-global-groups', groups, item => `${item.label}: ${exactEuro(item.importance)} mean absolute SHAP`);
    document.querySelector('#regression-global').hidden = false;
    status.textContent = 'Historical descriptive reference; not an independent evaluation.';
  } catch (error) { status.textContent = error.message || 'Regression global explanation unavailable.'; }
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
  // The only authority for control enablement, including after edits/errors/aborts.
  const operation = document.querySelector('#scenario-operation').value;
  const category = document.querySelector('#scenario-category');
  const terms = document.querySelector('#scenario-terms');
  const loaded = Boolean(scenarioBaseline && scenarioOptions);
  const matched = loaded && scenarioOptions.model_id === scenarioBaseline.classification.model_id
    && scenarioOptions.threshold === scenarioBaseline.classification.threshold;
  const identity = matched && operation === 'identity';
  const choices = matched && ['payment_type', 'transport_method'].includes(operation)
    ? scenarioOptions.categories[operation] : [];
  const original = scenarioBaseline?.purchase.purchase[operation];
  const editable = Boolean(matched && Array.isArray(choices) && choices.includes(original));
  const replacement = editable && choices.includes(category.value) && category.value !== original;
  const ready = Boolean((identity || (replacement && terms.checked)) && !pendingScenario);
  document.querySelector('#scenario-operation').disabled = !matched;
  category.disabled = !editable;
  terms.disabled = !editable;
  terms.required = editable;
  if (!editable) terms.checked = false;
  document.querySelector('#compare-scenario').disabled = !ready;
  document.querySelector('#scenario-original-category').textContent = editable ? `Original category: ${original}` : '';
  let reason;
  if (!scenarioBaseline) reason = 'Run a valid prediction before comparing scenarios.';
  else if (!scenarioOptions) reason = 'Scenario options are not ready. Check the status message below.';
  else if (!matched) reason = 'Model identity changed. Run a fresh prediction.';
  else if (pendingScenario) reason = 'Comparison in progress. Editing options cancels it.';
  else if (identity) reason = 'Identity control is ready: no category change or confirmation is required.';
  else if (!editable) reason = 'This edit needs a known retained original category. Enter an explicitly known category in Predictor and predict again; missing or unseen values cannot be repaired here.';
  else if (!replacement) reason = 'Choose an alternative category different from the original.';
  else if (!terms.checked) reason = 'Required: confirm that every other recorded purchase term remains valid and unchanged.';
  else reason = 'Ready to compare this category change. Commercial feasibility is your confirmation, not an app verification.';
  document.querySelector('#scenario-requirements').textContent = reason;
  return ready;
}

function resetScenarioBaseline() {
  invalidateScenarioComparison();
  scenarioBaseline = null;
  scenarioOptions = null;
  document.querySelector('#scenario-operation').value = 'identity';
  document.querySelector('#scenario-category').replaceChildren();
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
    `Locked successful purchase dated ${snapshot.purchase.purchase.purchase_date}; ${snapshot.classification.model_id}.`;
  document.querySelector('#scenario-baseline-inputs').textContent = JSON.stringify(snapshot.purchase, null, 2);
  document.querySelector('#scenario-status').textContent = 'Loading model-bound scenario options…';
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
    document.querySelector('#scenario-status').textContent = 'Ready for an identity control or one approved categorical edit.';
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
  const operation = document.querySelector('#scenario-operation').value;
  const select = document.querySelector('#scenario-category');
  select.replaceChildren();
  document.querySelector('#scenario-terms').checked = false;
  const placeholder = document.createElement('option');
  placeholder.value = '';
  placeholder.textContent = 'Choose an alternative category';
  placeholder.disabled = true;
  placeholder.selected = true;
  select.append(placeholder);
  select.value = '';
  if (scenarioBaseline && scenarioOptions && ['payment_type', 'transport_method'].includes(operation)) {
    const original = scenarioBaseline.purchase.purchase[operation];
    const choices = scenarioOptions.categories[operation];
    for (const value of Array.isArray(choices) && choices.includes(original) ? choices : []) {
      if (value === original) continue; // Use the explicit identity operation for no-op controls.
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      select.append(option);
    }
  }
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
    document.querySelector('#purchase-category-help').textContent = 'Retained model-category suggestions are available for payment and transport. Choose only an explicitly known purchase fact; blank and other values remain supported for prediction, but cannot be the original category for a categorical scenario.';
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
  const describe = value => `${shapNumber(value.probability * 100)}% repeat-purchase probability; ${value.decision ? 'repeat purchase predicted' : 'no repeat purchase predicted'}; decision threshold ${value.threshold}.`;
  document.querySelector('#scenario-before').textContent = describe(before);
  document.querySelector('#scenario-after').textContent = describe(after);
  document.querySelector('#scenario-delta').textContent = `Probability change (percentage points): ${shapNumber(data.delta_probability_pp)} (alternative minus baseline).`;
  document.querySelector('#scenario-crossing').textContent = `Classification decision change: ${crossing.replaceAll('_', ' ')}.`;
  document.querySelector('#scenario-representation').textContent = data.representation_changed
    ? 'Selected model representation changed. A probability change need not cross the saved threshold.'
    : data.changes.length ? 'Raw category changed, but the selected model representation and prediction are unchanged.'
      : 'Identity control: no raw input or selected representation changed.';
  renderShapList('#scenario-changes', data.changes, item => `${item.public_field} [${item.raw_field}]: ${item.before} → ${item.after}`);
  renderShapList('#scenario-selected-changes', data.selected_features_changed, item => item);
  renderShapList('#scenario-warnings', data.warnings, item => item);
  document.querySelector('#scenario-result').hidden = false;
}

async function compareScenario() {
  if (!scenarioBaseline || !scenarioOptions) return;
  invalidateScenarioComparison();
  if (!syncScenarioReadiness()) return;
  const snapshot = scenarioBaseline;
  const version = scenarioVersion;
  const operation = document.querySelector('#scenario-operation').value;
  const confirmed = document.querySelector('#scenario-terms').checked;
  const request = {baseline: snapshot.purchase, expected_model_id: snapshot.classification.model_id,
    modification: operation === 'identity' ? null : {field: operation, value: document.querySelector('#scenario-category').value},
    terms_unchanged_confirmed: confirmed};
  const controller = new AbortController();
  pendingScenario = controller;
  const timer = setTimeout(() => controller.abort(), 10000);
  syncScenarioReadiness();
  document.querySelector('#scenario-status').textContent = 'Comparing two isolated purchases with the same frozen classifier…';
  try {
    const {response, data} = await fetchJSON('/api/scenarios/classification', {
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
    document.querySelector('#scenario-status').textContent = 'Actual predictive sensitivity only. No causal, retention or revenue recommendation.';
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

document.querySelector('#scenario-operation').addEventListener('change', scenarioOperationChanged);
document.querySelector('#scenario-category').addEventListener('change', scenarioCategoryChanged);
document.querySelector('#scenario-terms').addEventListener('change', invalidateScenarioComparison);
document.querySelector('#compare-scenario').addEventListener('click', compareScenario);

function clearCatalogueContext() {
  catalogueContext = null;
  document.querySelector('#catalogue-predictor-context').hidden = true;
  document.querySelector('#catalogue-predictor-description').textContent = '';
}

function openCustomerPredictor(profile, kind) {
  if (!['new', 'returning'].includes(kind)) return;
  // An explicit workflow choice, not a kind inferred from catalogue membership.
  form.reset();
  invalidateResult();
  catalogueContext = {customer_id: profile.customer_id, company_name: profile.company_name};
  field('customer.kind').value = kind;
  field('customer.customer_id').value = kind === 'returning' ? profile.customer_id : '';
  field('history.source').value = 'not_provided';
  field('available_at_purchase').checked = false;
  syncContext();
  document.querySelector('#catalogue-predictor-description').textContent =
    `Selected catalogue reference ${profile.customer_id}: ${profile.company_name ?? 'Company name unavailable'}. You explicitly chose ${kind === 'new' ? 'first purchase' : 'returning purchase'}. ${kind === 'returning' ? 'Only the catalogue ID was filled; a valid dated history snapshot is still required.' : 'The catalogue ID is business context only; it is not supplied as a first-purchase model identity.'} Names, coded geography and registration year are not predictors. Catalogue snapshot date is unknown: verify purchase-time availability independently.`;
  document.querySelector('#catalogue-predictor-context').hidden = false;
  location.hash = 'predictor';
  navigate();
}

document.querySelector('#clear-catalogue-context').addEventListener('click', () => { form.reset(); invalidateResult(); syncContext(); });
const customerExplorer = createCustomerExplorer({fetchJSON, onPredictor: openCustomerPredictor, onSelectionChange: invalidateResult});
customerExplorer.initialize();
syncContext();
resetResult();
navigate();
refreshCapabilities();
loadPurchaseCategorySuggestions();
