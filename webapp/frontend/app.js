// UI envelopes and presentation only. All inference uses the saved backend pipeline.
const form = document.querySelector('#purchase-form');
const submit = document.querySelector('#submit-purchase');
const summary = document.querySelector('#form-errors');
let pendingPrediction = null;
let requestVersion = 0;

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
  submit.firstChild.textContent = busy ? 'Processing purchase…' : 'Predict return';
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
  document.querySelector('#threshold-note').textContent = 'Saved threshold will be used';
  document.querySelector('#probability-note').textContent = 'Awaiting a verified model prediction';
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
  document.querySelector('#decision-value').textContent = value.decision ? 'Repeat predicted' : 'No repeat predicted';
  document.querySelector('#threshold-note').textContent = `Saved threshold: ${value.threshold}`;
  const diagnostics = document.querySelector('#prediction-diagnostics');
  diagnostics.replaceChildren();
  for (const note of result.diagnostics || []) {
    const item = document.createElement('li');
    item.textContent = note;
    diagnostics.append(item);
  }
  setResult('Classification complete', 'Regularized Logistic Regression · next 90 days. Regression remains unavailable.');
}
const mandatoryHistory = new Set(['tenure_days', 'prior_count', 'prior_total',
  'count_30d', 'spend_30d', 'count_90d', 'spend_90d',
  'count_180d', 'spend_180d', 'count_365d', 'spend_365d']);
function syncContext() {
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
  requestVersion += 1;
  pendingPrediction?.abort();
  pendingPrediction = null;
  setBusy(false);
  clearErrors();
  resetResult();
}
form.addEventListener('input', () => {
  invalidateResult();
  document.querySelector('#example-notice').hidden = true;
});
form.addEventListener('change', syncContext);
form.addEventListener('reset', () => {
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
    const {response, data} = await fetchJSON('/api/predict', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(requestEnvelope()), signal: controller.signal,
    });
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
  const name = ['predictor', 'explainability', 'scenarios'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'predictor';
  document.querySelectorAll('.view').forEach(view => { view.hidden = view.id !== `view-${name}`; });
  document.querySelectorAll('[data-view]').forEach(link => {
    const selected = link.dataset.view === name;
    link.classList.toggle('active', selected);
    if (selected) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  const title = {predictor: 'Purchase Predictor', explainability: 'Model Explainability', scenarios: 'Scenario Lab'}[name];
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
    document.querySelector('#regression-readiness').textContent = statusLabel(data.regression.status);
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
syncContext();
resetResult();
navigate();
refreshCapabilities();
