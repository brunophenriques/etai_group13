const assert = require('node:assert/strict');
const path = require('node:path');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const url = process.env.COCKPIT_URL || 'http://127.0.0.1:8016/';
const shot = process.env.COCKPIT_SCREENSHOTS;
const options = {headless: true, ...(process.env.BROWSER_PATH ? {executablePath: process.env.BROWSER_PATH} : {})};
const visible = (page, selector) => page.locator(selector).first().waitFor({state: 'visible'});
const selected = (page, name) => page.locator('[name="' + name + '"]');
async function profile(page) {
  const row = page.locator('#campaign-results button').first();
  await row.focus();
  await page.keyboard.press('Enter');
  const open = page.getByRole('button', {name: 'View customer'});
  await open.click();
  await visible(page, '#customer-purchases li');
  await visible(page, '#customer-campaign-evidence');
  await page.keyboard.press('Escape');
  await page.locator('#customer-profile').waitFor({state: 'hidden'});
  assert.equal(await open.evaluate(el => el === document.activeElement), true);
  await open.click();
  await visible(page, '#customer-purchases li');
}
async function overviewToCampaign(page) {
  await page.goto(url);
  await page.waitForFunction(() => document.getElementById('map-region-select').options.length === 38);
  assert.match(await page.locator('#metric-catalogue').innerText(), /1[,.]143/);
  assert.equal(await page.locator('#metric-history').innerText(), '607');
  assert.match(await page.locator('#region-remainder').innerText(), /32.*12/);
  await page.locator('#catalogue-metric-trigger').click();
  await visible(page, '#catalogue-metric-detail');
  assert.match(await page.locator('#catalogue-metric-summary').innerText(), /607.*536/);
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#catalogue-metric-detail').isVisible(), false);
  assert.equal(await page.locator('#catalogue-metric-trigger').evaluate(el => el === document.activeElement), true);
  await page.locator('#metric-history').click();
  await page.waitForURL(/#customers/);
  await visible(page, '#customer-results tr');
  assert.equal(await page.locator('#customer-territory-filter').inputValue(), 'all');
  await page.locator('[data-view="overview"]').click();
  await page.waitForURL(/#overview/);
  if (await page.evaluate(() => matchMedia('(hover: hover) and (pointer: fine)').matches)) {
    const canvas = page.locator('#zone-map canvas');
    await canvas.hover();
    await visible(page, '#map-hover-preview');
    assert.match(await page.locator('#map-hover-preview').innerText(), /customers/);
    const card = page.locator('#campaign-preview a').first();
    await card.hover();
    await page.waitForFunction(() => document.querySelector('#campaign-preview a').style.getPropertyValue('--motion-x') !== '');
  }
  const select = page.locator('#map-region-select');
  await select.focus();
  await page.keyboard.press('Home');
  await page.keyboard.press('ArrowDown');
  await visible(page, '#zone-detail');
  assert.match(await page.locator('#zone-count').innerText(), /301/);
  await page.locator('#map-zoom-in').click();
  await page.waitForFunction(() => document.querySelector('#zone-map canvas').classList.contains('is-zoomed'));
  await page.locator('#map-reset').click();
  await page.waitForFunction(() => !document.querySelector('#zone-map canvas').classList.contains('is-zoomed'));
  await page.locator('#zone-campaigns').click();
  await page.waitForURL(/#campaigns\/win-back/);
  await visible(page, '#campaign-results button');
  assert.equal(await page.locator('#campaign-zone').count(), 1);
  assert.match(await page.locator('#campaign-audience-date').innerText(), /15 Feb 2025/);
  assert.match(await page.locator('#campaign-review').innerText(), /Beyond the 90-day mark/);
  assert.match(await page.locator('#campaign-review').innerText(), /Total recorded spend/);
  assert.equal(await page.locator('#campaign-priority').inputValue(), 'observed_total_spend');
}
async function predict(page, amount) {
  await selected(page, 'purchase.amount_paid').fill(amount);
  await selected(page, 'purchase.line_count').fill('3');
  if (await selected(page, 'available_at_purchase').isVisible()) await selected(page, 'available_at_purchase').check();
  await page.locator('#submit-purchase').click();
  try {
    await page.waitForFunction(() => document.getElementById('result-title').textContent === 'Prediction complete', null, {timeout: 20000});
  } catch (error) {
    throw new Error(await page.locator('#form-errors').textContent() || String(error));
  }
  await visible(page, '#local-explanation');
}
(async () => {
  const browser = await chromium.launch(options);
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url);
    await visible(page, '#campaign-preview a');
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-overview.png'), fullPage: true});
    await overviewToCampaign(page);
    const itemSpend = async () => (await page.locator('#campaign-results .campaign-customer-signal').allTextContents())
      .map(value => Number(value.replace(/[€,]/g, ''))).filter(Number.isFinite);
    let amounts = await itemSpend();
    assert.deepEqual(amounts, [...amounts].sort((a, b) => b - a));
    for (const key of ['observed_average_spend', 'observed_total_spend']) {
      const expected = page.waitForResponse(response => response.url().includes(`sort_by=${key}`) && response.ok());
      await page.locator('#campaign-priority').selectOption(key);
      await expected;
      await visible(page, '#campaign-results button');
      amounts = await itemSpend();
      assert.deepEqual(amounts, [...amounts].sort((a, b) => b - a));
    }
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-win-back.png'), animations: 'disabled'});
    await profile(page);
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-profile.png'), animations: 'disabled'});
    await page.locator('#customer-open-predictor').click();
    await visible(page, '#history-gap');
    assert.equal(await selected(page, 'purchase.purchase_date').inputValue(), '2025-05-24');
    assert.equal(await selected(page, 'history.as_of').inputValue(), '2025-05-24');
    assert.equal(await selected(page, 'customer.kind').last().isChecked(), true);
    assert.match(await page.locator('#history-status').innerText(), /15 February 2025/);
    assert.equal(await selected(page, 'purchase.purchase_date').getAttribute('min'), '2025-05-24');
    assert.equal(await page.locator('#history-gap input').count(), 0);
    assert.equal(await selected(page, 'available_at_purchase').isVisible(), false);
    assert.notEqual(await selected(page, 'purchase.amount_paid').inputValue(), '');
    assert.notEqual(await selected(page, 'purchase.line_count').inputValue(), '');
    await visible(page, '#history-gap');
    await predict(page, '500');
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-lab-updated.png'), fullPage: true});
    await page.getByText('Explore return factors', {exact: true}).click();
    await visible(page, '#local-shap-chart svg');
    await visible(page, '#prediction-gauge');
    assert.match(await page.locator('#prediction-gauge').getAttribute('aria-label'), /decision threshold 42\.5%/);
    const factorButton = page.locator('#return-drivers .driver-action').first();
    if (await factorButton.count()) {
      const factorLabel = await factorButton.locator('strong').innerText();
      await factorButton.click();
      await visible(page, '#view-scenarios');
      assert.equal(await page.locator('#scenario-operation option:checked').innerText(), factorLabel);
      await visible(page, '#scenario-suggestion');
    } else await page.locator('#open-scenario').click();
    const returnLabels = await page.locator('#return-drivers li strong').allTextContents();
    assert.deepEqual(await page.locator('#scenario-return-factors option').allTextContents(), returnLabels);
    if (await page.locator('#regression-local').isVisible()) {
      assert.deepEqual(await page.locator('#scenario-spend-factors option').allTextContents(),
        await page.locator('#spend-drivers li strong').allTextContents());
    }
    await page.locator('#scenario-operation').selectOption('amount_paid');
    await page.locator('#scenario-amount').fill('540');
    await page.locator('#scenario-terms').check();
    await page.locator('#compare-scenario').click();
    await visible(page, '#scenario-result');
    assert.equal(await page.locator('#scenario-result .probability-gauge:visible').count(), 2);
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-comparison.png'), animations: 'disabled'});
    assert.match(await page.locator('#scenario-delta').innerText(), /percentage points/);
    const priorFactor = await page.locator('#scenario-return-factors option').evaluateAll(options =>
      options.find(option => /purchase_count_|prior_purchase_count|purchases_per_year|days_since_previous_purchase/.test(option.value))?.value);
    await page.locator('#scenario-operation').selectOption(priorFactor ?? 'prior_orders');
    if (priorFactor) await visible(page, '#scenario-suggestion');
    await page.locator('#scenario-history-count').fill('2');
    await page.locator('#scenario-history-amount').fill('250');
    await page.locator('#scenario-history-days').fill('14');
    await page.locator('#scenario-terms').check();
    await page.locator('#compare-scenario').click();
    await visible(page, '#scenario-result');
    const change = await page.locator('#scenario-delta').innerText();
    assert.ok(Math.abs(Number(change.match(/([+-]?\d+\.\d+) percentage points/)[1])) > 0.01);
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-history-comparison.png'), animations: 'disabled'});
    const oldRecency = Number(await selected(page, 'history.recency_days').inputValue());
    await selected(page, 'purchase.purchase_date').fill('2025-05-29');
    await page.waitForFunction(() => document.querySelector('[name="history.as_of"]').value === '2025-05-29');
    assert.equal(Number(await selected(page, 'history.recency_days').inputValue()), oldRecency + 5);
    assert.equal(await selected(page, 'purchase.amount_paid').inputValue(), '500');
    assert.equal(await page.locator('#scenario-result').isVisible(), false);
    await page.locator('#submit-purchase').click();
    await visible(page, '#local-explanation');
    assert.match(await page.locator('#driver-purchase').innerText(), /2025-05-29/);
    await page.goto(url + '#insights');
    await visible(page, '#global-explanation');
    await visible(page, '#regression-global');
    assert.equal(await page.locator('#global-shap-chart li').count(), 6);
    assert.equal(await page.locator('#regression-global-chart li').count(), 6);
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-model-insights.png'), animations: 'disabled'});
    await page.goto(url + '#customers');
    await page.waitForFunction(() => document.querySelectorAll('#customer-results tr').length === 50);
    const firstForecast = page.locator('#customer-results tr').first();
    await page.waitForFunction(() => /^(No )?Return predicted$/i.test(
      document.querySelector('#customer-results td[data-label="90-day return decision"]')?.textContent ?? ''));
    const tableDecision = await firstForecast.locator('[data-label="90-day return decision"]').innerText();
    const tableSpend = await firstForecast.locator('[data-label="Predicted spend if they return"]').innerText();
    await firstForecast.locator('button').click();
    await visible(page, '#customer-forecast');
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-customers.png'), animations: 'disabled'});
    const profileValues = await page.locator('#customer-forecast-fields dd').allTextContents();
    assert.equal(profileValues[1], tableDecision.replace(/ predicted$/, '').replace(/^no /i, 'No '));
    assert.equal(profileValues[2], tableSpend);
    await page.locator('#customer-open-predictor').click();
    await visible(page, '#history-gap');
    await page.locator('#submit-purchase').click();
    await visible(page, '#local-explanation');
    assert.equal(await page.locator('#probability-value').innerText(), profileValues[0]);
    assert.equal(await page.locator('#spend-value').innerText(), tableSpend);
    await page.goto(url + '#customers');
    await page.locator('#customer-more').click();
    await page.waitForFunction(() => document.querySelectorAll('#customer-results tr').length === 100);
    const customers = await page.locator('#customer-results button').allTextContents();
    assert.equal(new Set(customers).size, 100);
    const ordered = page.waitForResponse(response => response.url().includes('sort_by=purchase_count') && response.ok());
    await page.locator('[data-sort=purchase_count]').click();
    await ordered;
    await page.waitForFunction(() => document.querySelectorAll('#customer-results tr').length === 50);
    await page.locator('#customer-more').click();
    await page.waitForFunction(() => document.querySelectorAll('#customer-results tr').length === 100);
    const purchases = (await page.locator('#customer-results td[data-label="Purchases"]').allTextContents()).map(Number);
    assert.deepEqual(purchases, [...purchases].sort((a, b) => b - a));
    const recency = page.locator('[data-sort=demo_recency_days]');
    await recency.click();
    assert.equal(await recency.locator('..').getAttribute('aria-sort'), 'descending');
    await recency.click();
    assert.equal(await recency.locator('..').getAttribute('aria-sort'), 'ascending');
    await page.waitForFunction(() => document.querySelector('#customer-results td[data-label="Days since last purchase"]')?.textContent === '98');
    const days = (await page.locator('#customer-results td[data-label="Days since last purchase"]').allTextContents()).map(Number);
    assert.equal(days[0], 98);
    assert.deepEqual(days, [...days].sort((a, b) => a - b));

    for (const key of ['name', 'region', 'value_365d', 'return_decision', 'forecast_spend']) {
      const completed = page.waitForResponse(response => response.url().includes(`sort_by=${key}`) && response.ok());
      const header = page.locator(`[data-sort=${key}]`);
      await header.click();
      await completed;
      await page.waitForFunction(() => document.querySelectorAll('#customer-results tr').length === 50);
      assert.equal(await header.locator('..').getAttribute('aria-sort'), 'descending');
    }
    await page.locator('#customer-query').fill('___no_matching_name___');
    await page.waitForFunction(() => document.getElementById('customer-result-count').textContent.includes('No customers'));
    await page.goto(url + '#predictor');
    await page.reload();
    assert.equal(await selected(page, 'customer.kind').first().isChecked(), true);
    assert.equal(await selected(page, 'purchase.purchase_date').inputValue(), '2025-05-24');
    await predict(page, '30');
    await page.locator('#open-scenario').click();
    await page.locator('#scenario-operation').selectOption('line_count');
    await page.locator('#scenario-value').fill('5');
    await page.locator('#scenario-terms').check();
    await page.locator('#compare-scenario').click();
    await visible(page, '#scenario-result');
    await page.goto(url + '#campaigns/second-purchase');
    await page.reload();
    await visible(page, '#campaign-review .campaign-timeline');
    assert.equal(await page.locator('#campaign-cards-status').innerText(), '');
    assert.equal(await page.locator('#map-region-select option').count(), 38);
    assert.match(await page.locator('#campaign-review').innerText(), /Only recorded order/);
    const firstOrderAmounts = (await page.locator('#campaign-results .campaign-customer-signal').allTextContents())
      .map(value => Number(value.replace(/[€,]/g, '')));
    assert.equal(firstOrderAmounts.length, 7);
    assert.deepEqual(firstOrderAmounts, [...firstOrderAmounts].sort((a, b) => b - a));
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-second-purchase.png'), animations: 'disabled'});
    await page.goto(url + '#campaigns/retention');
    await visible(page, '#campaign-review meter');
    assert.match(await page.locator('#campaign-review .retention-spend-facts').innerText(), /Total recorded spend/);
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-retention.png'), animations: 'disabled'});
    await page.getByRole('button', {name: 'View customer'}).click();
    await visible(page, '#customer-purchases li');
    await page.locator('#customer-open-predictor').click();
    await visible(page, '#history-gap');
    await predict(page, '500');
    if ((await page.locator('#spend-value').innerText()).includes('€')) {
      await visible(page, '#regression-local');
    }
    await page.goto(url);
    await visible(page, '#campaign-preview a');
    if (shot) await page.screenshot({path: path.join(shot, 'atlas-overview.png'), fullPage: true});
    assert.deepEqual(errors, []);

    const phone = await browser.newPage({viewport: {width: 390, height: 844}, isMobile: true, hasTouch: true, reducedMotion: 'reduce'});
    phone.on('pageerror', error => errors.push(error.message));
    await overviewToCampaign(phone);
    await profile(phone);
    assert.equal(Math.round((await phone.locator('#customer-profile').boundingBox()).width), 390);
    await phone.locator('#customer-open-predictor').click();
    await visible(phone, '#history-gap');
    await predict(phone, '500');
    await phone.locator('#open-scenario').click();
    await phone.locator('#scenario-operation').selectOption('amount_paid');
    await phone.locator('#scenario-amount').fill('540');
    await phone.locator('#scenario-terms').check();
    await phone.locator('#compare-scenario').click();
    await visible(phone, '#scenario-result');
    assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.deepEqual(errors, []);
    if (shot) await phone.screenshot({path: path.join(shot, 'atlas-mobile.png'), fullPage: true});
    console.log('Desktop and mobile cockpit acceptance passed.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
