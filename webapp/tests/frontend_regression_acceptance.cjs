const {spawn} = require('node:child_process');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const baseline = JSON.parse(fs.readFileSync('phase9b_baseline.json', 'utf8'));
const chrome = spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', [
  '--headless=new','--disable-gpu','--no-first-run','--remote-debugging-port=19279',
  '--user-data-dir=' + require('node:path').resolve('.pytest_cache/phase9g-edge'), 'about:blank'
], {stdio:'ignore'});
const sleep = n => new Promise(resolve=>setTimeout(resolve,n));
(async()=>{
 let tabs; for(let i=0;i<80;i++){try{tabs=await (await fetch('http://127.0.0.1:19279/json')).json();break}catch{await sleep(250)}}
 if(!tabs) throw Error('Browser debugger did not start');
 const ws = new WebSocket(tabs[0].webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let id=0; const pending=new Map();
 ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id && pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);m.error?p.reject(Error(m.error.message)):p.resolve(m.result)}};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const n=++id; pending.set(n,{resolve,reject});ws.send(JSON.stringify({id:n,method,params}))});
 async function evaluate(expression){const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.text);return r.result.value}
 async function until(expression){for(let i=0;i<200;i++){if(await evaluate(expression))return;await sleep(100)}throw Error('Timed out waiting for '+expression+' state '+JSON.stringify(await evaluate("({url:location.href,ready:document.readyState,connection:document.querySelector('#connection-text')?.textContent})")))}
 await call('Page.navigate',{url:'http://127.0.0.1:18767/'});await until("document.querySelector('#load-example') && document.querySelector('#connection-text').textContent === 'Backend connected'");
 await evaluate("document.querySelector('#load-example').click(); document.querySelector('#purchase-form').elements.namedItem('available_at_purchase').checked=true; document.querySelector('#purchase-form').requestSubmit()");
 await until("document.querySelector('#result-title').textContent === 'Prediction complete'");
 assert.equal(await evaluate("document.querySelector('#spend-value').textContent"),'Not applicable');
 assert.equal(await evaluate("document.querySelector('#explain-regression').disabled"),true);
 await evaluate("location.hash='explainability'; document.querySelector('#explain-last').click()");
 await until("!document.querySelector('#local-explanation').hidden");
 await evaluate("document.querySelector('#load-global-explanation').click();document.querySelector('#load-regression-global').click()");
 await until("!document.querySelector('#global-explanation').hidden && !document.querySelector('#regression-global').hidden");
 assert.match(await evaluate("document.querySelector('#regression-global-reference').textContent"),/2,997.*2023-12-31/);
 const returning = JSON.stringify(baseline.returning.request);
 await evaluate(`(()=>{const data=${returning}; const f=document.querySelector('#purchase-form');f.reset(); const radio=f.querySelector('[name="customer.kind"][value="returning"]');radio.checked=true;radio.dispatchEvent(new Event('change',{bubbles:true})); const cid=f.elements.namedItem('customer.customer_id');cid.value=String(data.customer.customer_id);cid.dispatchEvent(new Event('input',{bubbles:true}));const source=f.elements.namedItem('history.source');source.value='manual_snapshot';source.dispatchEvent(new Event('change',{bubbles:true})); for(const group of ['purchase','history']) for(const [key,value] of Object.entries(data[group])) {if(value===null||key==='kind'||key==='source')continue;const el=f.elements.namedItem(group+'.'+key);if(el){el.value=String(value);el.dispatchEvent(new Event('input',{bubbles:true}));}} f.elements.namedItem('available_at_purchase').checked=true;f.requestSubmit()})()`);
 await until("document.querySelector('#result-title').textContent === 'Prediction complete'");
 assert.match(await evaluate("document.querySelector('#spend-value').textContent"),/€/);
 assert.equal(await evaluate("document.querySelector('#explain-regression').disabled"),false);
 await evaluate("document.querySelector('#explain-regression').click()");
 await until("!document.querySelector('#regression-local').hidden");
 const local=await evaluate("document.querySelector('#regression-local-summary').textContent");
 assert.match(local,/Baseline: EUR .*raw Lasso: EUR .*clipping adjustment: EUR .*final conditional spend: EUR/);
 assert.equal(await evaluate("document.querySelectorAll('#regression-local-details li').length"),34);
 // Exercise failure and clipping states with controlled API responses in the browser.
 await evaluate(`(async()=>{const req=${returning}; const args={method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)}; window.fixtureCombined=await (await fetch('/api/predict/combined',args)).json();window.fixtureExplanation=await (await fetch('/api/explain/regression',args)).json();window.originalFetch=window.fetch;window.mode='normal';window.fetch=async (url,options)=>{if(window.mode==='fallback' && url==='/api/predict/combined')return new Response('{}',{status:503,headers:{'Content-Type':'application/json'}});if(url==='/api/predict/combined' && ['missing','clipped'].includes(window.mode)){const d=structuredClone(window.fixtureCombined);if(window.mode==='missing')d.regression={status:'unavailable',conditional_spend_90d:null,currency:'EUR',model_id:null};else d.regression.conditional_spend_90d=0;return Response.json(d)}if(url==='/api/explain/regression' && window.mode==='no-reference')return Response.json({status:'unavailable',classification:window.fixtureCombined.classification,explanation:null});if(url==='/api/explain/regression' && window.mode==='clipped'){const d=structuredClone(window.fixtureExplanation);d.explanation.baseline_eur=-10;d.explanation.raw_prediction_eur=-10;d.explanation.clipping_adjustment_eur=10;d.explanation.conditional_spend_90d=0;for(const c of d.explanation.contributions)c.contribution_eur=0;for(const g in d.explanation.groups)d.explanation.groups[g]=0;return Response.json(d)}if(url==='/api/explain/regression/global' && window.mode==='no-reference')return Response.json({error:{code:'REGRESSION_EXPLANATION_UNAVAILABLE'}},{status:503});return window.originalFetch(url,options)}})()`);
 await evaluate("window.mode='no-reference';document.querySelector('#explain-regression').click();document.querySelector('#load-regression-global').click()");
 await until("document.querySelector('#regression-explanation-status').textContent === 'Regression explanation unavailable.' && document.querySelector('#regression-global-status').textContent === 'Regression global explanation unavailable.'");
 assert.equal(await evaluate("document.querySelector('#regression-local').hidden"),true);
 for(const mode of ['missing','fallback']){
   await evaluate(`window.mode='${mode}';document.querySelector('#purchase-form').requestSubmit()`);
   await until("document.querySelector('#result-title').textContent === 'Prediction complete' && document.querySelector('#spend-value').textContent === 'Unavailable'");
   assert.equal(await evaluate("document.querySelector('#explain-last').disabled"),false);
 }
 await evaluate("window.mode='clipped';document.querySelector('#purchase-form').requestSubmit()");
 await until("document.querySelector('#result-title').textContent === 'Prediction complete' && document.querySelector('#spend-value').textContent.includes('0.00')");
 await evaluate("document.querySelector('#explain-regression').click()");
 await until("!document.querySelector('#regression-local').hidden");
 assert.match(await evaluate("document.querySelector('#regression-local-summary').textContent"),/raw Lasso: EUR -10\.0000000000; nonnegative clipping adjustment: EUR 10\.0000000000; final conditional spend: EUR 0\.0000000000/);
 assert.equal(await evaluate("(()=>{const el=document.querySelector('[name=available_at_purchase]');el.checked=false;const valid=document.querySelector('#purchase-form').checkValidity();el.checked=true;return valid})()"),false);
 await evaluate("window.mode='normal';location.hash='scenarios'"); await until("!document.querySelector('#view-scenarios').hidden && !document.querySelector('#compare-scenario').disabled");
 await evaluate("document.querySelector('#compare-scenario').click()");await until("!document.querySelector('#scenario-result').hidden");
 await evaluate("location.hash='customers'"); await until("!document.querySelector('#view-customers').hidden && !document.querySelector('#customer-search-button').disabled");
 await evaluate("document.querySelector('#customer-query').value='a';document.querySelector('#customer-search-form').requestSubmit()");
 await until("document.querySelector('#customer-results button') !== null");
 await evaluate("document.querySelector('#customer-results button').click()");await until("!document.querySelector('#customer-profile').hidden");
 await call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
 assert.equal(await evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"),true);
 console.log('PASS real browser: new/non-return, returning/conditional EUR, Classification local/global, Regression local/global, missing artifacts, Classification fallback, clipping, validation, Scenario Lab comparison, Customer Explorer search/profile, and mobile viewport');
 ws.close();
})().catch(err=>{console.error(err);process.exitCode=1}).finally(()=>chrome.kill());
