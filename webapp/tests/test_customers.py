"""Read-only catalogue and UI tests; fixtures never modify the real customer CSV."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from webapp.backend.customers import CustomerCatalogueService, DEFAULT_CATALOGUE, EXPECTED_COLUMNS, CustomerNotFound
from webapp.backend.main import create_app
from webapp.tests.test_inference import first_purchase


def write_catalogue(path, rows, columns=EXPECTED_COLUMNS):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows: writer.writerow({key: row.get(key, "") for key in columns})
    return path


@pytest.fixture
def catalogue(tmp_path):
    rows = [
        {"customer_id":"001","company_name":"Acme Wholesale","commercial_region":"R1","country_or_region":"C1","customer_since_year":"2026"},
        {"customer_id":"2","company_name":"ACME   Wholesale","commercial_region":"R1","customer_since_year":"2015"},
        {"customer_id":"10","company_name":"Éclair [literal]","commercial_region":"R2"},
        {"customer_id":"11","commercial_region":"R2"},
        {"customer_id":"12","company_name":"Acme [literal]"},
    ]
    path = write_catalogue(tmp_path / "customers.csv", rows)
    service = CustomerCatalogueService(path)
    service.initialize()
    assert service.available, service.reason
    return service


@pytest.mark.parametrize("query,ids", [("001",["001"]),("1",[]),("  2  ",["2"]),
    (" aCMe   WHOLESALE ",["001","2"]),("[literal]",["10","12"]),("ÉCLAIR",["10"]),(".*",[]),("",[])])
def test_search_normalization_and_identifiers(catalogue, query, ids):
    assert [row.customer_id for row in catalogue.search(query).items] == ids


def test_profile_allowlist_missing_and_temporal_semantics(catalogue):
    profile = catalogue.profile("001")
    assert profile.customer.customer_id == "001"
    assert profile.customer.customer_since_year == 2026
    assert profile.customer.city is None
    assert profile.source.snapshot_as_of is None and not profile.source.history_available
    assert not profile.source.metadata_used_by_classifier
    payload = profile.model_dump()
    assert not {"address","street","postal_code","customer_type","history","purchase"} & set(payload["customer"])
    profile.customer.company_name = "mutated DTO"
    assert catalogue.profile("001").customer.company_name == "Acme Wholesale"
    with pytest.raises(CustomerNotFound): catalogue.profile("1")
    with pytest.raises(CustomerNotFound): catalogue.profile("999")


def test_territories_pagination_and_stable_counts(catalogue):
    result = catalogue.search(territory="R1", limit=1)
    assert result.total_matches == 2 and result.next_offset == 1
    assert result.items[0].customer_id == "001"
    assert catalogue.search(territory="R1", offset=1, limit=1).items[0].customer_id == "2"
    assert catalogue.search("acme", territory="R2").total_matches == 0
    assert catalogue.search(missing_territory=True).items[0].customer_id == "12"
    assert catalogue.search("acme", territory="unknown").total_matches == 0
    assert catalogue.search("acme", offset=999).items == []
    territories = catalogue.territories()
    assert territories.total_customers == 5 and territories.represented_territories == 2
    assert territories.missing_territory_customers == 1
    counts = {row.territory:(row.customer_count,row.share) for row in territories.items}
    assert counts == {"R1":(2,.4),"R2":(2,.4),None:(1,.2)}
    assert sum(row.share for row in territories.items) == 1
    with pytest.raises(ValueError): catalogue.search(territory="R1", missing_territory=True)


@pytest.mark.parametrize("invalid", ["duplicate_id","missing_id","invalid_id","invalid_year","schema","short_row","extra_cell"])
def test_malformed_catalogues_fail_closed(tmp_path, invalid):
    rows = [{"customer_id":"1","company_name":"A","customer_since_year":"2020"}]
    if invalid == "duplicate_id": rows.append(dict(rows[0]))
    if invalid == "missing_id": rows[0]["customer_id"] = ""
    if invalid == "invalid_id": rows[0]["customer_id"] = "../private"
    if invalid == "invalid_year": rows[0]["customer_since_year"] = "yesterday"
    path = write_catalogue(tmp_path / "bad.csv",rows, EXPECTED_COLUMNS[:-1] if invalid == "schema" else EXPECTED_COLUMNS)
    if invalid in ("short_row","extra_cell"):
        with path.open("a",encoding="utf-8") as stream: stream.write("2\n" if invalid == "short_row" else ",".join(["2"]*14)+"\n")
    service = CustomerCatalogueService(path);service.initialize()
    assert not service.available


def test_empty_catalogue_and_duplicate_company_names(tmp_path):
    service = CustomerCatalogueService(write_catalogue(tmp_path / "empty.csv",[]));service.initialize()
    assert service.available and service.territories().total_customers == 0
    assert service.territories().items == []
    assert service.search("name").items == []


def test_load_once_and_source_read_only(catalogue, monkeypatch):
    before = catalogue.path.read_bytes()
    monkeypatch.setattr(Path,"read_bytes",Mock(side_effect=AssertionError("No reload during requests")))
    catalogue.initialize()
    catalogue.search("acme");catalogue.profile("001");catalogue.territories()
    monkeypatch.undo()
    assert catalogue.path.read_bytes() == before
    assert catalogue.source().sha256 == sha256(before).hexdigest()


def test_api_isolated_catalogue_and_errors(catalogue, tmp_path):
    with TestClient(create_app(tmp_path / "absent-model.joblib", catalogue_path=catalogue.path)) as client:
        assert client.get("/api/customers").json()["items"] == []
        assert client.get("/api/customers?query=001").json()["items"][0]["customer_id"] == "001"
        assert client.get("/api/customers/001").status_code == 200
        assert client.get("/api/customers/999").status_code == 404
        assert client.get("/api/customers/../private").status_code == 404
        assert client.get("/api/customers/not-numeric").status_code == 422
        assert client.get("/api/customers/territories").status_code == 200
        for query in ("limit=0","limit=51","offset=-1","territory=R1&missing_territory=true"):
            assert client.get('/api/customers?'+query).status_code == 422
        caps = client.get('/api/capabilities').json()
        assert caps['classification']['status'] == 'unavailable'
        assert caps['customer_explorer']['status'] == 'available'
    with TestClient(create_app(catalogue_path=tmp_path / 'absent.csv')) as client:
        for path in ('/api/customers?query=1','/api/customers/1','/api/customers/territories'):
            response=client.get(path)
            assert response.status_code == 503 and response.json()['error']['code']=='CATALOGUE_UNAVAILABLE'


def test_actual_catalogue_source_counts_and_api(first_purchase):
    before = sha256(DEFAULT_CATALOGUE.read_bytes()).hexdigest()
    raw = pd.read_csv(DEFAULT_CATALOGUE,dtype={'customer_id':'string'})
    service = CustomerCatalogueService();service.initialize();assert service.available
    with TestClient(create_app()) as client:
        response=client.get('/api/customers/territories');assert response.status_code==200
        summary=response.json()
        assert summary['total_customers']==len(raw)
        assert summary['represented_territories']==raw.commercial_region.nunique()
        assert summary['missing_territory_customers']==int(raw.commercial_region.isna().sum())
        assert sum(item['customer_count'] for item in summary['items'])==len(raw)
        assert sum(item['share'] for item in summary['items'])==pytest.approx(1)
        identifier=str(raw.customer_id.iloc[0])
        profile=client.get('/api/customers/'+identifier).json()
        assert profile['customer']['customer_id']==identifier
        assert profile['customer']['company_name']==raw.company_name.iloc[0]
        assert not profile['source']['metadata_used_by_classifier']
        # Existing model contract rejects profile/geography injection rather than
        # treating catalogue membership as sufficient prediction history.
        payload=first_purchase.model_dump(mode='json');payload['catalogue']=profile
        assert client.post('/api/predict',json=payload).status_code==422
        payload.pop('catalogue')
        assert client.post('/api/predict',json=payload).status_code==200
        assert set(client.app.state.classifier.pipeline.features.numeric.preprocessor.feature_columns_).isdisjoint(set(raw.columns))
    assert sha256(DEFAULT_CATALOGUE.read_bytes()).hexdigest()==before


def test_identity_history_and_async_invalidation_event_sequences():
    """Run production form listeners/state functions; DOM doubles are not browser acceptance."""
    node = shutil.which('node')
    if not node:
        pytest.skip('Node unavailable: identity event acceptance cannot execute')
    source = (Path(__file__).resolve().parents[1] / 'frontend/app.js').read_text(encoding='utf-8')
    names = ('syncCustomerIdentity', 'syncContext', 'invalidateResult', 'invalidateExplanation',
             'explanationIsCurrent', 'invalidateScenarioComparison', 'syncScenarioReadiness',
             'resetScenarioBaseline', 'scenarioIsCurrent', 'clearCatalogueContext', 'openCustomerPredictor',
             'syncHistoryConfirmation', 'syncPurchaseDate', 'scenarioOperation')
    functions = '\n'.join(re.search(r'^function ' + name + r'\([^)]*\) \{.*?^\}', source, re.S | re.M).group()
                          for name in names)
    listeners = source[source.index("form.addEventListener('input'"):source.index('function requestEnvelope()')]
    submission = source[source.index("form.addEventListener('submit'"):source.index('const viewTitles')]
    script = r'''
const vm=require('node:vm'); const assert=require('node:assert/strict');
const fields={}, elements={}, listeners={}; const microtasks=[];
const field=name=>fields[name] ||= {name,value:'',checked:false,closest(){return {querySelector(){return {};}};}};
const history=['history.as_of','history.prior_count','history.prior_total'].map(field);
function element(){return {value:'',checked:false,hidden:false,disabled:false,textContent:'',replaceChildren(){}};}
const context={JSON,field,customerMode:()=>field('customer.kind').value,
 document:{querySelector:id=>elements[id] ||= element(),querySelectorAll:()=>history},
 form:{classList:{add(){},remove(){}},querySelectorAll:()=>[],addEventListener:(name,fn)=>listeners[name]=fn,reset(){listeners.reset();Object.values(fields).forEach(f=>{f.value='';f.checked=false;});field('customer.kind').value='new';field('history.source').value='not_provided';field('purchase.purchase_date').value='2025-05-24';}},
 mandatoryHistory:new Set(['prior_count','prior_total']),queueMicrotask:fn=>microtasks.push(fn),
 setBusy(){},clearErrors(){},resetResult(){},navigate(){},prepareHistory(){},location:{hash:''}};
vm.createContext(context);
vm.runInContext(`let historyIdentity=null,catalogueContext=null,pendingPrediction=null,pendingExplanation=null,
 pendingScenario=null,lastSuccessfulPrediction=null,scenarioBaseline=null,scenarioOptions=null,historyRequest=null,historyPreparedFor=null; const scenarioFactors=new Map();
 let requestVersion=0,explanationVersion=0,scenarioVersion=0;`,context);
'''
    script += 'vm.runInContext(' + json.dumps(functions + '\n' + listeners + '\n' + submission) + ',context);\n'
    script += r'''
function run(code){return vm.runInContext(code,context);}
function input(name,value){field(name).value=value;listeners.input({target:field(name)});}
function fill(){field('history.source').value='manual_snapshot';history.forEach(f=>f.value='7');}
function assertCleared(){history.forEach(f=>assert.equal(f.value,''));assert.equal(field('history.source').value,'not_provided');}
field('customer.kind').value='returning';field('customer.customer_id').value='001';context.syncContext();fill();
// Same material identity, including whitespace, preserves the snapshot.
input('customer.customer_id',' 001 ');assert.equal(field('history.prior_total').value,'7');
listeners.change();assert.equal(field('history.prior_total').value,'7');
// Seed real pending-state variables and verify cancellation and stale-response guards.
run(`globalThis.aborts=0;pendingPrediction={abort(){aborts++;}};pendingExplanation={abort(){aborts++;}};
 pendingScenario={abort(){aborts++;}};lastSuccessfulPrediction={purchase:{}};scenarioBaseline={purchase:{purchase:{}}};
 globalThis.oldExplanation=lastSuccessfulPrediction;globalThis.oldScenario=scenarioBaseline;
 globalThis.oldExplanationVersion=explanationVersion;globalThis.oldScenarioVersion=scenarioVersion;
 globalThis.oldRequestVersion=requestVersion;`);
input('customer.customer_id','002');assertCleared();
assert.equal(run('aborts'),3);assert(run('requestVersion>oldRequestVersion'));
assert.equal(run('lastSuccessfulPrediction'),null);assert.equal(run('scenarioBaseline'),null);
assert.equal(context.explanationIsCurrent(run('oldExplanationVersion'),run('oldExplanation')),false);
assert.equal(context.scenarioIsCurrent(run('oldScenarioVersion'),run('oldScenario')),false);
assert.equal(elements['#explain-last'].disabled,true);assert.equal(elements['#local-explanation'].hidden,true);
assert.equal(elements['#scenario-result'].hidden,true);assert.equal(elements['#compare-scenario'].disabled,true);
// Rapid identity edits cannot resurrect history, including a return to the original ID.
fill();input('customer.customer_id','003');assertCleared();input('customer.customer_id','001');assertCleared();
fill();field('customer.customer_id').value='change-only';listeners.change();assertCleared();
fill();input('customer.customer_id','');assertCleared();
// Mode changes also invalidate snapshots; first purchases disable historical inputs.
fill();input('customer.kind','new');assertCleared();assert.equal(field('customer.customer_id').disabled,true);
assert.equal(field('history.source').disabled,true);
input('customer.kind','returning');assertCleared();assert.equal(field('customer.customer_id').required,true);
// The catalogue handoff selects a returning customer and keeps the new order blank.
fill();context.openCustomerPredictor({customer_id:'009',company_name:'Catalogue'});
while(microtasks.length)microtasks.shift()();
assert.equal(field('customer.kind').value,'returning');assertCleared();
assert.equal(elements['#catalogue-predictor-context'].hidden,false);
assert.equal(field('customer.customer_id').value,'009');
assert.equal(field('purchase.purchase_date').value,'2025-05-24');
assert.equal(field('available_at_purchase').checked,false);
fill();input('customer.customer_id',' 009 ');assert.equal(field('history.prior_total').value,'7');
input('customer.customer_id','010');assertCleared();assert.equal(elements['#catalogue-predictor-context'].hidden,true);
// Even if transport ignores abort and resolves successfully, an obsolete response
// must not restore a prediction, explanation snapshot or scenario baseline.
let resolveResponse, sentSignal, rendered=0;
Object.assign(context,{AbortController,setTimeout,clearTimeout,structuredClone,
 requestEnvelope:()=>({customer:{kind:field('customer.kind').value},purchase:{}}),
 setResult(){},showErrors(){throw new Error('Stale response displayed an error');},
 renderPrediction(){rendered++;},useScenarioBaseline(){throw new Error('Stale scenario restored');},
 fetchJSON:(_url,options)=>{sentSignal=options.signal;return new Promise(resolve=>{resolveResponse=resolve;});}});
(async()=>{
 const pending=listeners.submit({preventDefault(){}});
 input('customer.kind','returning');input('customer.customer_id','rapid-A');input('customer.customer_id','rapid-B');
 assert.equal(sentSignal.aborted,true);
 resolveResponse({response:{ok:true,status:200},data:{classification:{probability:.9}}});
 await pending;
 assert.equal(rendered,0);assert.equal(run('lastSuccessfulPrediction'),null);assert.equal(run('scenarioBaseline'),null);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
    completed = subprocess.run([node, '-e', script], capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr


def test_predictor_banner_and_terminology_contract():
    frontend = Path(__file__).resolve().parents[1] / 'frontend'
    html = (frontend / 'index.html').read_text(encoding='utf-8')
    assert re.search(r'<header class="page-heading lab-heading">.*?id="catalogue-predictor-context".*?</header>', html, re.S)
    for identifier in ('catalogue-predictor-context', 'purchase-form', 'submit-purchase',
                       'explain-last', 'compare-scenario', 'probability-value', 'threshold-note'):
        assert html.count(f'id="{identifier}"') == 1
    for label in ('First purchase', 'Returning customer', 'Review purchase history',
                  'Repeat-purchase probability', 'Why this result?', 'Model insights', 'Customer profile',
                  'Conditional spending explanation', 'Conditional 90-day spend'):
        assert label in html
    assert 'Phase 2' not in html and 'title="Planned"' not in html
    assert 'return and future spend' not in html
