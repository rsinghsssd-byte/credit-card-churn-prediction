import { useEffect, useState } from 'react';
import PipelineView from './PipelineView.jsx';
import { predictWithOptionalHF } from './xgbEngine.js';

const CORE_FIELDS = [
  { key: 'Total_Trans_Ct', label: 'Transactions (last 12 months)', hint: 'Number of card purchases', min: 0, max: 200, step: 1 },
  { key: 'Total_Trans_Amt', label: 'Total spend ($)', hint: 'Annual spend in dollars', min: 0, max: 25000, step: 'any' },
  { key: 'Total_Revolving_Bal', label: 'Revolving balance ($)', hint: 'Unpaid balance carried month to month', min: 0, max: 3000, step: 'any' },
  { key: 'Total_Ct_Chng_Q4_Q1', label: 'Q4 vs Q1 transaction ratio', hint: 'Below 1 means fewer swipes late in the year', min: 0, max: 4, step: 'any' },
  { key: 'Total_Amt_Chng_Q4_Q1', label: 'Q4 vs Q1 spend ratio', hint: 'Below 1 means lower spend late in the year', min: 0, max: 4, step: 'any' },
  { key: 'Total_Relationship_Count', label: 'Bank products held', hint: 'Between 1 and 6 products', min: 1, max: 6, step: 1 },
  { key: 'Months_Inactive_12_mon', label: 'Months inactive (last 12 months)', hint: 'Months with no card activity', min: 0, max: 12, step: 1 },
  { key: 'Contacts_Count_12_mon', label: 'Bank contacts (last 12 months)', hint: 'Calls or support contacts', min: 0, max: 12, step: 1 },
];

const FEATURE_LABELS = {
  Customer_Age: 'Age',
  Gender: 'Gender',
  Dependent_count: 'Dependents',
  Education_Level: 'Education',
  Marital_Status: 'Marital status',
  Income_Category: 'Income category',
  Card_Category: 'Card category',
  Months_on_book: 'Months on book',
  Total_Relationship_Count: 'Bank products held',
  Months_Inactive_12_mon: 'Months inactive',
  Contacts_Count_12_mon: 'Bank contacts',
  Credit_Limit: 'Credit limit',
  Total_Revolving_Bal: 'Revolving balance',
  Total_Amt_Chng_Q4_Q1: 'Q4/Q1 spend ratio',
  Total_Trans_Amt: 'Total spend',
  Total_Trans_Ct: 'Transactions',
  Total_Ct_Chng_Q4_Q1: 'Q4/Q1 transaction ratio',
  Avg_Utilization_Ratio: 'Utilization ratio',
};

const PRESET_NAMES = {
  loyal: 'Customer 1 — Loyal',
  high_risk_tp: 'Customer 2 — High Risk',
  borderline: 'Customer 3 — Borderline',
  missed_fn: 'Customer 4 — Active Churner',
};

export default function App() {
  const [view, setView] = useState('predict');
  const [modelData, setModelData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [error, setError] = useState('');

  const [selectedPreset, setSelectedPreset] = useState(null);
  const [customer, setCustomer] = useState(null);
  const [showExtra, setShowExtra] = useState(false);
  const [threshold, setThreshold] = useState(0.21);

  const [result, setResult] = useState(null);
  const [predicting, setPredicting] = useState(false);

  useEffect(() => {
    Promise.all([
      fetch('/model_trees.json').then((r) => {
        if (!r.ok) throw new Error('Could not load model_trees.json');
        return r.json();
      }),
      fetch('/metrics.json').then((r) => {
        if (!r.ok) throw new Error('Could not load metrics.json');
        return r.json();
      }),
    ])
      .then(([m, met]) => {
        setModelData(m);
        setMetricsData(met);
        const first = m.presets[0];
        setSelectedPreset(first.id);
        setCustomer({ ...first.features });
        setThreshold(m.t_star ?? 0.21);
      })
      .catch((err) => setError(err.message));
  }, []);

  function pickPreset(preset) {
    setSelectedPreset(preset.id);
    setCustomer({ ...preset.features });
    setResult(null);
  }

  function updateField(key, value) {
    setSelectedPreset(null);
    setCustomer((prev) => ({ ...prev, [key]: value }));
    setResult(null);
  }

  async function handlePredict(e) {
    e.preventDefault();
    if (!modelData || !customer) return;
    setPredicting(true);
    try {
      const out = await predictWithOptionalHF(customer, modelData, {
        threshold,
        v_saved: 200,
        c_offer: 20,
        r_persuasion: 0.4,
      });
      setResult(out);
    } finally {
      setPredicting(false);
    }
  }

  if (error) {
    return (
      <div className="page">
        <p className="text-churn">{error}</p>
      </div>
    );
  }

  if (!modelData || !metricsData || !customer) {
    return (
      <div className="page">
        <p className="loading">Loading model...</p>
      </div>
    );
  }

  const testXgb = metricsData.test_models.find((m) => m.model.startsWith('XGBoost'));
  const maxAbsShap = result
    ? Math.max(0.25, ...result.top_drivers.slice(0, 6).map((d) => Math.abs(d.shap)))
    : 1;

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1 className="site-title">Credit Card Churn Prediction</h1>
          <p className="site-sub">XGBoost model trained on 10,127 credit card accounts (16.1% churn)</p>
        </div>
        <nav className="nav">
          <button
            type="button"
            className={`nav-link ${view === 'predict' ? 'active' : ''}`}
            onClick={() => setView('predict')}
          >
            Predict
          </button>
          <button
            type="button"
            className={`nav-link ${view === 'pipeline' ? 'active' : ''}`}
            onClick={() => setView('pipeline')}
          >
            Pipeline
          </button>
          <button
            type="button"
            className={`nav-link ${view === 'results' ? 'active' : ''}`}
            onClick={() => setView('results')}
          >
            Model Results
          </button>
        </nav>
      </header>

      {view === 'pipeline' ? (
        <PipelineView />
      ) : view === 'predict' ? (
        <main>
          <section className="section">
            <h2 className="section-title">1. Pick one of the four existing customers</h2>
            <p className="section-note">
              Selecting a customer fills in their details from the test set. You can edit any value below.
            </p>
            <div className="preset-list">
              {modelData.presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`preset-row ${selectedPreset === p.id ? 'selected' : ''}`}
                  onClick={() => pickPreset(p)}
                >
                  <span className="preset-main">
                    {PRESET_NAMES[p.id] || p.label}
                    <span className="preset-meta">{p.subtitle}</span>
                  </span>
                  <span className={`preset-actual ${p.actual === 'Churned' ? 'text-churn' : 'text-retained'}`}>
                    Actual: {p.actual === 'Churned' ? 'Churn' : 'Retained'}
                  </span>
                </button>
              ))}
            </div>
          </section>

          <section className="section">
            <h2 className="section-title">2. Customer features</h2>
            <p className="section-note">
              Adjust any input below, then press Predict.
            </p>

            <form onSubmit={handlePredict}>
              <div className="form-grid">
                {CORE_FIELDS.map((f) => (
                  <div className="field" key={f.key}>
                    <label htmlFor={f.key}>{f.label}</label>
                    <input
                      id={f.key}
                      type="number"
                      min={f.min}
                      max={f.max}
                      step={f.step}
                      value={customer[f.key]}
                      onChange={(e) => updateField(f.key, Number(e.target.value))}
                      required
                    />
                    <span className="field-hint">{f.hint}</span>
                  </div>
                ))}
              </div>

              <button
                type="button"
                className="toggle-btn"
                onClick={() => setShowExtra((prev) => !prev)}
              >
                {showExtra ? '− Hide 10 additional fields' : '+ Show 10 more fields (age, credit limit, demographics)'}
              </button>

              {showExtra && (
                <div className="extra-grid">
                  <div className="field">
                    <label htmlFor="Customer_Age">Age</label>
                    <input
                      id="Customer_Age"
                      type="number"
                      min={18}
                      max={95}
                      value={customer.Customer_Age}
                      onChange={(e) => updateField('Customer_Age', Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="Months_on_book">Months on book</label>
                    <input
                      id="Months_on_book"
                      type="number"
                      min={0}
                      max={120}
                      value={customer.Months_on_book}
                      onChange={(e) => updateField('Months_on_book', Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="Dependent_count">Dependents</label>
                    <input
                      id="Dependent_count"
                      type="number"
                      min={0}
                      max={10}
                      value={customer.Dependent_count}
                      onChange={(e) => updateField('Dependent_count', Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="Credit_Limit">Credit limit ($)</label>
                    <input
                      id="Credit_Limit"
                      type="number"
                      min={1000}
                      max={40000}
                      step="any"
                      value={customer.Credit_Limit}
                      onChange={(e) => updateField('Credit_Limit', Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="Avg_Utilization_Ratio">Utilization ratio (0 to 1)</label>
                    <input
                      id="Avg_Utilization_Ratio"
                      type="number"
                      min={0}
                      max={1}
                      step="any"
                      value={customer.Avg_Utilization_Ratio}
                      onChange={(e) => updateField('Avg_Utilization_Ratio', Number(e.target.value))}
                    />
                  </div>
                  {modelData.categorical_cols.map((cat) => (
                    <div className="field" key={cat}>
                      <label htmlFor={cat}>{FEATURE_LABELS[cat] || cat}</label>
                      <select
                        id={cat}
                        value={customer[cat]}
                        onChange={(e) => updateField(cat, e.target.value)}
                      >
                        {modelData.categories[cat].map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>
                  ))}
                </div>
              )}

              <div className="predict-row">
                <button type="submit" className="predict-btn" disabled={predicting}>
                  {predicting ? 'Predicting...' : 'Predict'}
                </button>
                <label className="cutoff-inline" htmlFor="cutoff">
                  Cutoff:
                  <input
                    id="cutoff"
                    type="number"
                    min={0.05}
                    max={0.95}
                    step="any"
                    value={threshold}
                    onChange={(e) => {
                      setThreshold(Math.min(0.95, Math.max(0.05, Number(e.target.value) || 0.21)));
                      setResult(null);
                    }}
                  />
                </label>
              </div>
            </form>
          </section>

          {result && (
            <section className="section">
              <h2 className="section-title">3. Prediction</h2>
              <p className={`verdict ${result.flagged ? 'text-churn' : 'text-retained'}`}>
                {result.flagged ? 'Churn' : 'Retained'}
              </p>
              <p className="result-meta">
                Estimated chance of churn: <strong>{(result.churn_probability * 100).toFixed(1)}%</strong>{' '}
                (cutoff: {(result.threshold * 100).toFixed(0)}%)
              </p>
              <p className="result-note">
                {result.flagged
                  ? 'Above the cutoff — send a retention offer.'
                  : 'Below the cutoff — no retention offer needed.'}
              </p>

              <h3 className="subhead">Top factors behind this prediction</h3>
              <p className="section-note" style={{ marginBottom: 12 }}>
                <span className="text-churn">Red</span> pushes toward Churn.{' '}
                <span className="text-retained">Green</span> pushes toward Retained.
              </p>
              <div className="factor-list">
                {result.top_drivers.slice(0, 6).map((d) => {
                  const isChurn = d.shap >= 0;
                  const pct = Math.min(50, (Math.abs(d.shap) / maxAbsShap) * 48);
                  return (
                    <div className="factor-row" key={d.feature}>
                      <div className="factor-name" title={`${d.feature} = ${d.value}`}>
                        {FEATURE_LABELS[d.feature] || d.feature}{' '}
                        <span className="factor-val">({d.value})</span>
                      </div>
                      <div className="factor-track">
                        <div className="factor-center" />
                        <div
                          className={`factor-bar ${isChurn ? 'churn' : 'retained'}`}
                          style={{
                            left: isChurn ? '50%' : `${50 - pct}%`,
                            width: `${pct}%`,
                          }}
                        />
                      </div>
                      <div className={`factor-num ${isChurn ? 'text-churn' : 'text-retained'}`}>
                        {isChurn ? '+' : ''}
                        {d.shap.toFixed(2)}
                      </div>
                    </div>
                  );
                })}
              </div>

              {result.actions.length > 0 && (
                <>
                  <h3 className="subhead">Suggested next step</h3>
                  <ul className="plain-list">
                    {result.actions.map((a) => (
                      <li key={a.feature}>
                        {FEATURE_LABELS[a.feature] || a.feature} ({a.value}): {a.action}
                      </li>
                    ))}
                  </ul>
                </>
              )}

              <p className="source-note">Source: {result.source} ({result.model})</p>
            </section>
          )}
        </main>
      ) : (
        <main>
          <section className="section">
            <h2 className="section-title">Test set summary (1,520 untouched accounts)</h2>
            <p className="section-note">XGBoost (depth=3, 18 features) evaluated once on the held-out test set.</p>
            <div className="summary-strip">
              <div>
                <div className="summary-num">{testXgb.pr_auc.toFixed(4)}</div>
                <div className="summary-label">Test PR-AUC</div>
              </div>
              <div>
                <div className="summary-num">{testXgb.roc_auc.toFixed(4)}</div>
                <div className="summary-label">Test ROC-AUC</div>
              </div>
              <div>
                <div className="summary-num">{(testXgb.precision * 100).toFixed(1)}%</div>
                <div className="summary-label">Precision (t=0.50)</div>
              </div>
              <div>
                <div className="summary-num">{(metricsData.policy_compare[1].recall * 100).toFixed(1)}%</div>
                <div className="summary-label">Recall (t*={metricsData.val_t_star.toFixed(2)})</div>
              </div>
            </div>
          </section>

          <section className="section">
            <h2 className="section-title">Model comparison (test set, cutoff 0.50)</h2>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Brier</th>
                  </tr>
                </thead>
                <tbody>
                  {metricsData.test_models.map((m) => (
                    <tr key={m.model} className={m.model.startsWith('XGBoost') ? 'strong' : ''}>
                      <td>{m.model}</td>
                      <td>{m.pr_auc.toFixed(4)}</td>
                      <td>{m.roc_auc.toFixed(4)}</td>
                      <td>{m.precision.toFixed(4)}</td>
                      <td>{m.recall.toFixed(4)}</td>
                      <td>{m.f1.toFixed(4)}</td>
                      <td>{m.brier_score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <h2 className="section-title">Cutoff comparison (test set, V=$200, C=$20, r=0.40)</h2>
            <p className="section-note">
              Cutoff {metricsData.val_t_star.toFixed(2)} was picked on validation data and applied once to test.
            </p>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Cutoff</th>
                    <th>Flagged</th>
                    <th>TP</th>
                    <th>FP</th>
                    <th>FN</th>
                    <th>Recall</th>
                    <th>Net gain</th>
                  </tr>
                </thead>
                <tbody>
                  {metricsData.policy_compare.map((r) => (
                    <tr key={r.policy} className={r.threshold < 0.5 ? 'strong' : ''}>
                      <td>{r.policy}</td>
                      <td>{r.threshold.toFixed(2)}</td>
                      <td>{r.flagged}</td>
                      <td>{r.tp}</td>
                      <td>{r.fp}</td>
                      <td>{r.fn}</td>
                      <td>{r.recall.toFixed(4)}</td>
                      <td>${r.net_gain_test.toLocaleString(undefined, { minimumFractionDigits: 2 })}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <h2 className="section-title">Charts</h2>
            <div className="chart-block">
              <p className="chart-caption">ROC and Precision-Recall curves (test set)</p>
              <img className="chart-img" src="/figures/05_roc_and_pr_curves.png" alt="ROC and PR Curves" />
            </div>
            <div className="chart-block">
              <p className="chart-caption">Probability reliability (validation set)</p>
              <img className="chart-img" src="/figures/04_calibration_curve.png" alt="Probability reliability" />
            </div>
            <div className="chart-block">
              <p className="chart-caption">Net gain vs cutoff (validation set)</p>
              <img className="chart-img" src="/figures/06_threshold_net_gain.png" alt="Net gain vs cutoff" />
            </div>
            <div className="chart-block">
              <p className="chart-caption">SHAP feature importance (test set)</p>
              <img className="chart-img" src="/figures/07_shap_beeswarm.png" alt="SHAP beeswarm" />
            </div>
          </section>

          <section className="section">
            <h2 className="section-title">Notes</h2>
            <ul className="plain-list">
              <li>BankChurners.csv is a static 12-month snapshot, not a multi-month panel.</li>
              <li>Dollar values (V=$200, C=$20, r=0.40) are illustrative assumptions, not real bank financials.</li>
            </ul>
          </section>
        </main>
      )}

      <footer className="footer">
        <span>Data: Kaggle BankChurners (10,127 accounts)</span>
        <a
          href="https://github.com/rsinghsssd-byte/credit-card-churn-prediction"
          target="_blank"
          rel="noreferrer"
        >
          GitHub repository
        </a>
      </footer>
    </div>
  );
}
