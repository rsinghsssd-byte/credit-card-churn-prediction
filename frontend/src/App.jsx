import { useEffect, useMemo, useState } from 'react';
import { predictLocal, predictWithOptionalHF } from './xgbEngine.js';

const CORE_SLIDERS = [
  { key: 'Total_Trans_Ct', label: 'Transactions / Year', min: 10, max: 140, step: 1, fmt: (v) => `${v}` },
  { key: 'Total_Trans_Amt', label: 'Annual Spend ($)', min: 500, max: 18500, step: 50, fmt: (v) => `$${Number(v).toLocaleString()}` },
  { key: 'Total_Revolving_Bal', label: 'Revolving Balance ($)', min: 0, max: 2600, step: 25, fmt: (v) => `$${Number(v).toLocaleString()}` },
  { key: 'Total_Ct_Chng_Q4_Q1', label: 'Q4 vs Q1 Tx Count Ratio', min: 0, max: 3.0, step: 0.01, fmt: (v) => Number(v).toFixed(2) },
  { key: 'Total_Amt_Chng_Q4_Q1', label: 'Q4 vs Q1 Spend Ratio', min: 0, max: 3.0, step: 0.01, fmt: (v) => Number(v).toFixed(2) },
  { key: 'Total_Relationship_Count', label: 'Products Held', min: 1, max: 6, step: 1, fmt: (v) => `${v}` },
  { key: 'Months_Inactive_12_mon', label: 'Months Inactive (12m)', min: 0, max: 6, step: 1, fmt: (v) => `${v} mo` },
  { key: 'Contacts_Count_12_mon', label: 'Service Contacts (12m)', min: 0, max: 6, step: 1, fmt: (v) => `${v}` },
];

const FEATURE_LABELS = {
  Customer_Age: 'Age',
  Gender: 'Gender',
  Dependent_count: 'Dependents',
  Education_Level: 'Education',
  Marital_Status: 'Marital Status',
  Income_Category: 'Income Band',
  Card_Category: 'Card Tier',
  Months_on_book: 'Tenure (mo)',
  Total_Relationship_Count: 'Products Held',
  Months_Inactive_12_mon: 'Inactive Months',
  Contacts_Count_12_mon: 'Service Contacts',
  Credit_Limit: 'Credit Limit',
  Total_Revolving_Bal: 'Revolving Balance',
  Total_Amt_Chng_Q4_Q1: 'Q4/Q1 Spend Ratio',
  Total_Trans_Amt: 'Annual Spend',
  Total_Trans_Ct: 'Transactions / Yr',
  Total_Ct_Chng_Q4_Q1: 'Q4/Q1 Tx Ratio',
  Avg_Utilization_Ratio: 'Utilization Ratio',
};

const API_CONFIGURED = Boolean((import.meta.env.VITE_API_URL || '').trim());

export default function App() {
  const [tab, setTab] = useState('simulator');
  const [modelData, setModelData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [loadError, setLoadError] = useState('');

  const [activePreset, setActivePreset] = useState('high_risk_tp');
  const [customer, setCustomer] = useState(null);
  const [showMore, setShowMore] = useState(false);

  const [threshold, setThreshold] = useState(0.21);
  const [vSaved, setVSaved] = useState(200);
  const [cOffer, setCOffer] = useState(20);
  const [rPersuasion, setRPersuasion] = useState(0.4);

  const [remoteResult, setRemoteResult] = useState(null);

  useEffect(() => {
    Promise.all([
      fetch('/model_trees.json').then((r) => {
        if (!r.ok) throw new Error('Failed to load model_trees.json');
        return r.json();
      }),
      fetch('/metrics.json').then((r) => {
        if (!r.ok) throw new Error('Failed to load metrics.json');
        return r.json();
      }),
    ])
      .then(([m, met]) => {
        setModelData(m);
        setMetricsData(met);
        const initial = m.presets.find((p) => p.id === 'high_risk_tp') || m.presets[0];
        setActivePreset(initial.id);
        setCustomer({ ...initial.features });
        setThreshold(m.t_star ?? 0.21);
      })
      .catch((err) => setLoadError(err.message));
  }, []);

  const localResult = useMemo(() => {
    if (!modelData || !customer) return null;
    return predictLocal(customer, modelData, {
      threshold,
      v_saved: vSaved,
      c_offer: cOffer,
      r_persuasion: rPersuasion,
    });
  }, [modelData, customer, threshold, vSaved, cOffer, rPersuasion]);

  // If VITE_API_URL is set, query the Hugging Face Space API with debounced fallback to instant local engine.
  useEffect(() => {
    if (!API_CONFIGURED || !modelData || !customer) return undefined;
    let cancelled = false;
    const t = setTimeout(() => {
      predictWithOptionalHF(customer, modelData, {
        threshold,
        v_saved: vSaved,
        c_offer: cOffer,
        r_persuasion: rPersuasion,
      }).then((res) => {
        if (!cancelled) setRemoteResult(res);
      });
    }, 220);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [modelData, customer, threshold, vSaved, cOffer, rPersuasion]);

  const result = remoteResult && remoteResult.source === 'Hugging Face API' ? remoteResult : localResult;

  function applyPreset(preset) {
    setActivePreset(preset.id);
    setCustomer({ ...preset.features });
  }

  function updateField(key, value) {
    setActivePreset('custom');
    setCustomer((prev) => ({ ...prev, [key]: value }));
  }

  if (loadError) {
    return (
      <div className="loading-state">
        <h2>Could not load model artifacts</h2>
        <p style={{ color: '#5a6778' }}>{loadError}</p>
      </div>
    );
  }

  if (!modelData || !metricsData || !customer || !result) {
    return (
      <div className="loading-state">
        <h2 style={{ color: '#0f2744', marginTop: 0 }}>Loading Credit Card Churn Model…</h2>
        <p style={{ color: '#5a6778', marginBottom: 0 }}>
          Initializing 318 XGBoost trees for instant in-browser inference.
        </p>
      </div>
    );
  }

  const maxAbsShap = Math.max(
    0.25,
    ...result.top_drivers.slice(0, 8).map((d) => Math.abs(d.shap))
  );
  const probPct = (result.churn_probability * 100).toFixed(1);
  const isHF = result.source === 'Hugging Face API';
  const testXgb = metricsData.test_models.find((m) => m.model.startsWith('XGBoost'));

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div>
            <div className="brand-eyebrow">Interactive Risk Analytics Demo</div>
            <h1 className="brand-title">Credit Card Churn Risk Simulator</h1>
            <p className="brand-sub">
              Simplified XGBoost (depth=3, 18 clean features) · Live SHAP driver breakdown · Zero cold-start
            </p>
          </div>
          <div className="top-right">
            <div className="engine-pill" title="Predictions match Python XGBoost + SHAP to < 5e-6">
              <span className={`engine-dot ${isHF ? 'hf' : ''}`} />
              <span>{result.source}</span>
            </div>
          </div>
        </div>
        <nav className="tabs-bar">
          <button
            className={`tab-btn ${tab === 'simulator' ? 'active' : ''}`}
            onClick={() => setTab('simulator')}
          >
            Live Churn Simulator
          </button>
          <button
            className={`tab-btn ${tab === 'benchmarks' ? 'active' : ''}`}
            onClick={() => setTab('benchmarks')}
          >
            Model Benchmarks & Insights
          </button>
        </nav>
      </header>

      <main className="container">
        {tab === 'simulator' ? (
          <>
            <div className="presets-row">
              {modelData.presets.map((p) => (
                <button
                  key={p.id}
                  className={`preset-btn ${activePreset === p.id ? 'active' : ''}`}
                  onClick={() => applyPreset(p)}
                >
                  <div className="preset-head">
                    <span className="preset-label">{p.label}</span>
                    <span className={`preset-tag ${p.actual === 'Churned' ? 'churn' : 'retain'}`}>
                      {p.actual}
                    </span>
                  </div>
                  <div className="preset-sub">{p.subtitle}</div>
                </button>
              ))}
            </div>

            <div className="sim-grid">
              {/* LEFT: Customer Controls */}
              <div className="card">
                <h2 className="card-title">Customer Profile Controls</h2>
                <p className="card-sub">
                  Adjust the 8 behavioral drivers below to watch churn risk, SHAP bars, and retention actions update live.
                </p>

                <div className="sliders-grid">
                  {CORE_SLIDERS.map((s) => (
                    <div className="field" key={s.key}>
                      <div className="field-top">
                        <label className="field-label" htmlFor={s.key}>
                          {s.label}
                        </label>
                        <span className="field-value">{s.fmt(customer[s.key])}</span>
                      </div>
                      <input
                        id={s.key}
                        type="range"
                        min={s.min}
                        max={s.max}
                        step={s.step}
                        value={customer[s.key]}
                        onChange={(e) => updateField(s.key, Number(e.target.value))}
                      />
                    </div>
                  ))}
                </div>

                <button
                  className="drawer-toggle"
                  onClick={() => setShowMore((prev) => !prev)}
                  type="button"
                >
                  <span>Demographics & Credit Profile (10 more features)</span>
                  <span>{showMore ? 'Hide ▲' : 'Show ▼'}</span>
                </button>

                {showMore && (
                  <div className="drawer-body">
                    <div className="field">
                      <label className="field-label">Age</label>
                      <input
                        type="number"
                        min={18}
                        max={95}
                        value={customer.Customer_Age}
                        onChange={(e) => updateField('Customer_Age', Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Tenure (Months on Book)</label>
                      <input
                        type="number"
                        min={0}
                        max={120}
                        value={customer.Months_on_book}
                        onChange={(e) => updateField('Months_on_book', Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Dependents</label>
                      <input
                        type="number"
                        min={0}
                        max={10}
                        value={customer.Dependent_count}
                        onChange={(e) => updateField('Dependent_count', Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Credit Limit ($)</label>
                      <input
                        type="number"
                        min={1000}
                        max={40000}
                        step={100}
                        value={customer.Credit_Limit}
                        onChange={(e) => updateField('Credit_Limit', Number(e.target.value))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Avg Utilization Ratio (0–1)</label>
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.01}
                        value={customer.Avg_Utilization_Ratio}
                        onChange={(e) => updateField('Avg_Utilization_Ratio', Number(e.target.value))}
                      />
                    </div>
                    {modelData.categorical_cols.map((cat) => (
                      <div className="field" key={cat}>
                        <label className="field-label">{FEATURE_LABELS[cat] || cat}</label>
                        <select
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
              </div>

              {/* RIGHT: Live Prediction, SHAP & Actions */}
              <div className="stack">
                <div className="card">
                  <div className="score-hero">
                    <div className={`prob-box ${result.flagged ? 'high' : 'low'}`}>
                      <div className="prob-num">{probPct}%</div>
                      <div className="prob-caption">Churn Risk</div>
                    </div>
                    <div>
                      <div className={`decision-badge ${result.flagged ? 'flag' : 'safe'}`}>
                        {result.flagged ? '● Flag for Retention Offer' : '● Low Risk — No Offer Needed'}
                      </div>
                      <p className="decision-desc">
                        {result.flagged
                          ? `Predicted risk (${probPct}%) meets or exceeds your active threshold (${(threshold * 100).toFixed(0)}%). Sending a targeted $${cOffer} offer is recommended.`
                          : `Predicted risk (${probPct}%) sits below your active threshold (${(threshold * 100).toFixed(0)}%). Hold offer budget for higher-risk accounts.`}
                      </p>
                    </div>
                  </div>

                  <div className="gauge-wrap">
                    <div
                      className="gauge-threshold-label"
                      style={{ left: `${Math.min(96, Math.max(4, threshold * 100))}%` }}
                    >
                      t = {threshold.toFixed(2)}
                    </div>
                    <div
                      className="gauge-threshold"
                      style={{ left: `${threshold * 100}%` }}
                    />
                    <div
                      className="gauge-marker"
                      style={{ left: `${Math.min(100, Math.max(0, result.churn_probability * 100))}%` }}
                    />
                  </div>
                  <div className="gauge-ticks">
                    <span>0%</span>
                    <span>25%</span>
                    <span>50%</span>
                    <span>75%</span>
                    <span>100%</span>
                  </div>

                  <div className="mini-metrics">
                    <div className="mini-stat">
                      <div className="mini-stat-label">Active Cutoff</div>
                      <div className="mini-stat-val">{threshold.toFixed(2)}</div>
                    </div>
                    <div className="mini-stat">
                      <div className="mini-stat-label">Expected Net Value</div>
                      <div className={`mini-stat-val ${result.expected_net_value >= 0 ? 'pos' : 'neg'}`}>
                        {result.expected_net_value >= 0 ? '+' : '-'}${Math.abs(result.expected_net_value).toFixed(2)}
                      </div>
                    </div>
                    <div className="mini-stat">
                      <div className="mini-stat-label">Portfolio Base Rate</div>
                      <div className="mini-stat-val">{metricsData.dataset.churn_pct}%</div>
                    </div>
                  </div>

                  <div className="econ-row">
                    <div className="field">
                      <label className="field-label">Threshold t*</label>
                      <input
                        type="number"
                        min={0.05}
                        max={0.95}
                        step={0.01}
                        value={threshold}
                        onChange={(e) => setThreshold(Math.min(0.95, Math.max(0.05, Number(e.target.value) || 0.21)))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Save Value V ($)</label>
                      <input
                        type="number"
                        min={0}
                        step={10}
                        value={vSaved}
                        onChange={(e) => setVSaved(Math.max(0, Number(e.target.value) || 0))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Offer Cost C ($)</label>
                      <input
                        type="number"
                        min={0}
                        step={5}
                        value={cOffer}
                        onChange={(e) => setCOffer(Math.max(0, Number(e.target.value) || 0))}
                      />
                    </div>
                    <div className="field">
                      <label className="field-label">Persuasion r</label>
                      <input
                        type="number"
                        min={0}
                        max={1}
                        step={0.05}
                        value={rPersuasion}
                        onChange={(e) => setRPersuasion(Math.min(1, Math.max(0, Number(e.target.value) || 0)))}
                      />
                    </div>
                  </div>
                  <p className="econ-note">
                    Formula: Expected Net Value = p × r × V − C (illustrative assumptions, not real bank financials). Default t* = 0.21 was chosen on the Validation set.
                  </p>
                </div>

                <div className="card">
                  <h2 className="card-title">Why This Score? (Live SHAP Drivers)</h2>
                  <p className="card-sub">
                    Exact contribution of each original feature (one-hot columns grouped together).
                  </p>
                  <div className="shap-legend">
                    <span>
                      <span className="legend-dot" style={{ background: '#d1495b' }} />
                      Pushes risk UP
                    </span>
                    <span>
                      <span className="legend-dot" style={{ background: '#2a6f97' }} />
                      Pushes risk DOWN
                    </span>
                  </div>
                  <div className="shap-list">
                    {result.top_drivers.slice(0, 8).map((d) => {
                      const pct = Math.min(50, (Math.abs(d.shap) / maxAbsShap) * 48);
                      const isPos = d.shap >= 0;
                      return (
                        <div className="shap-row" key={d.feature}>
                          <div className="shap-name" title={`${d.feature} = ${d.value}`}>
                            {FEATURE_LABELS[d.feature] || d.feature}{' '}
                            <span className="shap-val-sub">({d.value})</span>
                          </div>
                          <div className="shap-track">
                            <div className="shap-center" />
                            <div
                              className={`shap-bar ${isPos ? 'pos' : 'neg'}`}
                              style={{
                                left: isPos ? '50%' : `${50 - pct}%`,
                                width: `${pct}%`,
                              }}
                            />
                          </div>
                          <div className={`shap-num ${isPos ? 'pos' : 'neg'}`}>
                            {isPos ? '+' : ''}
                            {d.shap.toFixed(2)}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="card">
                  <h2 className="card-title">Plain-English Retention Actions</h2>
                  <p className="card-sub">Top risk-increasing drivers mapped to suggested outreach.</p>
                  {result.actions.length === 0 ? (
                    <p style={{ margin: 0, fontSize: 13, color: '#1b8a70', fontWeight: 600 }}>
                      No major upward risk drivers detected — standard loyalty engagement is sufficient.
                    </p>
                  ) : (
                    <div className="action-list">
                      {result.actions.map((a) => (
                        <div className="action-item" key={a.feature}>
                          <div className="action-head">
                            <span>
                              {FEATURE_LABELS[a.feature] || a.feature} = {a.value}
                            </span>
                            <span style={{ color: '#d1495b' }}>+{a.shap.toFixed(2)}</span>
                          </div>
                          <div className="action-reason">{a.reason}</div>
                          <div className="action-text">→ {a.action}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Test PR-AUC</div>
                <div className="kpi-value">{testXgb.pr_auc.toFixed(4)}</div>
                <div className="kpi-sub">vs. 0.7086 Logistic Regression</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Test ROC-AUC</div>
                <div className="kpi-value">{testXgb.roc_auc.toFixed(4)}</div>
                <div className="kpi-sub">1,520 untouched test accounts</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Test Precision (t=0.50)</div>
                <div className="kpi-value">{(testXgb.precision * 100).toFixed(1)}%</div>
                <div className="kpi-sub">Only 4 false positives / 1,276 stayers</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Test Recall (t*={metricsData.val_t_star.toFixed(2)})</div>
                <div className="kpi-value">
                  {(metricsData.policy_compare[1].recall * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">
                  +$360 simulated lift vs. t=0.50
                </div>
              </div>
            </div>

            <div className="card" style={{ marginBottom: 20 }}>
              <h2 className="card-title">Untouched Test Set Model Comparison (threshold = 0.50, raw_18)</h2>
              <p className="card-sub">
                All models trained on 7,088 accounts and evaluated once on 1,520 untouched test accounts (244 churners).
              </p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>PR-AUC</th>
                      <th>ROC-AUC</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1</th>
                      <th>Accuracy</th>
                      <th>Brier ↓</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metricsData.test_models.map((m) => (
                      <tr key={m.model} className={m.model.startsWith('XGBoost') ? 'highlight' : ''}>
                        <td>{m.model}</td>
                        <td>{m.pr_auc.toFixed(4)}</td>
                        <td>{m.roc_auc.toFixed(4)}</td>
                        <td>{m.precision.toFixed(4)}</td>
                        <td>{m.recall.toFixed(4)}</td>
                        <td>{m.f1.toFixed(4)}</td>
                        <td>{m.accuracy.toFixed(4)}</td>
                        <td>{m.brier_score.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h2 className="card-title">Business Threshold Comparison (Test Set, V=$200, C=$20, r=0.40)</h2>
              <p className="card-sub">
                Threshold t* = {metricsData.val_t_star.toFixed(2)} was chosen strictly on Validation (Net Gain = $
                {metricsData.val_net_gain.toLocaleString()}) and applied once to Test.
              </p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>Threshold</th>
                      <th>Flagged</th>
                      <th>% Base</th>
                      <th>TP</th>
                      <th>FP</th>
                      <th>FN</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>Test Net Gain</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metricsData.policy_compare.map((row) => (
                      <tr key={row.policy} className={row.threshold < 0.5 ? 'highlight' : ''}>
                        <td>{row.policy}</td>
                        <td>{row.threshold.toFixed(2)}</td>
                        <td>{row.flagged}</td>
                        <td>{row.pct_contacted.toFixed(2)}%</td>
                        <td>{row.tp}</td>
                        <td>{row.fp}</td>
                        <td>{row.fn}</td>
                        <td>{row.precision.toFixed(4)}</td>
                        <td>{row.recall.toFixed(4)}</td>
                        <td>${row.net_gain_test.toLocaleString(undefined, { minimumFractionDigits: 2 })}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="charts-grid">
              <div className="card">
                <h2 className="card-title">ROC & Precision-Recall Curves</h2>
                <p className="card-sub">Untouched Test set — PR-AUC isolates minority churners.</p>
                <img className="chart-img" src="/figures/05_roc_and_pr_curves.png" alt="ROC and PR Curves" />
              </div>
              <div className="card">
                <h2 className="card-title">Probability Reliability Curves</h2>
                <p className="card-sub">Unweighted XGBoost beats scale_pos_weight on calibration.</p>
                <img className="chart-img" src="/figures/04_calibration_curve.png" alt="Calibration Curve" />
              </div>
              <div className="card">
                <h2 className="card-title">Validation Net Gain vs. Threshold</h2>
                <p className="card-sub">Sensitivity check across persuasion rates r ∈ &#123;0.25, 0.40, 0.60&#125;.</p>
                <img className="chart-img" src="/figures/06_threshold_net_gain.png" alt="Threshold Net Gain" />
              </div>
              <div className="card">
                <h2 className="card-title">Global SHAP Beeswarm</h2>
                <p className="card-sub">Top 15 drivers across all 1,520 test accounts.</p>
                <img className="chart-img" src="/figures/07_shap_beeswarm.png" alt="SHAP Beeswarm" />
              </div>
            </div>

            <div className="caveat-box">
              <strong>Important Limitations:</strong> (1) <code>BankChurners.csv</code> is a static 12-month snapshot, not a multi-month panel—a real production banking deployment must separate feature window <em>t</em> from future churn window <em>t+1..t+3</em>. (2) Dollar figures (<code>V=$200</code>, <code>C=$20</code>, <code>r=0.40</code>) are illustrative assumptions used to demonstrate threshold optimization, not real bank financials.
            </div>
          </>
        )}
      </main>

      <footer className="footer">
        <span>Dataset: Kaggle BankChurners (10,127 accounts, 16.07% churn) · Exact XGBoost + TreeSHAP</span>
        <a
          href="https://github.com/rsinghsssd-byte/credit-card-churn-prediction"
          target="_blank"
          rel="noreferrer"
        >
          View Code & Notebook on GitHub →
        </a>
      </footer>
    </div>
  );
}
