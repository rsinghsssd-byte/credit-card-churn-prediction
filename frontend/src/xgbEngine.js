/**
 * Exact in-browser XGBoost (unweighted, depth=3) + Lundberg Path-Dependent TreeSHAP engine.
 *
 * Used automatically for instant 0 ms inference on Vercel, and as a seamless
 * fallback if an optional Hugging Face Space API (VITE_API_URL) is sleeping or unset.
 */

export const ACTION_MAP = {
  Total_Trans_Ct: [
    'Unusual transaction count pattern',
    'Review swipe frequency and trigger a 30-day swipe-streak bonus.',
  ],
  Total_Trans_Amt: [
    'Unusual annual spend level',
    'Offer category-based cashback aligned to spend history.',
  ],
  Total_Ct_Chng_Q4_Q1: [
    'Drop in Q4-vs-Q1 transaction frequency',
    'Send a targeted re-engagement spend bonus.',
  ],
  Total_Amt_Chng_Q4_Q1: [
    'Drop in Q4-vs-Q1 transaction amount',
    'Offer limited-time bonus points on top spend categories.',
  ],
  Total_Revolving_Bal: [
    'Unusual revolving balance signal',
    'Review primary-card usage; pitch rewards or installment perks.',
  ],
  Months_Inactive_12_mon: [
    'Extended inactivity window',
    'Launch a reactivation nudge with an easy-redeem incentive.',
  ],
  Contacts_Count_12_mon: [
    'High customer-service contact count',
    'Schedule a proactive service-recovery call with a senior agent.',
  ],
  Total_Relationship_Count: [
    'Thin banking relationship (few products)',
    'Cross-sell bundled product perks or loyalty tier upgrade.',
  ],
  Avg_Utilization_Ratio: [
    'Unusual credit utilization',
    'Check competitor wallet share; offer a balance/spend promo.',
  ],
  Credit_Limit: [
    'Credit-limit risk profile',
    'Review limit competitiveness and fee-waiver eligibility.',
  ],
};

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

/**
 * One-hot encode the 18 customer inputs matching scikit-learn's ColumnTransformer order.
 */
export function encodeFeatures(customer, modelData) {
  const vec = [];
  for (const col of modelData.numeric_cols) {
    const v = Number(customer[col]);
    vec.push(Number.isFinite(v) ? v : 0);
  }
  for (const col of modelData.categorical_cols) {
    const val = String(customer[col] ?? '');
    const cats = modelData.categories[col] || [];
    for (const cat of cats) {
      vec.push(val === cat ? 1 : 0);
    }
  }
  return vec;
}

function mapToParent(colName, categoricalCols) {
  for (const cat of categoricalCols) {
    if (colName === cat || colName.startsWith(`${cat}_`)) {
      return cat;
    }
  }
  return colName;
}

/**
 * Exact XGBoost raw margin prediction across all active trees.
 */
export function predictMargin(x, modelData) {
  let margin = modelData.base_margin;
  for (const tree of modelData.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      const f = tree.feat[node];
      if (x[f] < tree.thr[node]) {
        node = tree.left[node];
      } else {
        node = tree.right[node];
      }
    }
    margin += tree.val[node];
  }
  return margin;
}

// -----------------------------------------------------------------------------
// Exact Lundberg Algorithm 1: Path-Dependent TreeSHAP
// -----------------------------------------------------------------------------
function extendPath(path, uniqueDepth, zeroFraction, oneFraction, featureIdx) {
  const m = path;
  m.push({ f: featureIdx, z: zeroFraction, o: oneFraction, w: uniqueDepth === 0 ? 1.0 : 0.0 });
  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    m[i + 1].w += oneFraction * m[i].w * (i + 1) / (uniqueDepth + 1);
    m[i].w = zeroFraction * m[i].w * (uniqueDepth - i) / (uniqueDepth + 1);
  }
}

function unwindPath(path, uniqueDepth, idx) {
  const oneFrac = path[idx].o;
  const zeroFrac = path[idx].z;
  let nextOnePortion = path[uniqueDepth].w;

  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    if (oneFrac !== 0) {
      const tmp = path[i].w;
      path[i].w = nextOnePortion * (uniqueDepth + 1) / ((i + 1) * oneFrac);
      nextOnePortion = tmp - path[i].w * zeroFrac * (uniqueDepth - i) / (uniqueDepth + 1);
    } else {
      path[i].w = (path[i].w * (uniqueDepth + 1)) / (zeroFrac * (uniqueDepth - i));
    }
  }
  for (let i = idx; i < uniqueDepth; i += 1) {
    // Only shift (f, z, o) — keep the recomputed subset weights `w` in place!
    path[i].f = path[i + 1].f;
    path[i].z = path[i + 1].z;
    path[i].o = path[i + 1].o;
  }
  path.pop();
}

function unwoundPathSum(path, uniqueDepth, idx) {
  const oneFrac = path[idx].o;
  const zeroFrac = path[idx].z;
  let nextOnePortion = path[uniqueDepth].w;
  let total = 0;
  for (let i = uniqueDepth - 1; i >= 0; i -= 1) {
    if (oneFrac !== 0) {
      const tmp = nextOnePortion * (uniqueDepth + 1) / ((i + 1) * oneFrac);
      total += tmp;
      nextOnePortion = path[i].w - tmp * zeroFrac * (uniqueDepth - i) / (uniqueDepth + 1);
    } else {
      total += (path[i].w / zeroFrac) / ((uniqueDepth - i) / (uniqueDepth + 1));
    }
  }
  return total;
}

function treeShapSingle(tree, x, phi) {
  function recurse(node, uniqueDepth, path, parentZeroFrac, parentOneFrac, parentFeature) {
    const p = path.slice(0, uniqueDepth + 1).map((item) => ({ ...item }));
    extendPath(p, uniqueDepth, parentZeroFrac, parentOneFrac, parentFeature);

    if (tree.left[node] === -1) {
      const leafVal = tree.val[node];
      for (let i = 1; i <= uniqueDepth; i += 1) {
        const w = unwoundPathSum(p, uniqueDepth, i);
        phi[p[i].f] += w * (p[i].o - p[i].z) * leafVal;
      }
      return;
    }

    const fIdx = tree.feat[node];
    const leftChild = tree.left[node];
    const rightChild = tree.right[node];
    const goLeft = x[fIdx] < tree.thr[node];
    const hot = goLeft ? leftChild : rightChild;
    const cold = goLeft ? rightChild : leftChild;

    let incomingZero = 1.0;
    let incomingOne = 1.0;
    let nextDepth = uniqueDepth;

    let foundIdx = -1;
    for (let i = 1; i <= uniqueDepth; i += 1) {
      if (p[i].f === fIdx) {
        foundIdx = i;
        break;
      }
    }
    if (foundIdx !== -1) {
      incomingZero = p[foundIdx].z;
      incomingOne = p[foundIdx].o;
      unwindPath(p, uniqueDepth, foundIdx);
      nextDepth -= 1;
    }

    const nodeCover = tree.cover[node] || 1e-12;
    const hotCover = tree.cover[hot];
    const coldCover = tree.cover[cold];

    recurse(hot, nextDepth + 1, p, (incomingZero * hotCover) / nodeCover, incomingOne, fIdx);
    recurse(cold, nextDepth + 1, p, (incomingZero * coldCover) / nodeCover, 0.0, fIdx);
  }

  recurse(0, 0, [], 1.0, 1.0, -1);
}

/**
 * Full exact prediction + parent-aggregated SHAP in the browser (0 ms).
 */
export function predictLocal(customer, modelData, econ = {}) {
  const threshold = Number(econ.threshold ?? modelData.t_star ?? 0.21);
  const vSaved = Number(econ.v_saved ?? modelData.default_economics?.v ?? 200);
  const cOffer = Number(econ.c_offer ?? modelData.default_economics?.c ?? 20);
  const rPersuasion = Number(econ.r_persuasion ?? modelData.default_economics?.r ?? 0.4);

  const x = encodeFeatures(customer, modelData);
  const margin = predictMargin(x, modelData);
  const prob = sigmoid(margin);

  const phi = new Array(modelData.feature_names.length).fill(0);
  for (const tree of modelData.trees) {
    treeShapSingle(tree, x, phi);
  }

  const parentShap = {};
  for (const col of [...modelData.numeric_cols, ...modelData.categorical_cols]) {
    parentShap[col] = 0;
  }
  for (let i = 0; i < modelData.feature_names.length; i += 1) {
    const parent = mapToParent(modelData.feature_names[i], modelData.categorical_cols);
    parentShap[parent] += phi[i];
  }

  const drivers = Object.entries(parentShap)
    .map(([feature, shapVal]) => ({
      feature,
      value: customer[feature],
      shap: Number(shapVal.toFixed(5)),
    }))
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap));

  const actions = [];
  for (const d of [...drivers].sort((a, b) => b.shap - a.shap)) {
    if (d.shap <= 0) break;
    const [reason, action] = ACTION_MAP[d.feature] || [
      `Elevated risk signal from ${d.feature}`,
      'Review account history before outreach.',
    ];
    actions.push({ feature: d.feature, value: d.value, shap: d.shap, reason, action });
    if (actions.length >= 3) break;
  }

  return {
    source: 'Instant In-Browser Engine',
    model: modelData.model_name,
    churn_probability: Number(prob.toFixed(6)),
    threshold,
    flagged: prob >= threshold,
    expected_net_value: Number((prob * rPersuasion * vSaved - cOffer).toFixed(2)),
    expected_value_base: modelData.shap_expected_value,
    top_drivers: drivers.slice(0, 10),
    all_shap: Object.fromEntries(Object.entries(parentShap).map(([k, v]) => [k, Number(v.toFixed(5))])),
    actions,
  };
}

/**
 * Call Hugging Face FastAPI backend if VITE_API_URL is configured; otherwise fall back
 * cleanly to the exact in-browser engine with zero delay.
 */
export async function predictWithOptionalHF(customer, modelData, econ = {}) {
  const apiUrl = (import.meta?.env?.VITE_API_URL || '').trim().replace(/\/+$/, '');
  if (!apiUrl) {
    return predictLocal(customer, modelData, econ);
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3500);
  try {
    const res = await fetch(`${apiUrl}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        ...customer,
        threshold: Number(econ.threshold ?? modelData.t_star ?? 0.21),
        v_saved: Number(econ.v_saved ?? 200),
        c_offer: Number(econ.c_offer ?? 20),
        r_persuasion: Number(econ.r_persuasion ?? 0.4),
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch {
    return predictLocal(customer, modelData, econ);
  } finally {
    clearTimeout(timer);
  }
}
