export default function PipelineView() {
  return (
    <main>
      <div className="toc">
        <a href="#s1">1. Data source</a>
        <a href="#s2">2. Data cleaning</a>
        <a href="#s3">3. Removed features</a>
        <a href="#s4">4. One-hot encoding</a>
        <a href="#s5">5. EDA findings</a>
        <a href="#s6">6. Data split</a>
        <a href="#s7">7. XGBoost</a>
        <a href="#s8">8. Metrics &amp; results</a>
        <a href="#s9">9. Business decisions</a>
      </div>

      {/* 1. Data source */}
      <section className="section" id="s1">
        <h2 className="section-title">
          <span className="step-num">1.</span>Where we took our data
        </h2>
        <p className="body-text">
          We used the public Kaggle Credit Card Customers dataset (<code>sakshigoyal7/credit-card-customers</code>),
          stored at <code>data/raw/BankChurners.csv</code>. It contains credit card usage, credit limit, account
          tenure, and demographic details for <strong>10,127 customers</strong> across <strong>23 columns</strong>.
        </p>

        <div className="summary-strip" style={{ margin: '16px 0 14px' }}>
          <div>
            <div className="summary-num">10,127</div>
            <div className="summary-label">Total accounts</div>
          </div>
          <div>
            <div className="summary-num">23</div>
            <div className="summary-label">Raw columns</div>
          </div>
          <div>
            <div className="summary-num text-retained">8,500</div>
            <div className="summary-label">Retained (83.93%)</div>
          </div>
          <div>
            <div className="summary-num text-churn">1,627</div>
            <div className="summary-label">Churn (16.07%)</div>
          </div>
        </div>

        <ul className="plain-list">
          <li>
            <strong>Card activity (8 columns):</strong> swipes, total spend, revolving balance, Q4 vs. Q1 changes,
            products held, inactive months, and support contacts.
          </li>
          <li>
            <strong>Account &amp; credit (4 columns):</strong> credit limit, utilization ratio, months on book, and
            card tier (<code>Blue</code>, <code>Silver</code>, <code>Gold</code>, <code>Platinum</code>).
          </li>
          <li>
            <strong>Demographics (6 columns):</strong> age, gender, dependents, education, marital status, and income
            band.
          </li>
          <li>
            <strong>Target + dropped columns (5 columns):</strong> <code>Attrition_Flag</code> (label) plus 4 columns
            removed in Step 3.
          </li>
        </ul>
        <p className="note">
          Caveat: <code>BankChurners.csv</code> is a static 12-month snapshot, not a multi-month time series. In a
          real bank deployment, past features (window <em>t</em>) must be separated from future churn (window{' '}
          <em>t+1..t+3</em>).
        </p>
      </section>

      {/* 2. Data cleaning */}
      <section className="section" id="s2">
        <h2 className="section-title">
          <span className="step-num">2.</span>How we cleaned our data
        </h2>
        <p className="body-text">
          Before doing any modeling, we ran four straightforward integrity checks on the raw CSV to make sure the data
          was trustworthy and consistent.
        </p>
        <ul className="plain-list">
          <li>
            <strong>Verified shape and duplicates:</strong> confirmed exactly <code>10,127</code> rows ×{' '}
            <code>23</code> columns and <code>10,127</code> unique <code>CLIENTNUM</code> IDs (<code>0</code>{' '}
            duplicate accounts).
          </li>
          <li>
            <strong>Converted the target to numbers:</strong> mapped <code>Attrition_Flag</code> so{' '}
            <span className="text-retained">Existing Customer → 0</span> and{' '}
            <span className="text-churn">Attrited Customer → 1</span>, with <code>0</code> unmapped or blank labels.
          </li>
          <li>
            <strong>Checked for standard nulls:</strong> found <code>0</code> standard <code>NaN</code> values
            anywhere in the table.
          </li>
          <li>
            <strong>Caught hidden missing values (<code>"Unknown"</code>):</strong> missing text values were stored as
            the word <code>"Unknown"</code> instead of empty cells — <code>1,519</code> in <code>Education_Level</code>{' '}
            (15.00%), <code>1,112</code> in <code>Income_Category</code> (10.98%), and <code>749</code> in{' '}
            <code>Marital_Status</code> (7.40%). Dropping them would delete <strong>3,046 unique rows (30.08% of the
            dataset)</strong>, so we kept <code>"Unknown"</code> as its own explicit category.
          </li>
        </ul>
      </section>

      {/* 3. Removed features */}
      <section className="section" id="s3">
        <h2 className="section-title">
          <span className="step-num">3.</span>Why we removed some features
        </h2>
        <p className="body-text">
          Out of the 22 non-target columns, we removed <strong>4 columns</strong> and kept the remaining{' '}
          <strong>18 clean features (<code>raw_18</code>)</strong> for every model.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Column removed</th>
                <th>Action</th>
                <th>Why we removed it</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>CLIENTNUM</code></td>
                <td className="text-churn">Dropped</td>
                <td className="wrap-cell">
                  Arbitrary customer ID number. Keeping it risks memorizing specific account IDs instead of learning
                  real customer behavior.
                </td>
              </tr>
              <tr>
                <td><code>Naive_Bayes_Classifier_..._1</code></td>
                <td className="text-churn">Dropped</td>
                <td className="wrap-cell">
                  Pre-computed churn probability accidentally left inside the Kaggle CSV. Leaving it in causes severe
                  target leakage (near-100% fake accuracy) because that value would never exist in advance.
                </td>
              </tr>
              <tr>
                <td><code>Naive_Bayes_Classifier_..._2</code></td>
                <td className="text-churn">Dropped</td>
                <td className="wrap-cell">
                  Complement probability (<code>1 − col_1</code>) from the same pre-computed Naive Bayes model. Same
                  severe target leakage as column 1.
                </td>
              </tr>
              <tr>
                <td><code>Avg_Open_To_Buy</code></td>
                <td className="text-churn">Dropped</td>
                <td className="wrap-cell">
                  Exact linear copy of <code>Credit_Limit − Total_Revolving_Bal</code> (max difference{' '}
                  <code>5.68e-14</code>, correlation <code>0.9960</code> with <code>Credit_Limit</code>). Removing it
                  prevents instability in Logistic Regression and split importance in SHAP.
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* 4. One-hot encoding */}
      <section className="section" id="s4">
        <h2 className="section-title">
          <span className="step-num">4.</span>The one-hot encoding part
        </h2>
        <p className="body-text">
          Models only read numbers, not words like <code>"High"</code> or <code>"Unknown"</code>. If we assigned
          integers like <code>Low = 0, High = 1, Unknown = 2</code>, we would invent a fake order — telling the model
          that <code>"Unknown"</code> is somehow larger than <code>"High"</code>.
        </p>
        <p className="body-text">
          Instead, we used <code>OneHotEncoder(handle_unknown="ignore")</code>, which turns each text category into
          its own neutral <code>0 / 1</code> switch. Example for <code>Income_Category</code>:
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Raw value</th>
                <th><code>Less than $40K</code></th>
                <th><code>$40K - $60K</code></th>
                <th><code>$60K - $80K</code></th>
                <th><code>$80K - $120K</code></th>
                <th><code>$120K +</code></th>
                <th><code>Unknown</code></th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>Less than $40K</code></td>
                <td>1</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td>
              </tr>
              <tr>
                <td><code>$80K - $120K</code></td>
                <td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>0</td>
              </tr>
              <tr>
                <td><code>Unknown</code></td>
                <td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>1</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="note">
          Across all 5 text columns (2 Gender + 4 Marital + 7 Education + 6 Income + 4 Card = 23 binary columns) plus
          13 numeric columns, our final matrix has <strong>36 numeric columns</strong>. Setting{' '}
          <code>handle_unknown="ignore"</code> prevents crashes if a new category appears later. For Logistic
          Regression only, numeric columns were also scaled with <code>StandardScaler</code> (fit strictly on training
          data); tree models do not need scaling.
        </p>
      </section>

      {/* 5. EDA findings */}
      <section className="section" id="s5">
        <h2 className="section-title">
          <span className="step-num">5.</span>Major findings from exploratory data analysis (EDA)
        </h2>
        <p className="body-text">
          Comparing <span className="text-retained">Retained</span> vs. <span className="text-churn">Churn</span>{' '}
          accounts showed that <strong>card usage behavior</strong> separates churners far more clearly than
          demographics.
        </p>

        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Behavioral feature</th>
                <th>Retained median</th>
                <th>Churn median</th>
                <th>What it shows</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><code>Total_Trans_Ct</code></td>
                <td className="text-retained">71</td>
                <td className="text-churn">43</td>
                <td className="wrap-cell">Churners make ~39% fewer purchases per year.</td>
              </tr>
              <tr>
                <td><code>Total_Trans_Amt</code></td>
                <td className="text-retained">$4,100</td>
                <td className="text-churn">$2,329</td>
                <td className="wrap-cell">Churners spend ~43% less per year.</td>
              </tr>
              <tr>
                <td><code>Total_Revolving_Bal</code></td>
                <td className="text-retained">$1,364</td>
                <td className="text-churn">$0</td>
                <td className="wrap-cell">Large spike at $0 unpaid balance among churners.</td>
              </tr>
              <tr>
                <td><code>Total_Ct_Chng_Q4_Q1</code></td>
                <td className="text-retained">0.721</td>
                <td className="text-churn">0.531</td>
                <td className="wrap-cell">Activity drops more sharply late in the year for churners.</td>
              </tr>
              <tr>
                <td><code>Total_Relationship_Count</code></td>
                <td className="text-retained">4</td>
                <td className="text-churn">3</td>
                <td className="wrap-cell">Customers holding fewer bank products leave more often.</td>
              </tr>
              <tr>
                <td><code>Months_Inactive_12_mon</code></td>
                <td className="text-retained">2</td>
                <td className="text-churn">3</td>
                <td className="wrap-cell">More idle months (mean 2.69 churn vs. 2.27 retained).</td>
              </tr>
              <tr>
                <td><code>Contacts_Count_12_mon</code></td>
                <td className="text-retained">2</td>
                <td className="text-churn">3</td>
                <td className="wrap-cell">More support contacts (mean 2.97 churn vs. 2.36 retained).</td>
              </tr>
            </tbody>
          </table>
        </div>

        <h3 className="subhead">Non-linear &quot;spend wave&quot; (why trees beat straight lines)</h3>
        <p className="body-text">
          Churn does <em>not</em> drop smoothly as annual spend goes up. In this dataset, churn is low at{' '}
          <code>$3,500–$5,000</code> (<strong>1.6%</strong> across 3,853 accounts), jumps up sharply at{' '}
          <code>$7,000–$10,000</code> (<strong>29.6%</strong> overall, and 94.5% when swipes are 50–70), and drops to{' '}
          <strong>0.0%</strong> above <code>$13,000</code> (0 of 714 accounts). Straight-line models cannot capture
          that curve, whereas tree models like XGBoost handle it naturally.
        </p>
        <p className="note">
          Demographics stayed close to the 16.07% portfolio average (e.g., Female 17.36% vs. Male 14.62%). One
          apparent outlier — <code>Platinum</code> at 25.00% churn — has only <code>n = 20</code> accounts, too small
          to over-interpret.
        </p>

        <div className="chart-block">
          <p className="chart-caption">Behavioral distributions (Retained vs. Churn, dashed lines = median)</p>
          <img className="chart-img" src="/figures/01_eda_behavioral_distributions.png" alt="Behavioral distributions" />
        </div>
        <div className="chart-block">
          <p className="chart-caption">Churn rates by category (with segment counts)</p>
          <img className="chart-img" src="/figures/02_eda_categorical_churn_rates.png" alt="Categorical churn rates" />
        </div>
      </section>

      {/* 6. Split */}
      <section className="section" id="s6">
        <h2 className="section-title">
          <span className="step-num">6.</span>How we split our data and why
        </h2>
        <p className="body-text">
          We split the 10,127 rows into <strong>three separate, non-overlapping buckets</strong> using{' '}
          <code>random_state = 42</code> before fitting any scaler, encoder, or model:
        </p>

        <div className="summary-strip three" style={{ margin: '16px 0 14px' }}>
          <div>
            <div className="summary-num">7,088 (70%)</div>
            <div className="summary-label">Train — model learns here</div>
          </div>
          <div>
            <div className="summary-num">1,519 (15%)</div>
            <div className="summary-label">Validation — tuning &amp; cutoff</div>
          </div>
          <div>
            <div className="summary-num">1,520 (15%)</div>
            <div className="summary-label">Test — sealed final check</div>
          </div>
        </div>

        <ul className="plain-list">
          <li>
            <strong>Why three splits instead of two?</strong> So we can use <code>Validation</code> for early stopping,
            probability checks, and picking the business cutoff <code>t*</code> — leaving <code>Test</code> completely
            untouched for one honest final evaluation.
          </li>
          <li>
            <strong>Why stratified?</strong> Because only 16.07% of customers churn. Passing <code>stratify=y</code>{' '}
            guarantees every bucket keeps the same churn ratio (all splits stayed within <code>0.02</code> percentage
            points of <code>16.066%</code>, with <code>0</code> overlapping rows).
          </li>
          <li>
            <strong>Zero leakage:</strong> <code>StandardScaler</code>, <code>OneHotEncoder</code>, and{' '}
            <code>scale_pos_weight</code> were always fitted strictly on training data (or inside each cross-validation
            fold), never on validation or test data.
          </li>
        </ul>
      </section>

      {/* 7. XGBoost */}
      <section className="section" id="s7">
        <h2 className="section-title">
          <span className="step-num">7.</span>What is XGBoost and how we made the predictor
        </h2>
        <p className="body-text">
          XGBoost (Extreme Gradient Boosting) is a machine learning method that builds a sequence of many small,
          simple decision trees rather than relying on one big tree. Every new tree looks at the mistakes made by the
          trees before it and adds a small correction to reduce those errors. Instead of jumping aggressively, it uses
          a small step size (<code>learning_rate = 0.05</code>) so predictions improve smoothly without memorizing
          noise. When the predictions are summed together, they produce a single churn probability from 0% to 100%.
        </p>
        <p className="body-text">
          To build the predictor cleanly, we tested a compact 6-config <strong>5-fold stratified CV</strong> grid on{' '}
          <code>Train + Val</code> comparing <code>max_depth</code> in <code>[3, 4, 5]</code> with and without{' '}
          <code>scale_pos_weight</code> (5.2230). Shallow <strong>unweighted XGBoost (<code>max_depth = 3</code>)</strong>{' '}
          won CV outright (<code>0.9729 ± 0.0077</code> PR-AUC, <code>0.0201</code> Brier). When fit on{' '}
          <code>Train</code> with early stopping watching <code>Val</code> PR-AUC (<code>early_stopping_rounds = 40</code>,{' '}
          <code>subsample = 0.8</code>, <code>colsample_bytree = 0.8</code>, <code>reg_lambda = 1.0</code>), it stopped
          at tree <strong>317</strong> and beat <code>scale_pos_weight</code> on both Val PR-AUC (<code>0.9671</code>{' '}
          vs. <code>0.9650</code>) and probability reliability (Val Brier <code>0.0223</code> vs. <code>0.0300</code>).
        </p>

        <div className="chart-block">
          <p className="chart-caption">Probability reliability on validation set (unweighted vs. scale_pos_weight)</p>
          <img className="chart-img narrow" src="/figures/04_calibration_curve.png" alt="Calibration curve" />
        </div>
      </section>

      {/* 8. Metrics & Model comparison */}
      <section className="section" id="s8">
        <h2 className="section-title">
          <span className="step-num">8.</span>Metrics (1-line definitions) &amp; model comparison
        </h2>
        <ul className="plain-list">
          <li>
            <strong>Accuracy:</strong> percentage of all customers guessed right — misleading here because predicting
            &quot;Retained&quot; for everyone still gets 83.95% accuracy.
          </li>
          <li>
            <strong>Precision:</strong> of all customers flagged as churn, the fraction who actually churned (measures
            wasted offers).
          </li>
          <li>
            <strong>Recall:</strong> of all customers who truly churned, the fraction our model caught (measures missed
            churners).
          </li>
          <li>
            <strong>F1 Score:</strong> single balanced average combining Precision and Recall (drops to 0 if either one
            is 0).
          </li>
          <li>
            <strong>ROC-AUC:</strong> probability that a random churner receives a higher risk score than a random
            retained customer (0.50 = random, 1.00 = perfect).
          </li>
          <li>
            <strong>PR-AUC (primary metric):</strong> summary of Precision vs. Recall across every cutoff, focusing
            strictly on the minority churn class (no-skill baseline = 0.161).
          </li>
          <li>
            <strong>Brier Score:</strong> average squared gap between predicted probability and actual outcome (0 or
            1); lower means more honest probabilities.
          </li>
        </ul>

        <h3 className="subhead">Untouched test set results (1,520 accounts, 244 churners, cutoff = 0.50)</h3>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Model (<code>raw_18</code>)</th>
                <th>PR-AUC</th>
                <th>ROC-AUC</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Accuracy</th>
                <th>Brier</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Dummy (most_frequent)</td>
                <td>0.1605</td>
                <td>0.5000</td>
                <td>0.0000</td>
                <td>0.0000</td>
                <td>0.0000</td>
                <td>0.8395</td>
                <td>0.1605</td>
              </tr>
              <tr>
                <td>Logistic Regression (balanced)</td>
                <td>0.7086</td>
                <td>0.9120</td>
                <td>0.5158</td>
                <td>0.8033</td>
                <td>0.6282</td>
                <td>0.8474</td>
                <td>0.1086</td>
              </tr>
              <tr>
                <td>Decision Tree (depth=4, balanced)</td>
                <td>0.6810</td>
                <td>0.9351</td>
                <td>0.5243</td>
                <td>0.8852</td>
                <td>0.6585</td>
                <td>0.8526</td>
                <td>0.0943</td>
              </tr>
              <tr className="strong">
                <td>XGBoost (unweighted, depth=3)</td>
                <td>0.9691</td>
                <td>0.9920</td>
                <td>0.9808</td>
                <td>0.8361</td>
                <td>0.9027</td>
                <td>0.9711</td>
                <td>0.0247</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="note">
          At cutoff <code>0.50</code> on the test set, XGBoost made only <strong>4 false positives</strong> out of
          1,276 retained accounts (<code>TP=204</code>, <code>FP=4</code>, <code>FN=40</code>, <code>TN=1,272</code>),
          compared to 184 false positives for Logistic Regression and 196 for the Decision Tree.
        </p>

        <div className="chart-block">
          <p className="chart-caption">ROC and Precision-Recall curves (untouched test set)</p>
          <img className="chart-img" src="/figures/05_roc_and_pr_curves.png" alt="ROC and PR Curves" />
        </div>
      </section>

      {/* 9. Business decisions */}
      <section className="section" id="s9">
        <h2 className="section-title">
          <span className="step-num">9.</span>Turning this into business decisions
        </h2>
        <p className="body-text">
          Using a default <code>0.50</code> cutoff treats a missed churner and a wasted offer as equally costly, which
          is rarely true in credit card retention. Under illustrative assumptions — saving a churner is worth{' '}
          <code>$200</code>, sending an offer costs <code>$20</code>, and <code>40%</code> of flagged churners stay —
          each true catch nets <code>+$60</code> while each false alarm loses <code>$20</code> (a 3-to-1 ratio).
          Searching cutoffs strictly on validation data picked <strong><code>t* = 0.21</code></strong> (validation net
          gain <code>$13,100.00</code>), which lifted untouched test recall from <strong>83.61% to 91.39%</strong>{' '}
          (223 of 244 churners caught) while contacting only <strong>17.50%</strong> of the portfolio at{' '}
          <strong>83.83%</strong> precision. That moved simulated test net gain from <code>$12,160.00</code> to{' '}
          <code>$12,520.00</code> (<code>+$360.00</code>), while sensitivity checks showed weaker offers (
          <code>r = 0.25</code>) raise the cutoff to <code>0.35</code> and stronger offers (<code>r = 0.60</code>)
          lower it to <code>0.16</code>. Finally, pairing each flagged account with SHAP explanations lets the
          retention team send the right action — such as a spend-back bonus for falling swipes, or a support recovery
          call for frequent contacts — instead of generic discounts.
        </p>

        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Test policy (V=$200, C=$20, r=0.40)</th>
                <th>Cutoff</th>
                <th>Flagged</th>
                <th>% Base</th>
                <th>TP</th>
                <th>FP</th>
                <th>FN</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>Net gain</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Default cutoff</td>
                <td>0.50</td>
                <td>208</td>
                <td>13.68%</td>
                <td>204</td>
                <td>4</td>
                <td>40</td>
                <td>0.9808</td>
                <td>0.8361</td>
                <td>$12,160.00</td>
              </tr>
              <tr className="strong">
                <td>Validation-optimal (t*)</td>
                <td>0.21</td>
                <td>266</td>
                <td>17.50%</td>
                <td>223</td>
                <td>43</td>
                <td>21</td>
                <td>0.8383</td>
                <td>0.9139</td>
                <td>$12,520.00</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="chart-block">
          <p className="chart-caption">Net gain and Precision/Recall across cutoffs (validation set)</p>
          <img className="chart-img" src="/figures/06_threshold_net_gain.png" alt="Threshold net gain" />
        </div>
        <div className="chart-block">
          <p className="chart-caption">Global SHAP drivers (red = higher churn risk, blue = lower risk)</p>
          <img className="chart-img narrow" src="/figures/07_shap_beeswarm.png" alt="SHAP beeswarm" />
        </div>
      </section>
    </main>
  );
}
