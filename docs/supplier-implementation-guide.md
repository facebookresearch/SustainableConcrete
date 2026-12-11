# Implementing BOxCrete: A guide for concrete suppliers

[Printable PDF](supplier-implementation-guide.pdf)

Start with data. Use AI to choose better trials. Let measured concrete performance decide what you supply.

## 1. Start with an approved agent and the public example

Choose an approved agent that can read files, edit a working copy, and run Python. [Meta Muse Code](https://dev.meta.ai/docs/muse-code) is one option; any approved tool with those capabilities works. Attach this guide or put it in the workspace and ask the agent to read it. Run a public example before granting read-only access to a small folder of supplier records. A locally running model does not mean the agent processes your files locally. Use approved data handling and keep credentials out of prompts and code.

From a fresh checkout with Python 3.11 or later, create and activate a virtual environment (`source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell). Then install the package and verify that the bundled public model reproduces its reference predictions without retraining:

```sh
python -m venv .venv
# Activate .venv before running the next commands.
python -m pip install -e .
python -m unittest test.test_pretrained_loader_fidelity -v
```

Record the repository revision, dependency versions, and actual outputs. For a walkthrough that refits the model and plots strength curves, install the notebook extras with `python -m pip install -e ".[notebooks]"` and open the [strength-curve demo](../notebooks/strength_curve_prediction_demo.ipynb). Refitting takes longer than the bundled-model check. For trial selection, see the [prediction and optimization tutorial](../notebooks/prediction_and_optimization_tutorial.ipynb).

The [open dataset](../data/boxcrete_data.csv) includes U.S. university lab trials using Type IL cement and fly ash or slag blends, with ASTM C39 tests on 4 × 8 in. concrete cylinders at 1, 3, 5, 14 and 28 days and mortar cubes tested separately. The [study](https://arxiv.org/abs/2603.21525) reports curing at 98% relative humidity after demolding and the day-one test. Use these data to learn the software, not as evidence of accuracy at your plant. Develop diverse local data: many repeats can cover a narrow range, and even a wide range will not isolate air effects if air, water and binder always change together.

**Prompts 01–03:** setup, reference-data relevance, and trial diversity.

## 2. Extract, audit, and map local data

Start with a few representative PDFs, spreadsheets, or trial reports. Keep the originals read-only. Ask the agent to make a spreadsheet for QC approval before using the records to fit a model.

| Tab | One row per | Include |
| --- | --- | --- |
| Batches | Physical trial batch | Report and page/sheet, date, mix and ticket IDs, plant, supplier and client kept distinct, lab/production flag, curing and fresh properties |
| Ingredients | Ingredient per batch | Material/source/lot, quantity and original unit and basis, normalized value |
| Tests | Specimen or labeled summary | Batch/test ID, age, method, specimen size, curing, strength and unit; keep every cylinder break separate from reported averages |
| Exceptions | Issue for QC review | Source locator, ambiguity or missing field, proposed interpretation and decision |

Spot-check the extract against the originals: lb/yd³ vs. kg/m³, water in gallons, admixture per cwt vs. per yd³, saturated surface-dry (SSD) vs. dry aggregate, and 4 × 8 vs. 6 × 12 in. cylinders. Keep mid- and high-range reducers distinct. Check unclear scans manually; never guess missing values.

**a. Audit quality.** Count recipes, independent batches and tests separately. Check units, yield, and conflicting or missing fields. Normalize a working copy and use provenance to confirm repeated filings or rounded near-matches. Keep one canonical model observation with links to source copies; retain genuine repeat batches and specimens. Do not count averages and their underlying tests as independent evidence. Quarantine ambiguous matches; do not merge records based on equal strengths or proportions alone.

**b. Map diversity.** Plot water-to-binder ratio (w/b), total binder and supplementary cementitious material (SCM) fraction. Break coverage down by plant, material source, air regime, curing and age. Use matched trials to fill gaps and probe practical performance limits. Retain unsuccessful trials.

After QC sign-off, produce a model-ready CSV, field map and exceptions log for the installed revision. Reconcile one batch end to end before fitting. Check the [default input schema](../boxcrete/utils.py) and [unit-conversion notes](../README.md#mix-designs-in-imperial-units). Default composition inputs use kg/m³, temperature °C, and time days; separately check strength, aggregation and global warming potential (GWP) units.

**Prompts 04–07:** extraction and approval, audit/export, de-duplication, and coverage.

## 3. Validate on local holdouts

**c. Compare fairly.** Where feasible, compare reference-only, local-only and combined models on identical local holdouts. Keep related observations and recipes together for unseen-recipe tests, prevent copies from crossing splits, and fit preprocessing on training data only. Repeat grouped development splits when data support it; reserve an untouched final test. Define subgroups from inputs, not the strength you are trying to predict.

**d. Test the next improvement.** Change one feature at a time on the same development splits. Report error, signed bias, prediction-interval coverage and width, and independent counts by age and subgroup. Freeze predictions before prospective tests; use independent repeat batches where useful. Judge the results against the operating decision and strength margin, not a universal accuracy target.

One independent lab's anonymized experience, reproduced as reported with permission. **This is context, not a performance target or a promise.**

| Check (our pooled multi-supplier model, grouped hold-outs) | Result |
| --- | --- |
| Data used | ~3,100 strength results / ~900 recipes, lab trial batches, several ready-mix suppliers, 3 to 56 days |
| Mean absolute miss, ordinary mixes, 7 / 28 days | about 380 / 400–440 psi |
| Predictions within ±10% of the measured average, 7 / 28 days | 87% / 89% |
| Coverage of the 95% band / typical band width | 92–95% / about ±900 psi (ordinary); ±2,250–2,400 psi (high strength) |
| Block leave-one-out RMSE | 601 psi over 962 blocks |
| Known weak spots | Mixes ≥ 14,000 psi under-predicted by ~1,200 psi; unseen-supplier 56-day bias −660 to −920 psi; silica fume efficiency at equal w/b missed by ~1,000 psi |

The high-strength diagnostic selects on measured strength; it is not a prospective bias estimate. Keep block and recipe counts distinct. If a subgroup is sparse or biased, narrow the scope or gather more data.

**Prompts 08–09:** compare fits and test an added feature.

## 4. Pool plants, add inputs, and declare the strength screen

**Pool only if it helps.** Build material and company alias maps; use mill certificates where available. Preserve distinct mills, plants, suppliers and ingredient sources. Begin with lab trials and tag production QC cylinders separately with curing, water additions and air conditions; validate by regime before assuming comparable noise. Compare local-only and pooled fits on target-plant holdouts. To test transfer, hold out a whole plant and check for overlapping recipe families and copied records.

**Add inputs deliberately.** Default binder inputs are cement, fly ash and slag. Silica fume, metakaolin, fibers, pigments and corrosion inhibitors are not separate defaults. Extend the model or exclude mixes that depend on unsupported ingredients. For air entrainment (AE), record status, target and measured air, and admixture product and dose. Use proposal-time inputs for proposals, never replace unknown air with zero, and consider matched AE/non-AE trials. Update affected binder ratios, paste features and validation grouping when adding inputs.

**State the strength rule in each proposal.** Use the QC-approved required average strength for proportioning, *f′cr*, when applicable; distinguish it from specified strength, *f′c*. State the age and any separate early-age gates. A mean screen compares the predicted mean with the target. A one-sided 95% lower predictive bound is approximately **mean − 1.645 × predictive SD** when the predictive distribution is approximately normal and calibrated. The usual two-sided 95% multiplier, 1.96, answers a different question. Per-age floors are not a joint guarantee. Neither rule qualifies a mix.

**Prompts 10–12:** plant pooling, AE, and strength screens.

## 5. Propose, test, and learn

Choose one application, one incumbent, and one QC owner. Bayesian optimization uses predictions and uncertainty to select promising or informative trials. State what each trial is meant to teach, check ingredient availability and batch precision, and pass physical trial plans through normal QC review.

Check grading, sand fineness modulus, air, maximum w/cm, SCM caps, yield, and applicable shrinkage, durability, placement and finishing requirements. Slump alone does not establish pumpability. Compare GWP on a consistent basis and name the product EPDs or regional factors used. Use your own prices for cost.

Track rounds (R1, R2, R3): material sources, frozen forecast, measured result, limiting constraint and change made. Retest when the required qualification evidence is no longer current. Label untested recipes and cite the BOxCrete revision in prediction documents. **Predictions are not break data and do not belong in submittal test-result tables.**

**Fictional example.** With a project-set 5,000 psi proportioning target, a candidate at 5,400 psi predicted mean and 300 psi predictive SD passes the mean screen but has a one-sided 95% floor of about 4,907 psi. QC tests it to learn; it measures 4,850 psi. Record that outcome and use it to plan a less aggressive change and an incumbent control in R2.

- **Producer:** Generate diverse trial data to quantify practical performance limits. Involve placement and finishing crews early.
- **Software platform:** Link drafts to existing mix IDs, keep the integration read-only first, and preview and approve any write to the system of record.
- **Independent lab:** Validate locally and use prediction–test disagreements to choose the next experiment.

**Prompts 13–17:** run trials, learn from results, and apply each adopter's contribution.

## Appendix A: Checks for custom fits

- **Schema and grouping:** Check column indices, raw dimension count, units and bounds; keep `Time` last where required. Verify the composition columns used by block leave-one-out (some helpers default to nine leading dimensions). Test groups explicitly after adding features.
- **Training objective and runtime:** Record whether the fit uses marginal log likelihood alone or combines it with block leave-one-out. Do not assume saved models and training helpers use the same objective. Time a serial fit before budgeting repeated splits and avoid thread oversubscription.
- **Ages:** Do not extrapolate beyond the validated age range. Moving from a 28-day model to 56-day use requires late-age tests and a new fit and validation. Check late-age bias by SCM blend.
- **Scale and save:** Check whether the prediction is already in strength units. If standardized, multiply the mean by training SD and add the training mean; multiply predictive SD by training SD only. For forecasts of future measurements, verify appropriate observation noise. Save the state dict with schema, transforms, training data/configuration and revision; check prediction parity after reload.

**Glossary:** A *holdout* is data reserved from fitting; *leakage* is information available during evaluation but unavailable when predicting; *preprocessing* turns records into inputs; *block-LOO* holds out one whole group at a time; a *prediction interval* is a range for a future observation and *coverage* is how often observations fall inside; *categorical inputs* are labels such as mill IDs, while *continuous inputs* are amounts such as air percentage.

## Appendix B: Copy-ready agent prompts

Include these rules with every prompt: **Preserve original records and result tables. Do not invent data. Label predictions separately. Use only approved tools and data flows. Do not change production records or authorize concrete use.**

### 01. Start with an approved agent

> Read this guide first. In a separate workspace, download the public SustainableConcrete repository, record its revision, create an isolated environment, install using the README and run a reference example. Show commands, output and anything that failed. Use no proprietary files yet.

### 02. Assess reference-data relevance

> Compare the open data with my approved material and test records: ingredients, proportions, specimens, curing and ages. Show overlaps, differences and unknowns. Recommend what to evaluate locally; do not claim transfer from similarity alone.

### 03. Design diverse local trials

> Map our practical material and batching envelope. Propose a budgeted set of trials that varies important factors, fills key gaps and tests near performance limits. Include matched comparisons, controls and independent batches where useful. Explain what each trial teaches QC.

### 04. Extract reports and get spreadsheet approval

> Read this guide and a small sample from my approved, read-only mix-data folder. Draft Batches, Ingredients, Tests and Exceptions tabs with report/page links, original values and units, distinct plant/client/supplier fields and individual breaks. Show a source spot-check. Wait for QC approval before creating model inputs or fitting.

### 05. Audit and export

> Audit the approved workbook for missing or conflicting fields, units, material identity, water corrections, yield and independent counts. Prepare a repeatable adapter and model-ready CSV for the pinned version. Reconcile one batch back to source and report all exclusions and unresolved fields.

### 06. De-duplicate and check leakage

> Follow the de-duplication steps in section 2 and the grouping checks in Appendix A. Identify copied observations using traceable source evidence, not recipe or strength alone. Retain real replicate batches and specimens. Link canonical observations to source copies, flag conflicts for QC and verify no prohibited overlap across validation splits.

### 07. Visualize coverage

> Plot binder, w/b and SCM fraction and show coverage by plant, source, air regime and age. Identify sparse regions and variables that move together. Rank the gaps that matter to the pilot and suggest a matched test.

### 08. Compare models on local holdouts

> Compare reference-only, local-only and combined fits where feasible on the same grouped development splits. Fit preprocessing on training data only. Repeat splits if supported, reserve a final test and define subgroups from inputs. Report age-specific error, bias, interval coverage/width and counts.

### 09. Test a proposed feature

> Change one feature at a time on identical development splits. Compare gains and regressions by age and subgroup. If existing data cannot isolate the effect, propose matched trials, then freeze predictions before batching.

### 10. Evaluate pooling between plants

> Harmonize records and verify material aliases. Keep plant and material-source identities separate and lab/field records tagged. Compare local and pooled fits on target-plant holdouts; separately test unseen-plant transfer with whole-plant holdouts and recipe leakage checks.

### 11. Extend air-entrainment inputs

> Map AE status, target/measured air, product and dose; keep unknowns explicit. Separate proposal-time from measured inputs. In an isolated copy, wire and test the schema and grouping per Appendix A. Compare against the unchanged baseline and propose matched pairs if the effect is confounded.

### 12. Specify the candidate-screening rule

> Use only QC-approved strength targets and ages. Show candidates under the chosen mean or one-sided lower-bound screen, including predictive SD and interval assumptions. State the required proportioning target separately from specified strength. Flag unsupported conditions and never describe a screened mix as qualified.

### 13. Choose the next trials

> Use the validated model and approved constraints to suggest a small trial set. Explain why each candidate is promising or informative. Check available ingredients, yield, grading, physical gates and batchable quantities. Show GWP factors and cost basis, and freeze predictions for QC review.

### 14. Learn from a round

> Compare recorded predictions with measured results. Check actual water, air, materials and curing before changing the model. Keep the original break tables intact and add only measured observations to the fit. Update the round ledger and propose the next test.

### 15. Producer: quantify limits

> Design diverse trials near the performance limits of our available materials while staying inside approved trial bounds. Preserve unsuccessful outcomes. Flag unsupported regions and plan the additional placement/finishing evidence needed.

### 16. Platform: integrate without bypassing QC

> Design read-only integration linking model versions and proposals to existing mix IDs. Keep customer records separate. Draft preview, approval and rollback for any future write to the mix database. Keep API keys in an approved secret store or environment variable, not in prompts or code.

### 17. Laboratory: investigate disagreement

> Analyze where local predictions disagree with measured breaks by age and predictor-defined group. Check leakage, missing inputs, curing and observation-noise assumptions. Show paired evidence and recommend the most informative next experiment.

### 18. Verify a custom fit

> Check feature indices, raw count, bounds, time position, block grouping and actual fit objective before training. Confirm prediction units and save/reload parity. Benchmark one fit, estimate the repeated-fit budget and refuse unsupported age requests until real late-age data has been fitted and validated.
