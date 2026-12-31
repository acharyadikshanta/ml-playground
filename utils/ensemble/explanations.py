"""Educational content for every ensemble technique and key concept.

Content is kept separate from algorithms and plotting so pages can render a
complete "what / why / how / math / strengths / limits / when / parameters"
explanation for the selected technique.  The text is intentionally
self-contained and uses the same notation as the interactive visualisations.
"""

from __future__ import annotations


def _e(title, what, why, how, math, advantages, disadvantages, use_cases, hyper, when_use, when_avoid, compare):
    return {
        "title": title,
        "what": what.strip(),
        "why": why.strip(),
        "how": how.strip(),
        "math": math.strip(),
        "advantages": advantages,
        "disadvantages": disadvantages,
        "use_cases": use_cases,
        "hyperparameters": hyper,
        "when_use": when_use.strip(),
        "when_avoid": when_avoid.strip(),
        "comparison": compare.strip(),
    }


EXPLANATIONS: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Voting & Averaging
# ---------------------------------------------------------------------------

EXPLANATIONS["hard_voting"] = _e(
    "Hard Voting (Majority Vote)",
    "Hard voting combines several trained classifiers by letting each one cast a single vote for a class. "
    "The class with the most votes wins. It is also called **majority voting** (or **max voting** when the "
    "winner is simply the class with the largest vote count).",
    "Different models make different errors. When their errors are not perfectly correlated, asking several "
    "models and taking the majority usually lowers variance compared with trusting a single model. It needs no "
    "extra meta-model, so it is the simplest ensemble.",
    "1. Choose at least two classifiers (for example logistic regression, a decision tree and KNN).\n"
    "2. Train each classifier on the same training split.\n"
    "3. For a new observation, each classifier predicts a class label.\n"
    "4. Count the votes for every class and return the class with the largest count.",
    r"For $K$ classes, $M$ classifiers and predictions $\hat y_m(x)$: "
    r"$$\hat y(x)=\arg\max_{k\in\{1,\dots,K\}}\sum_{m=1}^{M}\mathbb{1}\!\left[\hat y_m(x)=k\right].$$"
    r"With two classes this is the ordinary majority vote. Ties are resolved by scikit-learn as the first class "
    r"in the label order; prefer an odd number of classifiers to avoid ties.",
    ["Simple, fast to understand and needs no probability calibration.",
     "Can combine very different model families.",
     "Robust to one badly behaving model when several good models agree."],
    ["Throws away confidence information: a barely-correct and a very-certain model get equal votes.",
     "If most base models are similar and wrong together, voting does not help.",
     "Ties are possible with an even number of classifiers."],
    ["Quick baseline ensembles", "Combining heterogeneous classifiers", "When probabilities are unavailable or unreliable"],
    [("Number of base learners", "At least 2; an odd number avoids ties in binary problems."),
     ("Choice of base learners", "Diverse model families make disagreements more useful.")],
    "Use hard voting when models expose labels but not trustworthy probabilities, or as a transparent baseline "
    "before trying soft voting or stacking.",
    "Avoid it when base models are highly correlated or when the cost of a wrong confident prediction matters "
    "more than average accuracy; weighted/soft voting may then be better.",
    "**Hard vs soft voting:** hard voting counts labels; soft voting averages predicted probabilities and keeps "
    "confidence. **Hard vs stacking:** stacking learns how much to trust each base model from out-of-fold data, "
    "whereas hard voting weights every model equally.",
)

EXPLANATIONS["max_voting"] = _e(
    "Max Voting",
    "Max voting is another name for plurality/majority voting: each base classifier votes for one class and the "
    "class with the maximum number of votes wins. In this playground it uses the same explicit hard-vote rule as "
    "majority voting, shown separately so the terminology is clear.",
    "It provides a transparent, equal-weight combination rule. Seeing the vote counts per class is often the "
    "easiest way to explain why an ensemble can outperform its members.",
    "Train each base classifier; for every new row collect its predicted label from every classifier; count "
    "the labels and take the class with the highest count.",
    r"$$\hat y(x)=\arg\max_k \sum_{m=1}^{M}\mathbb{1}[\hat y_m(x)=k].$$ "
    r"For binary problems, if $M$ is odd the winning class needs at least $(M+1)/2$ votes.",
    ["No training of a second-level model required.", "Every vote is equally transparent.", "Works with any classifier."],
    ["Ignores probability margins.", "Duplicate/correlated models can dominate the vote.", "Ties must be broken explicitly."],
    ["Teaching majority voting", "Fast ensemble baseline", "Combining independently developed classifiers"],
    [("Base learners", "Two or more classifiers; more models generally smooth variance further."),
     ("Weights", "Not used here; choose weighted voting for unequal influence.")],
    "Use as a baseline or when labels alone are available from every model.",
    "Avoid when models differ greatly in reliability or when calibrated confidence matters.",
    "**Max voting vs soft voting:** max voting uses only the winning label per model; soft voting uses the whole "
    "probability vector. **Max voting vs weighted voting:** all votes are equal in max voting.",
)

EXPLANATIONS["soft_voting"] = _e(
    "Soft Voting",
    "Soft voting averages the predicted class-probability vectors of several classifiers. The class with the "
    "highest average probability is returned. It uses confidence, not just labels.",
    "A classifier that is 95% sure about class A should count differently from one that is 51% sure. Averaging "
    "probabilities preserves that information and usually gives smoother, better-calibrated ensemble scores "
    "than hard voting.",
    "1. Train each base classifier on the same training split.\n"
    "2. For a new row, obtain the probability vector $\\hat p_m(x)$ from every classifier.\n"
    "3. Average the vectors component-wise.\n"
    "4. Return the class with the largest average probability.",
    r"$$\hat p_k(x)=\frac{1}{M}\sum_{m=1}^{M}\hat p_{m,k}(x),\qquad "
    r"\hat y(x)=\arg\max_k \hat p_k(x).$$"
    r"Every base classifier must implement `predict_proba` (or provide equivalent probabilities).",
    ["Uses confidence and usually beats hard voting on well-calibrated models.",
     "Produces a probability vector for ranking and ROC/PR analysis.",
     "Still simple and requires no meta-training."],
    ["Uncalibrated probabilities (for example overconfident trees) can dominate the average.",
     "Needs probability-capable base learners.",
     "Correlated errors still remain correlated."],
    ["Ensembles of logistic regression, trees, KNN and naive Bayes",
     "When calibrated class probabilities are available",
     "Baseline before weighted voting"],
    [("Base learners", "Prefer probability-capable, diverse classifiers."),
     ("Weights", "Optional; soft voting uses equal weights unless weighted voting is selected.")],
    "Use soft voting when every base model gives meaningful probabilities and models are of similar quality.",
    "Avoid when a base model's probabilities are badly calibrated relative to the others (e.g. raw SVM margins) "
    "or when a model outputs hard labels only.",
    "**Soft vs hard voting:** soft voting averages probabilities, hard voting counts labels. "
    "**Soft vs averaging:** averaging is the same idea for regression outputs. **Soft vs stacking:** stacking "
    "*learns* the combination weights instead of fixing them to 1/M.",
)

EXPLANATIONS["weighted_voting"] = _e(
    "Weighted Voting",
    "Weighted voting is soft voting in which each base classifier receives a user-defined weight. More reliable "
    "models get larger weights; a model with weight 0 is effectively ignored.",
    "Not every base model is equally good. Weighted voting lets domain knowledge or validation performance "
    "increase the influence of stronger models without training a meta-model.",
    "1. Train the base classifiers.\n2. Choose non-negative weights $w_m$ (at least one positive).\n"
    "3. Compute the weighted average of class probabilities.\n4. Return the class with the maximum weighted score.",
    r"$$\hat p_k(x)=\frac{\sum_{m=1}^{M} w_m\,\hat p_{m,k}(x)}{\sum_{m=1}^{M} w_m}, \qquad "
    r"\hat y(x)=\arg\max_k \hat p_k(x).$$"
    r"Normalising by $\sum_m w_m$ keeps the scores on a probability scale. Weights only change relative influence.",
    ["Lets stronger models count more.", "Still transparent and fast.", "Weights can encode cost or trust."],
    ["Weights are user-set and can overfit a small validation set if tuned aggressively.",
     "Poorly scaled probabilities can still mislead.", "Requires probability-capable base learners."],
    ["Combining pretrained models with known reliability", "Teaching the effect of model weights",
     "Small ensembles where equal voting is too naive"],
    [("Base learners", "At least two probability-capable classifiers."),
     ("Weights", "Non-negative numbers, one per base learner; relative size is what matters.")],
    "Use when validation evidence or domain expertise says some base models are clearly stronger.",
    "Avoid if you have no principled way to choose weights or if base probabilities are uncalibrated; stacking "
    "learns weights honestly from out-of-fold predictions instead.",
    "**Weighted vs soft voting:** equal weights are a special case. **Weighted voting vs stacking:** fixed weights "
    "are manual, stacking weights are learned; stacking can also learn non-linear combinations.",
)

EXPLANATIONS["averaging"] = _e(
    "Averaging (Voting Regressor)",
    "Averaging trains several regressors and predicts the arithmetic mean of their numeric outputs. It is the "
    "regression counterpart of soft voting and is implemented with scikit-learn's VotingRegressor using equal weights.",
    "Individual regressors have different biases and variances. Averaging independent prediction errors reduces "
    "the variance of the combined prediction without needing a second-stage model.",
    "1. Train at least two regressors on the same training data.\n2. For a new row compute each prediction.\n"
    "3. Return their arithmetic mean.",
    r"$$\hat y(x)=\frac{1}{M}\sum_{m=1}^{M}\hat f_m(x).$$ If errors are uncorrelated with variance $\sigma^2$, "
    r"the average has variance $\sigma^2/M$; correlated errors limit the gain.",
    ["Reduces variance and is very easy to interpret.", "No extra meta-model to train.", "Works with any regressors."],
    ["Cannot correct systematic bias shared by all base models.",
     "A single bad outlier model can distort the mean.", "Assumes base models have comparable output scales."],
    ["Combining linear, tree and KNN regressors", "Baseline for regression ensembles", "Noisy regression targets"],
    [("Base learners", "Diverse regressors, at least two."), ("Weights", "Not used; use weighted averaging for unequal influence.")],
    "Use as a strong, simple regression baseline when base models are individually reasonable.",
    "Avoid if one model is clearly much better than the others or if predictions need to follow a learned "
    "combination rule.",
    "**Averaging vs stacking (regression):** averaging gives every regressor equal say; stacking trains a "
    "meta-regressor on out-of-fold predictions. **Averaging vs boosting:** averaging fits models in parallel, "
    "boosting fits them sequentially to residuals.",
)

EXPLANATIONS["weighted_averaging"] = _e(
    "Weighted Averaging",
    "Weighted averaging forms a weighted mean of base-regressor predictions. Each model's influence is set by "
    "a non-negative weight (implemented with VotingRegressor(weights=...)).",
    "Different regressors have different error levels. Giving better models larger weights can improve on a plain "
    "mean, particularly when a weak learner would otherwise pull predictions away from the truth.",
    "1. Train the base regressors.\n2. Choose weights $w_m \\ge 0$.\n3. Predict with each regressor.\n"
    "4. Return the weighted mean.",
    r"$$\hat y(x)=\frac{\sum_{m=1}^{M} w_m \hat f_m(x)}{\sum_{m=1}^{M} w_m}.$$ "
    r"For two unbiased models, the variance-minimising weight is proportional to $1/\sigma_m^2$ if their errors are independent.",
    ["Can down-weight weak or unstable regressors.", "Simple to explain and fast.", "Weights can reflect validation performance."],
    ["Tuned weights can overfit a small validation set.", "Still a fixed linear combination; cannot learn interactions.",
     "Sensitive to a single very large-weight poor model."],
    ["Combining regressors of unequal quality", "Ensemble of a strong linear model and weaker non-linear models"],
    [("Base learners", "At least two regressors."), ("Weights", "One non-negative weight per regressor; only relative values matter.")],
    "Use when you have reliable evidence that one or two regressors are better and want to keep the combination simple.",
    "Avoid arbitrary weight tuning on the test set; use cross-validation or choose stacking to learn weights.",
    "**Weighted averaging vs stacking:** both combine regressors linearly in the simplest case, but stacking learns "
    "the coefficients from out-of-fold predictions and often includes an intercept.",
)

# ---------------------------------------------------------------------------
# Bagging & Forests
# ---------------------------------------------------------------------------

_BAG_MATH = r"""
For $B$ base models trained on samples $D_b$:
$$\hat f_{\text{bag}}(x)=\frac{1}{B}\sum_{b=1}^{B}\hat f_b(x).$$
If each model has variance $\sigma^2$ and pairwise correlation $\rho$, the variance of the average is
$$\operatorname{Var}\!\left(\frac1B\sum_{b=1}^{B}\hat f_b\right)
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.$$
Adding models removes the $(1-\rho)\sigma^2/B$ term; lowering the correlation $\rho$ (via different samples or
features) lowers the remaining floor.
"""

_BAG_COMPARE = """
**Bagging vs boosting:** bagging trains models independently on random samples and averages them (mostly
variance reduction); boosting trains models sequentially, each focusing on the previous ensemble's errors
(mostly bias reduction, with variance control from shrinkage). **Bagging vs pasting:** bagging samples rows
*with* replacement; pasting samples *without* replacement. **Bagging vs Random Forest:** Random Forest adds
random feature selection at every split, which decorrelates trees further and usually lowers $\rho$.
"""

EXPLANATIONS["bagging"] = _e(
    "Bagging (Bootstrap Aggregating)",
    "Bagging trains many copies of one base estimator, each on a bootstrap sample drawn with replacement from "
    "the training set, and aggregates their predictions by voting (classification) or averaging (regression).",
    "Unstable learners such as deep decision trees change drastically when the training data change slightly. "
    "Averaging many slightly different trees cancels much of that variance while keeping low bias.",
    "1. For $b=1,\\dots,B$, draw $N$ rows with replacement (a bootstrap sample).\n"
    "2. Fit a base estimator on that sample.\n"
    "3. For prediction, let every estimator vote (classification) or average (regression).\n"
    "4. Optional: estimate generalisation for free using out-of-bag rows.",
    _BAG_MATH + r"""
Each bootstrap sample contains about $1-(1-1/N)^N\approx 63.2\%$ of distinct rows; the remaining $\approx36.8\%$
are out-of-bag for that estimator.
""",
    ["Strong variance reduction for unstable base learners.", "Embarrassingly parallel: trees are independent.",
     "Provides an out-of-bag estimate without a separate validation set.", "Works for classification and regression."],
    ["Little gain for stable models such as linear/logistic regression.", "More trees mean more memory and inference time.",
     "Loses interpretability relative to a single tree.", "Correlated trees limit the variance reduction."],
    ["Noisy, high-variance data", "Deep trees and other unstable learners", "When an OOB estimate is useful"],
    [("n_estimators", "Number of bootstrap models; more reduces variance with diminishing returns."),
     ("max_samples", "Fraction/absolute number of rows per sample; smaller samples add diversity but increase bias."),
     ("base_learner / max_depth", "Trees are the classic choice; deeper trees have lower bias and higher variance."),
     ("bootstrap", "On = bagging (with replacement); off = pasting (without replacement)."),
     ("oob", "Compute out-of-bag score using estimators that did not see each row.")],
    "Use when your base learner is unstable (deep trees, neural nets) and you have enough data to sample.",
    "Avoid as a first choice for stable linear models or when a single interpretable model is required.",
    _BAG_COMPARE,
)

EXPLANATIONS["pasting"] = _e(
    "Pasting",
    "Pasting trains base estimators on random subsets drawn **without replacement** from the training set, then "
    "aggregates their predictions. It is bagging's sampling-without-replacement sibling.",
    "When the dataset is small, bootstrap duplicates waste information and make models look more similar. Pasting "
    "keeps subsets distinct, giving diversity while controlling sample size.",
    "1. Decide subset size $m<N$.\n2. For each estimator draw $m$ distinct rows without replacement.\n"
    "3. Fit the base estimator on each subset.\n4. Aggregate votes or averages at prediction time.",
    _BAG_MATH + r"""
In pasting $\Pr(\text{row }i\in D_b)=m/N$ exactly, and no row appears twice in a subset. With $m=N$ every
estimator sees the full data, so the ensemble collapses to a single model (no diversity).
""",
    ["More diverse subsets than bootstrap when data are limited.", "No duplicate rows inside a subset.",
     "Same easy aggregation and parallel training as bagging."],
    ["Each estimator sees fewer data than in bagging, which can raise bias.", "Smaller subsets can hurt strong learners that need lots of data.",
     "No built-in OOB score (without replacement breaks the OOB argument)."],
    ["Small-to-medium tabular datasets", "Bagging variants where duplicate-heavy samples are undesirable"],
    [("n_estimators", "Number of subset models."), ("max_samples", "Fraction of distinct rows per estimator (< 1 gives diversity)."),
     ("max_features", "Fraction of features per estimator (1.0 keeps all)."), ("base learner", "Usually a decision tree.")],
    "Use when you want bagging-style variance reduction without duplicated rows, especially on smaller datasets.",
    "Avoid with very small subsets of very small data; each model may be too weak (high bias).",
    "**Pasting vs bagging:** only the sampling rule differs (without vs with replacement). **Pasting vs random "
    "subspaces:** pasting samples rows; random subspaces sample columns.",
)

EXPLANATIONS["random_subspaces"] = _e(
    "Random Subspaces",
    "Random Subspaces gives every base estimator **all training rows** but only a random subset of features. "
    "Base models are trained independently and their predictions are voted or averaged.",
    "High-dimensional data often contain redundant or noisy features. Different feature subsets make models "
    "genuinely different and reduce correlation between their errors, which is exactly what the variance formula rewards.",
    "1. For each estimator, randomly sample $d' < d$ features (without replacement by default).\n"
    "2. Train the base estimator on all rows using only those features.\n"
    "3. At prediction time pass each estimator its own feature subset.\n4. Aggregate the outputs.",
    _BAG_MATH + r"""
Here the diversity comes from different feature subsets rather than rows: $\rho$ falls because estimators
look at different coordinates. If a feature is highly predictive it appears in fewer trees, so individual
trees may be weaker, but their errors are less correlated.
""",
    ["Effective when there are many features or correlated/redundant features.", "Every model sees all rows, which helps on small datasets.",
     "Feature-subset inspection is very transparent.", "Works for classification and regression."],
    ["Discards information in each member, increasing individual bias.", "Can be unstable when only a few features are informative.",
     "No free OOB estimate."],
    ["High-dimensional tabular data", "Feature-randomised ensembles", "Small row counts with many columns"],
    [("n_estimators", "Number of feature-subset models."), ("max_features", "Fraction of features per estimator (lower = more diversity, more bias)."),
     ("base learner", "Decision trees or other nonlinear models."), ("max_depth", "Controls base-model complexity.")],
    "Use when features are numerous or strongly correlated and you want diversity without discarding rows.",
    "Avoid when only a handful of features carry signal; subsets may omit them entirely and weaken every member.",
    "**Random subspaces vs bagging:** row sampling vs column sampling. **Random subspaces vs random patches:** "
    "patches sample both rows and columns.",
)

EXPLANATIONS["random_patches"] = _e(
    "Random Patches",
    "Random Patches combines bagging and random subspaces: every base estimator is trained on a bootstrap sample "
    "of rows **and** a random subset of features. This mirrors the original 'patches' idea.",
    "Row and feature randomness attack correlation from two directions at once. In high-dimensional or noisy "
    "problems this often produces more decorrelated members than either sampling scheme alone.",
    "1. For each estimator draw a bootstrap sample of rows (with replacement).\n"
    "2. Draw a random subset of features.\n3. Fit the base estimator on that row-and-feature patch.\n"
    "4. Aggregate predictions by voting or averaging.",
    _BAG_MATH + r"""
Each patch is $D_b \subset \mathbb{R}^{m\times d'}$ with $m\le N$ rows (with replacement) and $d'<d$ columns.
Both sources lower the correlation $\rho$, though each member sees less information and may have higher bias.
""",
    ["Strong decorrelation in high-dimensional data.", "Still parallel and easy to train.",
     "Feature and row randomness can be inspected separately."],
    ["Two sources of information loss can raise bias.", "More hyperparameters to tune (sample size and feature fraction).",
     "Can underperform plain bagging on small, low-dimensional data."],
    ["High-dimensional noisy data", "Text/image-like tabular features", "When bagging alone still leaves correlated trees"],
    [("n_estimators", "Number of patch models."), ("max_samples", "Bootstrap fraction of rows."),
     ("max_features", "Feature fraction per patch."), ("base learner / max_depth", "Base model and its complexity."),
     ("oob", "OOB score is available because rows are sampled with replacement.")],
    "Use when the data have many features and you observe that bagging or random subspaces alone still produce "
    "highly correlated members.",
    "Avoid on tiny datasets or when only a few features are relevant, since patches may drop them.",
    "**Random patches vs random forest:** patches choose one feature subset per tree, while a random forest "
    "chooses a fresh feature subset at every split. **Patches vs random subspaces:** patches also sample rows.",
)

EXPLANATIONS["random_forest"] = _e(
    "Random Forest",
    "A Random Forest is a bagged ensemble of decision trees with an extra twist: at every split only a random "
    "subset of features is considered. Predictions average class probabilities (classification) or tree outputs (regression).",
    "Single deep trees have low bias but very high variance. Bagging lowers variance, and random feature "
    "selection decorrelates the trees further, lowering the correlation term that bagging alone cannot remove.",
    "1. Draw a bootstrap sample for each tree.\n2. Grow the tree deeply; at each node evaluate only $m$ randomly "
    "chosen features and pick the best split among them.\n3. Leave trees unpruned (or lightly regularised).\n"
    "4. Aggregate by averaging probabilities (classification) or values (regression).\n"
    "5. Optionally compute OOB predictions from trees that did not see each row.",
    _BAG_MATH + r"""
At each split a random subset of $m$ of the $d$ features is evaluated. Typical classification default:
$m=\lfloor\sqrt d\rfloor$; regression default: $m=d$ (or $d/3$ as a common rule of thumb). Impurity decrease
$\Delta I = I(\text{parent})-\frac{n_L}{n}I(\text{left})-\frac{n_R}{n}I(\text{right})$.
""",
    ["Strong accuracy with little tuning.", "Handles nonlinearity and feature interactions.", "OOB score is a nearly free validation estimate.",
     "Feature importance and proximity/diversity diagnostics are available."],
    ["Less interpretable than one tree.", "High memory/inference cost for hundreds of deep trees.",
     "Biased toward features with many unique values in impurity importance.", "Extrapolates poorly outside the training range."],
    ["Tabular classification and regression", "Mixed-scale features (trees do not need scaling)",
     "Baseline strong model when interpretability is secondary"],
    [("n_estimators", "Number of trees; more reduces variance with diminishing returns."),
     ("max_depth / min_samples_leaf", "Regularise tree size; deeper trees have less bias, more variance."),
     ("max_features", "Features considered per split; sqrt is the classic classification default."),
     ("bootstrap / max_samples", "Row resampling; turning bootstrap off removes bagging randomness."),
     ("oob", "Out-of-bag score from trees that did not see a row.")],
    "Use as a go-to tabular model when you want strong accuracy quickly and can accept a larger model.",
    "Avoid when you need a small interpretable model, when inference latency is tight, or for extrapolation far "
    "outside the observed feature range.",
    "**Random Forest vs bagging:** RF adds per-split feature randomness. **Random Forest vs Extra Trees:** "
    "Extra Trees picks random thresholds and often skips bootstrap. **RF vs boosting:** RF is parallel and "
    "variance-focused; boosting is sequential and bias-focused.",
)

EXPLANATIONS["extra_trees"] = _e(
    "Extra Trees (Extremely Randomized Trees)",
    "Extra Trees is an ensemble of unpruned decision trees that adds randomness at two levels: each tree gets a "
    "random subset of features at every split **and** each candidate split uses a randomly chosen threshold "
    "rather than the exact best cut-point.",
    "Choosing thresholds at random further decorrelates the trees and makes training faster; the ensemble often "
    "has lower variance than a random forest, at the price of a little extra bias per tree.",
    "1. Optionally bootstrap rows (often disabled in Extra Trees).\n2. At each node select a random subset of $m$ features.\n"
    "3. For each selected feature choose a random threshold between its min and max in the node, and keep the best of these random splits.\n"
    "4. Grow the tree fully and aggregate predictions over all trees.",
    _BAG_MATH + r"""
For a candidate feature $j$ in a node, a random cut-point $c\sim\mathcal{U}(\min x_{\cdot j},\max x_{\cdot j})$
is drawn instead of solving $\arg\min_c$ exactly. This increases individual-tree bias but reduces $\rho$ and
training cost. Averaging many such trees restores low bias.
""",
    ["Very fast training and prediction.", "Lower correlation between trees than a random forest.",
     "Strong on noisy, high-dimensional data.", "Often similar or better accuracy with less tuning."],
    ["May underfit very smooth or low-noise problems where exact splits matter.", "Trees can be even harder to interpret.",
     "On small datasets the extra randomness can raise bias."],
    ["High-dimensional noisy data", "Fast baseline alongside Random Forest", "When training time matters"],
    [("n_estimators", "Number of trees."), ("max_features", "Features considered at each split; smaller means more randomness."),
     ("bootstrap", "Usually off; turn on for OOB estimates and extra diversity."),
     ("max_depth / min_samples_leaf", "Regularisation of individual trees."),
     ("oob", "Only available when bootstrap is enabled.")],
    "Use when you want a random-forest-quality model with faster training or when plain RF overfits noisy data.",
    "Avoid if your problem needs precise threshold placement or very shallow interpretable trees.",
    "**Extra Trees vs Random Forest:** RF optimises the threshold per candidate feature; Extra Trees randomises it. "
    "RF usually has lower bias, Extra Trees lower variance and training time.",
)

# ---------------------------------------------------------------------------
# Boosting
# ---------------------------------------------------------------------------

_GB_MATH = r"""
An additive model after $K$ rounds:
$$\hat y^{(K)}(x)=\hat y^{(0)}+\sum_{k=1}^{K}\eta\, f_k(x),$$
where $f_k$ is a small regression tree and $\\eta$ is the learning rate (shrinkage). For a differentiable
loss $\ell$, the negative gradient (pseudo-residual) at round $k$ for observation $i$ is
$$r_i^{(k)}=-\left.\frac{\partial \ell(y_i,\hat y)}{\partial \hat y}\right|_{\hat y=\hat y^{(k-1)}(x_i)}.$$
The next tree is fitted to these pseudo-residuals (or, in XGBoost, to a second-order Taylor approximation).
With squared error $r_i=y_i-\hat y_i$; with log-loss for class $y_i$ the gradient is $p_i-\mathbb{1}[y_i=\text{class}]$.
"""

EXPLANATIONS["adaboost"] = _e(
    "AdaBoost (Adaptive Boosting)",
    "AdaBoost builds an additive ensemble sequentially. Each new weak learner is trained on the same data but "
    "with updated sample weights: rows misclassified by the current ensemble get larger weights, so the next "
    "learner focuses on them. Weak learners are combined with weights that depend on how accurate they were.",
    "It shows how a sequence of weak learners (slightly better than random) can form a strong margin-based "
    "classifier, and how reweighting turns mistakes into the next learner's training signal.",
    "**Classification (SAMME):**\n1. Start with uniform weights $w_i=1/N$.\n"
    "2. For $t=1,\\dots,T$ fit a weak learner $h_t$ with the current weights.\n"
    "3. Compute its weighted error; give it weight $\\alpha_t$.\n"
    "4. Increase weights of misclassified rows and renormalise.\n"
    "5. Final prediction is the weighted vote of all learners.\n\n"
    "**Regression (AdaBoost.R2 style):** fit a regressor, compute its weighted error, assign an estimator "
    "weight, and raise weights of poorly predicted rows before the next round.",
    r"""
Weighted error of learner $h_t$ and its coefficient (SAMME, $K$ classes):
$$\epsilon_t=\frac{\sum_i w_i\,\mathbb{1}[h_t(x_i)\neq y_i]}{\sum_i w_i},\qquad
\alpha_t=\log\frac{1-\epsilon_t}{\epsilon_t}+\log(K-1).$$
Weight update:
$$w_i\leftarrow w_i\exp\!\big(\alpha_t\,\mathbb{1}[h_t(x_i)\neq y_i]\big),\qquad
w_i\leftarrow\frac{w_i}{\sum_j w_j}.$$
Final prediction:
$$\hat y(x)=\arg\max_k\sum_{t=1}^{T}\alpha_t\,\mathbb{1}[h_t(x)=k].$$
""",
    ["Simple and effective with shallow trees (stumps).", "Naturally adaptive to hard examples.",
     "Few hyperparameters; works well on clean, low-noise classification data."],
    ["Sensitive to noisy data and label errors because misclassified noisy rows keep receiving more weight.",
     "Sequential training is hard to parallelise.", "Can overfit if there are too many rounds or learning rate is large."],
    ["Binary/multiclass classification with clean labels", "Weak learners such as depth-1 decision trees",
     "Educational example of adaptive reweighting"],
    [("n_estimators", "Boosting rounds; too many can fit noise."), ("learning_rate", "Shrinks each learner's contribution; lower needs more rounds."),
     ("base_depth", "Depth of each weak tree (stump = depth 1); deeper learners are stronger but less 'weak'."),
     ("loss (regression)", "Linear, square or exponential loss for AdaBoost.R2.")],
    "Use with shallow trees and reasonably clean labels, especially as a fast baseline.",
    "Avoid on very noisy data or when outliers/errors dominate; gradient boosting with robust losses is often safer.",
    "**AdaBoost vs Gradient Boosting:** AdaBoost reweights observations using an exponential loss view; gradient "
    "boosting fits each tree to the negative gradient of any differentiable loss. **AdaBoost vs bagging:** "
    "sequential reweighting vs independent bootstrap models.",
)

EXPLANATIONS["gradient_boosting"] = _e(
    "Gradient Boosting",
    "Gradient Boosting fits an additive sequence of small decision trees. Each new tree is trained to predict the "
    "negative gradient (pseudo-residual) of the loss with respect to the current prediction, scaled by a learning rate.",
    "It turns boosting into functional gradient descent: any differentiable loss can be optimised, so the same "
    "framework handles classification log-loss and regression losses. Shallow trees add bias slowly while "
    "shrinkage and small trees keep variance in check.",
    "1. Initialise with a constant prediction (e.g. log-odds for classification).\n"
    "2. For each round compute the negative gradient of the loss for every training row.\n"
    "3. Fit a small regression tree to those pseudo-residuals.\n4. Add the tree's predictions to the model with "
    "shrinkage $\\eta$.\n5. Repeat for $K$ rounds; predict by passing the final score through the link function.",
    _GB_MATH,
    ["Often the strongest accuracy on tabular data.", "Flexible loss functions (log-loss, squared, absolute, Huber).",
     "Works with shallow trees, so models remain relatively small."],
    ["Sequential training is slower than bagging.", "Easy to overfit with too many rounds or a high learning rate.",
     "Sensitive to noisy labels and outliers for some losses.", "Not scale-invariant features; no extrapolation."],
    ["Tabular classification and regression", "Problems needing a flexible loss", "Structured features with nonlinear interactions"],
    [("n_estimators", "Number of boosting rounds; more can overfit if learning rate is large."),
     ("learning_rate", "Step size $\\eta$; lower values need more trees and usually generalise better."),
     ("max_depth", "Depth of each small tree (typically 2-4 for boosting)."),
     ("subsample", "Fraction of rows per tree; less than 1 turns it into stochastic gradient boosting."),
     ("loss", "Training objective: log-loss/exponential (classification), squared/absolute/Huber/quantile error (regression)."),
     ("min_samples_leaf", "Minimum rows in a leaf; larger values regularise."),
     ("early_stopping", "Stop when internal validation performance stops improving.")],
    "Use when accuracy on tabular data matters and you can afford sequential training and careful tuning.",
    "Avoid with very noisy labels and no validation strategy, or when extremely fast parallel training is required.",
    "**Gradient Boosting vs AdaBoost:** GB optimises arbitrary differentiable losses via pseudo-residuals; "
    "AdaBoost is the exponential-loss/reweighting special case. **Gradient Boosting vs XGBoost:** XGBoost adds "
    "second-order approximations, explicit leaf regularisation, column subsampling and systems optimisations.",
)

EXPLANATIONS["stochastic_gradient_boosting"] = _e(
    "Stochastic Gradient Boosting",
    "Stochastic Gradient Boosting is gradient boosting in which each tree is fitted on a random subsample of "
    "the training rows (without replacement) instead of all rows at every round.",
    "Subsampling introduces randomness and decorrelates successive trees. It regularises the ensemble, reduces "
    "overfitting, and makes each round faster - the boosting analogue of stochastic gradient descent.",
    "1. Initialise the model with a constant prediction.\n2. At each round draw a random fraction `subsample` of rows.\n"
    "3. Compute pseudo-residuals for those rows and fit a small tree to them.\n4. Add the tree with learning rate $\\eta$.\n5. Repeat.",
    _GB_MATH + r"""
At round $k$ the tree is fitted on $\mathcal{S}_k\subset\{1,\dots,N\}$ with $|\mathcal{S}_k|=\text{subsample}\cdot N$
drawn without replacement. For `subsample=1.0` this reduces exactly to standard gradient boosting.
""",
    ["Better generalisation than deterministic boosting on many datasets.", "Faster per boosting round.",
     "Subsampling plus shrinkage is a strong regularisation combination."],
    ["Adds another hyperparameter to tune.", "Can increase variance if the subsample is too small.",
     "Still sequential, so slower than bagging."],
    ["Noisy tabular data", "Large datasets where each round is expensive", "When gradient boosting overfits"],
    [("subsample", "Row fraction per tree; 0.5-0.8 is common, 1.0 removes stochasticity."),
     ("n_estimators / learning_rate", "Rounds and shrinkage; lower learning rate usually needs more rounds."),
     ("max_depth / min_samples_leaf", "Complexity of each tree."), ("loss", "Same choices as gradient boosting.")],
    "Use stochastic gradient boosting instead of full gradient boosting whenever overfitting is a concern or "
    "training rounds are expensive.",
    "Avoid very small subsample fractions on already tiny datasets; each tree sees too little data.",
    "**Stochastic GB vs GB:** only row subsampling differs. **Stochastic GB vs Random Forest:** boosting still fits "
    "sequentially to errors; RF is parallel bagging plus feature randomness.",
)

EXPLANATIONS["hist_gradient_boosting"] = _e(
    "Histogram-Based Gradient Boosting",
    "Histogram-Based Gradient Boosting (scikit-learn's HistGradientBoosting) bins continuous features into a "
    "small number of histogram buckets, builds trees leaf-wise using gradient statistics, and supports native "
    "missing-value handling and early stopping. It is inspired by LightGBM.",
    "Exact split search over all thresholds is expensive on large datasets. Histogram binning reduces candidate "
    "thresholds to at most a few hundred bins, making training much faster with little loss in accuracy.",
    "1. Bin each feature into at most 255 bins.\n2. Accumulate gradient and Hessian sums per bin per node.\n"
    "3. Choose the split that maximises gain using these sufficient statistics.\n"
    "4. Grow the tree leaf-wise (best-first) up to `max_leaf_nodes`; optionally stop early on a validation split.\n"
    "5. Add the tree to the ensemble with shrinkage and repeat.",
    _GB_MATH + r"""
For a leaf with gradient sum $G=\sum g_i$ and Hessian sum $H=\sum h_i$, the optimal value is roughly
$w^*=-G/(H+\lambda)$, and the split gain for a candidate threshold is
$$\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}
-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma.$$
Binning replaces the search over all thresholds with a search over bin boundaries.
""",
    ["Fast on large datasets due to histogram binning.", "Handles missing values natively.",
     "Supports early stopping with an internal validation split.", "Leaf-wise growth can reach accurate models with fewer leaves."],
    ["Binning can lose fine-grained threshold information.", "Leaf-wise growth can overfit small datasets without depth/leaf limits.",
     "Not suitable for extrapolating far outside the training feature range."],
    ["Medium-to-large tabular datasets", "Data with missing values", "Fast boosting baseline inside scikit-learn"],
    [("max_iter", "Maximum number of boosting trees."), ("learning_rate", "Shrinkage per tree."),
     ("max_leaf_nodes", "Maximum leaves per tree; main complexity control."),
     ("max_depth", "Optional depth limit (None = unlimited)."), ("min_samples_leaf", "Minimum rows per leaf; larger = more regularisation."),
     ("l2_regularization", "L2 penalty on leaf values."), ("early_stopping / patience", "Stop when validation loss stops improving."),
     ("loss", "log-loss (classification) or squared/absolute error (regression).")],
    "Use as a fast, strong default on tabular data, especially when missing values or many rows are present.",
    "Avoid on very small datasets where exact thresholds matter, or when you need a tiny number of very shallow trees.",
    "**HistGB vs Gradient Boosting:** HistGB bins features, grows leaf-wise, handles missing values and is much "
    "faster; classic GB is exact but slower. **HistGB vs LightGBM:** same histogram/leaf-wise family; LightGBM has "
    "many extra engineering features and categorical handling, HistGB is built into scikit-learn.",
)

_XGB_MATH = r"""
XGBoost minimises a regularised objective
$$\mathcal{L}=\sum_i \ell(y_i,\hat y_i)+\sum_k \Omega(f_k),\qquad
\Omega(f)=\gamma T+\tfrac12\lambda\lVert w\rVert_2^2+\alpha\lVert w\rVert_1,$$
using a second-order Taylor expansion at round $k$:
$$\mathcal{L}^{(k)}\approx\sum_i\left[\ell(y_i,\hat y_i^{(k-1)})+g_i f_k(x_i)+\tfrac12 h_i f_k(x_i)^2\right]+\Omega(f_k).$$
For logistic loss $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$. The optimal leaf weight and split gain are
$$w^*=-\frac{G}{H+\lambda},\qquad
\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}
-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma.$$
"""

_EXPLANATIONS_GB = {
    "xgboost": _e(
        "XGBoost (Extreme Gradient Boosting)",
        "XGBoost is a scalable, regularised gradient boosting library. It fits shallow trees sequentially using "
        "second-order (gradient + Hessian) information, explicit leaf-weight penalties and column/row subsampling.",
        "It made gradient boosting both accurate and fast on structured data. Regularising leaf weights and using "
        "Newton steps gives finer control over overfitting than classical gradient boosting.",
        "1. Start with an initial prediction.\n2. At each round compute first and second derivatives for every row.\n"
        "3. Grow a tree by maximising regularised split gain; leaves get weights $w^*=-G/(H+\\lambda)$.\n"
        "4. Shrink the tree by learning rate $\\eta$ and add it.\n5. Repeat for `n_estimators` rounds.",
        _XGB_MATH,
        ["Excellent accuracy on tabular data.", "Built-in L1/L2 leaf regularisation and row/column subsampling.",
         "Efficient histogram tree construction and parallelised split search.", "Works for binary, multiclass and regression."],
        ["Many hyperparameters to tune.", "Sequential rounds limit parallel speed-up across trees.",
         "Less accurate than deep learning on raw images/text/audio.", "Requires the optional `xgboost` package."],
        ["Tabular classification/regression", "Kaggle-style structured problems", "When regularised boosting is needed"],
        [("n_estimators", "Number of boosting rounds."), ("learning_rate", "Shrinkage per tree."),
         ("max_depth", "Tree depth; deeper interactions but higher variance."),
         ("subsample", "Row fraction per tree."), ("colsample_bytree", "Feature fraction per tree."),
         ("min_child_weight", "Minimum Hessian sum in a child (roughly minimum data weight)."),
         ("reg_lambda / reg_alpha", "L2 / L1 penalties on leaf weights."), ("gamma", "Minimum gain required to make a split.")],
        "Use when you need strong tabular accuracy and can tune a handful of regularisation parameters with validation.",
        "Avoid when you cannot install the optional library or when a simple interpretable model is required.",
        "**XGBoost vs classic GB:** XGBoost uses second-order approximations, explicit leaf penalties, column "
        "subsampling and a highly optimised implementation. **XGBoost vs LightGBM:** XGBoost grows depth-wise "
        "(level-wise), LightGBM leaf-wise and is usually faster on large data. **XGBoost vs CatBoost:** CatBoost "
        "specialises in ordered boosting and native categorical features.",
    ),
    "lightgbm": _e(
        "LightGBM",
        "LightGBM is a gradient boosting framework from Microsoft built around histogram binning and leaf-wise "
        "tree growth. It is designed for speed and large datasets and supports feature bundling and categorical features.",
        "Level-wise tree growth can waste splits on leaves that barely reduce loss. Leaf-wise growth splits the "
        "leaf with the best gain, reaching lower loss with fewer leaves but requiring depth/leaf limits to avoid overfitting.",
        "1. Bin features and build histograms of gradients/Hessians.\n2. At each node choose the split with the highest gain.\n"
        "3. Grow trees leaf-wise up to `num_leaves` (and optionally `max_depth`).\n4. Add the tree with shrinkage; optionally subsample rows/columns.\n5. Repeat for `n_estimators` rounds.",
        _XGB_MATH + r"""
LightGBM uses essentially the same Newton leaf weight and gain formulas; its speed comes from histogram
subtraction (computing a parent histogram from children or vice versa) and leaf-wise splitting.
""",
        ["Very fast on large datasets.", "Low memory thanks to histogram binning and optional feature bundling.",
         "Supports native categorical features and missing values.", "Leaf-wise trees can be very accurate with fewer splits."],
        ["Leaf-wise growth overfits small datasets without `num_leaves`/`min_child_samples` limits.",
         "Many parameters interact (num_leaves, min_child_samples, learning_rate, n_estimators).",
         "Requires the optional `lightgbm` package."],
        ["Large tabular datasets", "Fast model iteration", "Data with categorical features"],
        [("n_estimators", "Number of boosting rounds."), ("learning_rate", "Shrinkage per tree."),
         ("num_leaves", "Maximum leaves per tree; main complexity control."), ("max_depth", "Optional depth cap (None = unlimited)."),
         ("subsample", "Row fraction per tree (bagging_fraction; bagging frequency is enabled automatically when < 1)."),
         ("colsample_bytree", "Feature fraction per tree (feature_fraction)."), ("min_child_samples", "Minimum rows per leaf."),
         ("reg_lambda", "L2 regularisation on leaf values.")],
        "Use when training speed and memory on medium/large tabular data matter.",
        "Avoid on tiny datasets with default `num_leaves` (overfitting risk); start with smaller leaves and min_child_samples.",
        "**LightGBM vs XGBoost:** LightGBM grows leaf-wise and is usually faster with large data; XGBoost grows "
        "level-wise by default and is often robust on small data. **LightGBM vs CatBoost:** LightGBM is usually "
        "fastest; CatBoost handles categorical features and small/noisy datasets very well.",
    ),
    "catboost": _e(
        "CatBoost",
        "CatBoost is a gradient boosting library from Yandex known for ordered boosting, symmetric (oblivious) "
        "trees and strong native handling of categorical features. This page uses its numeric-tree mode.",
        "Plain gradient boosting has a subtle target-leakage bias when computing leaf values on the same rows used "
        "to choose splits. CatBoost's ordered boosting addresses this, and its default regularisation makes it "
        "strong with relatively little tuning.",
        "1. Build ordered permutations of the training data.\n2. Compute leaf values for each example using only "
        "earlier examples in the ordering (ordered boosting).\n3. Fit symmetric trees (same split at every level of a tree).\n"
        "4. Add each tree with shrinkage; repeat for the chosen number of iterations.",
        _XGB_MATH + r"""
CatBoost's ordered boosting estimates leaf values from a prefix of a random permutation instead of all rows,
reducing prediction shift. Its default symmetric trees use the same split at each depth, which regularises
strongly and makes inference fast. For numeric inputs with `loss_function=RMSE/Logloss/MultiClass`, the core
objective matches gradient boosting with these structural differences.
""",
        ["Strong out-of-the-box performance with little tuning.", "Excellent with categorical features (in the full library).",
         "Robust to overfitting due to ordered boosting and symmetric trees.", "Handles missing values."],
        ["Training can be slower than LightGBM on large numeric datasets.", "Symmetric trees are less flexible than leaf-wise trees.",
         "Requires the optional `catboost` package; large package size."],
        ["Datasets with categorical features", "Small-to-medium noisy tabular data", "When minimal tuning is desired"],
        [("n_estimators", "Number of boosting iterations."), ("learning_rate", "Shrinkage per tree."),
         ("depth", "Depth of symmetric trees (6 is a common default)."), ("l2_leaf_reg", "L2 regularisation on leaf values."),
         ("random_strength", "Randomness added to split scores; larger values regularise.")],
        "Use when your data contain categorical features or when you want strong defaults without extensive tuning.",
        "Avoid when extremely fast training on huge numeric datasets is the priority (LightGBM is usually faster), "
        "or when the optional library cannot be installed.",
        "**CatBoost vs XGBoost/LightGBM:** CatBoost's edge is categorical handling and ordered boosting; XGBoost "
        "is a balanced generalist; LightGBM prioritises speed and leaf-wise accuracy on large numeric data.",
    ),
}

EXPLANATIONS.update(_EXPLANATIONS_GB)

# ---------------------------------------------------------------------------
# Stacking & Blending
# ---------------------------------------------------------------------------

_STACK_MATH = r"""
Let $z_i$ be the meta-feature vector of observation $i$: for binary classification it may be the predicted
probability of class 1 from each base model, for multiclass all class probabilities, and for regression the
base predictions. The meta-model $g$ is trained on
$$\{(z_i,y_i)\}_{i=1}^{N},\qquad \hat y(x)=g(\hat f_1(x),\dots,\hat f_M(x)).$$
**No leakage:** for each training row $i$, $z_i$ must come from base models that were **not** trained on row $i$.
With $K$-fold cross-validation, row $i$ gets a prediction from the base model fitted on the other $K-1$ folds;
the final base models are then refitted on all training rows to produce test-time meta-features.
"""

EXPLANATIONS["stacking"] = _e(
    "Stacking (Stacked Generalisation)",
    "Stacking trains several base models, collects their **out-of-fold** predictions as new meta-features, and "
    "trains a meta-model to map those predictions to the final target. The meta-model learns how much to trust "
    "each base model and how to combine them.",
    "Simple voting gives every model equal weight. Stacking learns the combination from data and can exploit "
    "different strengths and error patterns of heterogeneous base learners.",
    "1. Split the training data into $K$ folds.\n2. For each fold, train every base model on the other folds and "
    "predict the held-out fold - these are out-of-fold (OOF) predictions.\n3. Assemble OOF predictions into a "
    "meta-feature matrix with one row per training observation (plus optional raw features if `passthrough`).\n"
    "4. Train the meta-model on this matrix.\n5. Refit each base model on all training rows.\n"
    "6. For a new row, get base predictions, build its meta-feature vector, and apply the meta-model.",
    _STACK_MATH,
    ["Can learn unequal weights and interactions between base models.", "Often more accurate than any single base model.",
     "Flexible choice of meta-model (linear, tree, etc.).", "Works for classification and regression."],
    ["More expensive: each base model is trained $K+1$ times.", "Risk of leakage if meta-features are generated in-sample.",
     "Meta-model can overfit if the base models are highly correlated or data are small.", "Harder to interpret than voting."],
    ["Combining heterogeneous strong models", "Competitions and tabular prediction tasks", "When you have enough data for K-fold OOF predictions"],
    [("base_learners", "At least two diverse, reasonably strong models."),
     ("meta_learner", "Often a simple, regularised model (logistic/ridge) to avoid overfitting the meta-level."),
     ("cv", "Number of folds for OOF predictions; more folds use more data per base model but cost more time."),
     ("passthrough", "Append the original features to the meta-features, letting the meta-model learn from raw inputs too.")],
    "Use when you already have several decent models and enough training rows for reliable out-of-fold predictions.",
    "Avoid with tiny datasets (few rows per fold) or when base models are near-duplicates; prefer simple voting/blending.",
    "**Stacking vs voting:** voting uses fixed aggregation on full-data base predictions; stacking learns the "
    "combination from out-of-fold predictions. **Stacking vs blending:** stacking uses K-fold OOF predictions "
    "from all training rows; blending uses a single holdout split and only trains the meta-model on that holdout. "
    "**Stacking vs multi-level stacking:** the latter adds another meta-model layer.",
)

EXPLANATIONS["multi_level_stacking"] = _e(
    "Multi-level Stacking",
    "Multi-level stacking repeats the stacking idea: level-1 base models produce out-of-fold meta-features, "
    "level-2 models are trained on those meta-features (again with out-of-fold predictions), and a final "
    "meta-model combines the last level.",
    "With many heterogeneous models, one linear meta-model may not capture how their predictions should interact. "
    "A second meta-level can learn those interactions hierarchically - though each extra level increases "
    "overfitting risk and cost.",
    "1. Generate OOF meta-features for level-1 models using K-fold CV.\n2. Use those OOF features as the input "
    "for level-2 models, generating their own OOF features with the same folds.\n3. Refit each level-2 model on "
    "all level-1 OOF features.\n4. Train the final meta-model on the level-2 OOF features.\n5. Refit level-1 "
    "models on raw data; at prediction time pass through level 1, level 2 and the final meta-model.",
    _STACK_MATH + r"""
In this implementation every level uses the same CV folds. A level-2 model is never trained on level-1
predictions that were fitted using the level-2 model's validation rows.
""",
    ["Can model more complex relationships between base models.", "Still fully out-of-fold and leakage-safe.",
     "Useful when level-1 models are very diverse."],
    ["Much more expensive to train and tune.", "High risk of overfitting the meta-levels on small datasets.",
     "Diminishing returns: a single well-regularised meta-model often suffices.", "Hard to explain."],
    ["Large datasets with many strong base models", "Advanced stacking experiments", "When a single meta-level underfits"],
    [("base_learners", "Level-1 models."), ("level2_learners", "Second-level models trained on level-1 OOF features."),
     ("meta_learner", "Final combiner trained on level-2 OOF features."), ("cv", "Folds used at both levels."),
     ("passthrough", "Append raw features to the final meta-features.")],
    "Use only after one-level stacking has been validated and you have plenty of training data.",
    "Avoid on small datasets or when interpretability and training budget matter.",
    "**Multi-level vs one-level stacking:** extra meta-levels can capture interactions but add variance. "
    "**Multi-level vs boosting:** boosting adds models to correct residuals of one loss; multi-level stacking "
    "adds a hierarchy of meta-learners over model predictions.",
)

EXPLANATIONS["super_learner"] = _e(
    "Super Learner",
    "The Super Learner (van der Laan, Polley & Hubbard, 2007) is cross-validated stacking: a library of candidate "
    "learners produces out-of-fold predictions, and a meta-learner (often called the 'super learner') is fitted "
    "to those predictions. It is asymptotically at least as good as the best candidate in the library under "
    "standard conditions.",
    "It gives a principled, automatic way to combine a library of models without hand-picking one, using "
    "cross-validation to avoid overfitting the combination.",
    "1. Define a library of candidate models.\n2. Use V-fold cross-validation to obtain out-of-fold predictions "
    "from each candidate.\n3. Fit the meta-learner on the matrix of OOF predictions.\n4. Refit candidates on all "
    "training data for final prediction.\n5. The meta-learner's weights/coefficients show each candidate's contribution.",
    _STACK_MATH + r"""
With a non-negative least-squares or logistic meta-learner, the fitted coefficients are interpreted as the
contribution of each candidate. The theoretical guarantee is asymptotic and assumes a rich library and
cross-validation; finite-sample performance can still be worse than the best single model.
""",
    ["Principled automatic model combination.", "Uses all training data through cross-validation.",
     "Meta-weights reveal which candidates matter."],
    ["Computational cost scales with library size times folds.", "Can overfit the meta-level on small data.",
     "Meta-learner probabilities are only as calibrated as its inputs."],
    ["Model stacking across a library of algorithms", "When you want an automatic ensemble baseline",
     "As a statistically grounded view of stacking"],
    [("base_learners", "Candidate library; diversity matters more than sheer count."),
     ("meta_learner", "Usually logistic/linear regression to keep the combination stable."),
     ("cv", "Number of folds for cross-validated predictions."), ("passthrough", "Include original features in the meta-model.")],
    "Use when you have several candidate models, enough data for CV, and want an automatic combination.",
    "Avoid with very small data, or when a simpler single model is nearly as good and easier to maintain.",
    "**Super Learner vs Stacking:** they are the same cross-validated stacking mechanism; 'Super Learner' "
    "emphasises the theoretical framework and library. **Super Learner vs simple averaging:** it learns "
    "combination weights instead of assuming equal ones.",
)

EXPLANATIONS["blending"] = _e(
    "Blending (Holdout Stacking)",
    "Blending splits the training data into two parts: a **base-training** part used to fit the base models and a "
    "**holdout** part used only to obtain their predictions. A meta-model is trained on those holdout predictions "
    "and the untouched test split is used for the final evaluation.",
    "It captures the key idea of stacking (learning how to combine models) while avoiding K-fold retraining. "
    "That makes it simpler and faster, especially with expensive base models, at the cost of using fewer rows to "
    "fit the base models and the meta-model.",
    "1. Split the training set into base-train and holdout (stratified for classification).\n"
    "2. Fit every base model on base-train only.\n3. Predict on holdout; these predictions become meta-features.\n"
    "4. Fit the meta-model on holdout meta-features and holdout targets.\n"
    "5. Keep base models as fitted (do not refit on holdout).\n"
    "6. For test rows, base models predict, then the meta-model combines those predictions.",
    _STACK_MATH + r"""
If the holdout fraction is $\rho$, base models see $(1-\rho)N$ rows and the meta-model trains on $\rho N$ rows.
No row in the holdout was used to fit any base model, so the meta-features are out-of-sample by construction.
""",
    ["Simpler and faster than K-fold stacking.", "Zero leakage by construction when splits are respected.",
     "Works well when base models are expensive to retrain.", "Easy to explain step by step."],
    ["Base models see less data than in stacking.", "The meta-model trains on a smaller holdout sample, so its estimates are noisier.",
     "Performance depends on the holdout split and size.", "Wastes data compared with K-fold OOF stacking."],
    ["Large datasets or expensive base models", "Rapid stacking prototypes", "When a clean holdout demonstration is valuable"],
    [("base_learners", "Models trained only on the base-training portion."), ("meta_learner", "Model trained on holdout meta-features."),
     ("holdout_size", "Fraction reserved for meta-training; larger gives the meta-model more rows but leaves less for base models."),
     ("passthrough", "Append raw holdout features to the meta-features.")],
    "Use when retraining base models K times is too expensive, or when you want the simplest leakage-safe stacking workflow.",
    "Avoid on small datasets where losing 20-30% of training rows hurts base models, or when every training row is precious.",
    "**Blending vs stacking:** blending uses one holdout split; stacking uses K-fold OOF predictions on all rows. "
    "**Blending vs voting:** blending learns meta-weights from holdout predictions; voting uses fixed weights.",
)

# ---------------------------------------------------------------------------
# Advanced ensembles
# ---------------------------------------------------------------------------

EXPLANATIONS["rf_feature_subsampling"] = _e(
    "Random Forest with Feature Subsampling",
    "This view focuses on the mechanism that separates Random Forest from plain bagging: at every split, a "
    "random subset of `max_features` features is considered. The forest is still an ensemble of bagged trees; "
    "only the feature-subsampling aspect is highlighted and explored.",
    "When one or a few features are very strong, every bagged tree splits on them first and the trees become "
    "highly correlated. Restricting the candidate features at each split forces trees to explore different "
    "predictors, lowering the correlation floor in the variance formula.",
    "1. Draw a bootstrap sample for each tree.\n2. At each node, sample `max_features` features without replacement.\n"
    "3. Pick the best split among only those features.\n4. Repeat at every node and grow all trees; aggregate predictions.",
    _BAG_MATH + r"""
The per-split candidate count $m$ controls the bias-variance trade-off: small $m$ (e.g. $\sqrt d$) means more
diversity and lower $\rho$, but each split considers fewer options and individual trees may underfit. $m=d$
recovers plain bagging.
""",
    ["Decorrelates trees better than bagging alone.", "Lets many weak/moderate features contribute.",
     "OOB score and feature importances remain available."],
    ["Small `max_features` can underfit when only a few features matter.", "Harder to interpret feature effects.",
     "Same memory/inference cost as a random forest."],
    ["Tabular data with many correlated features", "Teaching random feature selection", "Random forest tuning"],
    [("n_estimators", "Number of trees."), ("max_features", "Feature fraction sampled at every split; main knob of this page."),
     ("max_depth / min_samples_leaf", "Tree regularisation."), ("bootstrap / max_samples", "Row resampling settings."),
     ("oob", "Out-of-bag score when bootstrap is on.")],
    "Use this view when tuning or explaining the feature-randomness mechanism of Random Forest.",
    "Avoid very small `max_features` when a single feature dominates and the signal is sparse.",
    "**Feature subsampling vs bagging:** bagging uses all features at each split; RF samples features. "
    "**Feature subsampling vs random subspaces:** subspaces keep one feature subset for the whole tree; RF "
    "resamples features at every split. **RF vs Extra Trees:** Extra Trees also randomises the threshold.",
)

EXPLANATIONS["rotation_forest"] = _e(
    "Rotation Forest",
    "Rotation Forest builds an ensemble of base classifiers/regressors, each trained in a different rotated "
    "feature space. For every member, the features are randomly partitioned into groups, PCA is applied inside "
    "each group (on a bootstrap sample of rows), and the rotated blocks are concatenated. Classification uses "
    "majority voting of members; regression averages their predictions.",
    "PCA rotations spread information across all transformed features, so a single dominant feature no longer "
    "forces every tree to split the same way. This produces accurate yet diverse trees (Rodríguez, Kuncheva & "
    "Alonso, 2006).",
    "1. For each ensemble member, randomly permute the features and split them into $K$ subsets.\n"
    "2. For each subset, draw a bootstrap sample of rows, standardise and fit PCA; keep the rotation.\n"
    "3. Transform the full training data by concatenating the rotated blocks.\n"
    "4. Train a base classifier/regressor in this rotated space.\n"
    "5. Repeat for all members; at prediction time apply each member's own rotation before predicting.",
    _BAG_MATH + r"""
For member $b$ with feature groups $S_{b,1},\dots,S_{b,K}$, let $R_{b,k}$ be the PCA loading matrix fitted
on a bootstrap sample of columns $S_{b,k}$. The rotated sample is
$$\tilde X_b = \big[\,X_{:,S_{b,1}}R_{b,1}\;\big|\;\cdots\;\big|\;X_{:,S_{b,K}}R_{b,K}\,\big].$$
The base model $f_b$ is trained on $(\tilde X_b,y)$. Prediction for a new row uses the same member-specific
rotation. In this educational implementation classification aggregates **hard votes** and regression averages
member outputs; votes are also returned as probability shares.
""",
    ["Rotations decorrelate trees without discarding features.", "Often competitive with random forests.",
     "PCA rotations are transparent to inspect (subsets and explained variance)."],
    ["More preprocessing per member than bagging/RF.", "PCA on very small groups or small samples can be unstable.",
     "Hard-vote probabilities are vote shares, not calibrated probabilities.", "Harder to explain to non-experts."],
    ["High-dimensional correlated features", "Ensembles of decision trees", "Teaching feature rotation / PCA ensembles"],
    [("n_estimators", "Number of rotated members."), ("n_feature_subsets", "Number of PCA blocks per member; more blocks means smaller rotations."),
     ("bootstrap_sample_size", "Rows used to fit each PCA rotation (with replacement)."),
     ("base_learner", "Decision tree by default; linear/naive Bayes models also work."),
     ("max_depth", "Depth limit when the base learner is a tree.")],
    "Use when features are correlated and you want diversity from rotations rather than only sampling.",
    "Avoid if PCA rotations are hard to justify in a regulated/interpretable setting or when the data have very few rows.",
    "**Rotation Forest vs Random Forest:** RF samples features per split; Rotation Forest rotates all features per "
    "member with PCA. **Rotation Forest vs bagging:** bagging keeps the original axes; rotations change the "
    "coordinate system seen by each member. This is an educational implementation, not a bit-for-bit copy of "
    "the original Rotation Forest software.",
)

EXPLANATIONS["balanced_random_forest"] = _e(
    "Balanced Random Forest",
    "Balanced Random Forest is designed for imbalanced classification. Each tree is grown on a class-balanced "
    "bootstrap sample (every class is represented equally by undersampling the majority classes), with random "
    "feature selection as in a random forest.",
    "On an imbalanced dataset a standard forest can predict the majority class almost always and still score high "
    "accuracy. Balancing each tree's training sample forces every tree to learn the minority class.",
    "When `imbalanced-learn` is installed this page uses its `BalancedRandomForestClassifier` (the reference "
    "implementation). Otherwise it uses a clearly-labelled educational fallback: each tree gets the same number "
    "of rows from every class (the size of the smallest class), sampled without replacement, then a feature-"
    "subsampled decision tree is fitted. Predictions average tree probabilities.",
    r"""
If class $c$ has $n_c$ rows and $n_{\min}=\min_c n_c$, a balanced subsample contains $n_{\\min}$ rows from each
class, $K n_{\min}$ rows total. This is equivalent to giving minority rows a higher effective weight in the
bootstrap distribution. Final probability: $\hat p_k(x)=\frac1B\sum_b \hat p_{b,k}(x)$.
""",
    ["Much better minority-class recall than a plain forest on imbalanced data.", "Keeps the variance reduction of bagging.",
     "Feature importances are available."],
    ["Discarding majority rows can lose information.", "When classes are extremely imbalanced, $n_{\\min}$ may be tiny.",
     "The fallback implementation is educational, not identical to imbalanced-learn's exact algorithm.",
     "Probabilities may need recalibration after balancing."],
    ["Imbalanced binary/multiclass classification", "Fraud/rare-event detection", "When recall on minority classes matters"],
    [("n_estimators", "Number of balanced trees."), ("max_depth", "Tree depth cap (None = unlimited)."),
     ("max_features", "Features per split (sqrt is the usual default)."), ("min_samples_leaf", "Minimum rows per leaf.")],
    "Use when classes are imbalanced and you care about minority-class detection, not only accuracy.",
    "Avoid when the imbalance is mild or the majority class overlaps heavily with the minority; resampling alone "
    "cannot create signal. Always evaluate with recall/F1/PR-AUC, not accuracy alone.",
    "**Balanced RF vs plain RF:** per-tree class-balanced sampling. **Balanced RF vs EasyEnsemble:** balanced RF "
    "averages trees, EasyEnsemble averages AdaBoost models trained on balanced bags. **Balanced RF vs RUSBoost:** "
    "bagging-style averaging vs sequential boosting with undersampling.",
)

EXPLANATIONS["easy_ensemble"] = _e(
    "EasyEnsemble",
    "EasyEnsemble is an ensemble for imbalanced classification. It draws several class-balanced subsets "
    "(undersampling the majority classes) and trains one AdaBoost classifier on each subset. The final score "
    "averages predicted probabilities/decisions across all bags.",
    "A single undersampled dataset loses most majority rows and is noisy. EasyEnsemble keeps multiple different "
    "balanced views, and each AdaBoost member can still learn complex decision boundaries without being "
    "swamped by the majority class.",
    "When `imbalanced-learn` is installed its `EasyEnsembleClassifier` is used. The educational fallback does "
    "the same in transparent steps: for each of `n_estimators` bags draw an equal number of rows from every "
    "class (the smallest class size), fit an AdaBoost classifier with shallow trees, and average predicted "
    "probabilities at prediction time.",
    r"""
For bag $b$, let $S_b$ contain $n_{\\min}$ rows from each class. Train $h_b$ (AdaBoost) on $S_b$. With $B$ bags,
$$\hat p_k(x)=\frac1B\sum_{b=1}^{B}\hat p_{b,k}(x),\qquad \hat y(x)=\arg\max_k \hat p_k(x).$$
Each AdaBoost itself is a weighted vote of shallow trees, so the full model is a hierarchy: trees → AdaBoost → bags.
""",
    ["Good minority-class performance without discarding majority data permanently.", "Bags are independent and can be trained in parallel.",
     "Less sensitive to the exact choice of one random undersample than a single RUS model."],
    ["Many AdaBoost models to train and store.", "Each bag sees only $n_{\\min}$ rows per class, so rare-class estimates are noisy.",
     "Averaged probabilities are not automatically calibrated.", "Fallback differs in implementation details from imbalanced-learn."],
    ["Imbalanced tabular classification", "Rare-event detection", "When random undersampling plus boosting is appropriate"],
    [("n_estimators", "Number of balanced bags (each is an AdaBoost model)."),
     ("adaboost_estimators", "Number of weak trees inside each AdaBoost bag."),
     ("base_depth", "Depth of each weak tree inside AdaBoost (1 = stumps).")],
    "Use when the minority class is rare and a plain model predicts mostly the majority class.",
    "Avoid if the minority class has only a handful of rows (each bag will be tiny) or if training many AdaBoost "
    "bags is too expensive.",
    "**EasyEnsemble vs Balanced RF:** both use balanced samples, but EasyEnsemble members are AdaBoost models "
    "and Balanced RF members are trees. **EasyEnsemble vs RUSBoost:** EasyEnsemble averages independent balanced "
    "bags; RUSBoost sequentially reweights examples inside the boosting loop.",
)

EXPLANATIONS["rusboost"] = _e(
    "RUSBoost",
    "RUSBoost combines Random UnderSampling with AdaBoost-style boosting for imbalanced classification. At each "
    "boosting round a class-balanced subset is drawn by undersampling the majority classes, a weak learner is "
    "trained on it, and sample weights are updated across the full training set.",
    "Undersampling is simple but throws away most majority rows. Boosting lets the ensemble revisit examples "
    "that are still hard, while random undersampling keeps each round balanced and fast.",
    "When `imbalanced-learn` is installed its `RUSBoostClassifier` is used. The educational fallback: start "
    "with uniform weights over all training rows; at each round draw an equal number of rows per class (random "
    "undersampling of the majority), fit a shallow tree using the current weights of the sampled rows, compute "
    "the weighted error on the **full** training set, assign a learner weight, and increase weights of "
    "misclassified rows (SAMME update). Predict with a weighted average of weak-learner probabilities.",
    r"""
For round $t$, draw balanced subset $S_t$. With weighted error $\epsilon_t$ on the full training set:
$$\alpha_t=\eta\left(\log\frac{1-\epsilon_t}{\epsilon_t}+\log(K-1)\right),\qquad
w_i\leftarrow w_i\exp(\alpha_t\mathbb{1}[h_t(x_i)\neq y_i]),$$
followed by normalisation. The factor $\log(K-1)$ is zero for binary problems. Final probabilities combine
learners with weights $\alpha_t$; predictions take the argmax.
""",
    ["Handles class imbalance while retaining boosting's focus on hard examples.", "Faster per round than training on the full majority data.",
     "Uses all training rows for weight updates even though each tree sees a balanced subset."],
    ["Random undersampling can add variance, especially with very few minority rows.",
     "Sequential training; many hyperparameters interact with imbalance.",
     "Fallback uses its own transparent implementation and may differ numerically from imbalanced-learn."],
    ["Imbalanced binary/multiclass problems", "Medium-sized datasets where boosting is affordable",
     "Alternative to EasyEnsemble / Balanced RF"],
    [("n_estimators", "Boosting rounds."), ("learning_rate", "Shrinkage of each weak learner's weight."),
     ("base_depth", "Depth of each weak tree (2-3 is common).")],
    "Use when classes are imbalanced and you want boosting-style sequential correction with balanced rounds.",
    "Avoid when the minority class has too few rows for stable balanced samples, or when data are extremely noisy "
    "(boosting can amplify label noise).",
    "**RUSBoost vs AdaBoost:** AdaBoost keeps all rows but weights them; RUSBoost undersamples majority rows each "
    "round. **RUSBoost vs EasyEnsemble:** sequential reweighting vs independent balanced bags. **RUSBoost vs "
    "Balanced RF:** boosting with undersampling vs bagging with balanced samples.",
)

EXPLANATIONS["snapshot_ensemble"] = _e(
    "Snapshot Ensemble",
    "A Snapshot Ensemble trains a single neural network along a cyclic cosine learning-rate schedule and saves "
    "one copy of the weights at the end of each cycle. The saved snapshots are used as an ensemble, averaging "
    "their predictions or probabilities.",
    "Training many independent neural networks is expensive. Cycling the learning rate lets one training run "
    "visit several distinct local minima; each snapshot at the bottom of a cycle is a useful model, and "
    "combining them gives ensemble benefits at a fraction of the cost.",
    "1. Choose a maximum learning rate $\\eta_{\\max}$ and minimum $\\eta_{\\min}$.\n"
    "2. For each cycle, run $T$ epochs with a cosine schedule from $\\eta_{\\max}$ down to $\\eta_{\\min}$.\n"
    "3. At the end of the cycle, copy the model weights (a snapshot).\n"
    "4. Restart the cycle at $\\eta_{\\max}$ and continue training from the same weights.\n"
    "5. Average predictions/probabilities of all snapshots.",
    r"""
At epoch $t$ inside a cycle of length $T$:
$$\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})\left(1+\cos\frac{\pi t}{T}\right).$$
Snapshots $\theta_1,\dots,\theta_C$ collected at cycle ends give
$$\hat p(y\mid x)=\frac1C\sum_{c=1}^{C} p_{\theta_c}(y\mid x).$$
In this educational version a scikit-learn MLP is trained for one epoch per `fit` call with the learning rate
set explicitly; the optimiser state continues across epochs, and the network weights are deep-copied at each
cycle end.
""",
    ["Ensemble diversity from a single training run.", "Cosine annealing helps the optimiser explore and settle.",
     "Snapshots are cheaper than training independent networks."],
    ["Snapshot performance depends strongly on cycle length and learning-rate range.", "Neural networks need scaled features and careful tuning.",
     "The educational scikit-learn implementation does not have all the optimiser features of a deep-learning framework.",
     "Small datasets may not benefit from many snapshots."],
    ["Neural network classification/regression", "Teaching cyclic learning rates and ensembles",
     "When training multiple independent networks is too costly"],
    [("n_cycles", "Number of snapshots; more cycles = more members but each cycle is shorter."),
     ("epochs_per_cycle", "Epochs per cosine cycle; too short underfits, too long costs time."),
     ("eta_max / eta_min", "Upper/lower learning rate of the cosine schedule."),
     ("hidden_layer_sizes", "Neural network architecture."), ("alpha", "L2 weight decay (regularisation)."),
     ("batch_size", "Mini-batch size.")],
    "Use when training a neural network and you want ensemble gains without training several independent models.",
    "Avoid with very small datasets or when learning rate/cycle tuning is not feasible; the ensemble cannot "
    "compensate for a network that does not train.",
    "**Snapshot vs Deep Ensembles:** one network trajectory vs several independently initialised networks. "
    "Snapshots are cheaper and more correlated; deep ensembles are more diverse and robust but cost proportionally more.",
)

EXPLANATIONS["deep_ensemble"] = _e(
    "Deep Ensemble",
    "A Deep Ensemble trains several neural networks with different random initialisations (and here different "
    "bootstrap samples of the training data) and averages their predictions. For classification the predicted "
    "probabilities are averaged; for regression the predicted values are averaged.",
    "Neural networks are sensitive to initialisation and data noise. Independent members often converge to "
    "different functions that make different errors, so averaging reduces variance and provides a simple "
    "uncertainty signal (disagreement among members).",
    "1. Choose the number of members $M$, architecture and training epochs.\n2. For each member draw a different "
    "random seed and optionally a bootstrap sample of the training rows.\n3. Train each MLP independently.\n"
    "4. Predict by averaging member probabilities (classification) or outputs (regression).\n"
    "5. Inspect the spread of member predictions as an uncertainty estimate.",
    r"""
$$\hat p(y\mid x)=\frac1M\sum_{m=1}^{M} p_{\theta_m}(y\mid x),\qquad
\text{uncertainty}(x)=\operatorname{Std}_m\big[p_{\theta_m}(y\mid x)\big].$$
Each member minimises its own cross-entropy (classification) or squared error (regression) from a different
initialisation; averaging is the ensemble prediction. This educational version uses scikit-learn MLPs and
does not include adversarial training or proper scoring rules from the original deep-ensemble paper.
""",
    ["Often more accurate and better calibrated than one neural network.", "Member disagreement gives a practical uncertainty measure.",
     "Members are independent and easy to parallelise."],
    ["Training and inference cost grow linearly with the number of members.", "Need to scale features and tune the network.",
     "Bootstrap + small data can under-train members.", "Not an exact reimplementation of the original paper."],
    ["Neural network classification/regression", "Uncertainty estimation", "Robust prediction when single networks are unstable"],
    [("n_members", "Number of independently trained networks."), ("epochs", "Training epochs per member."),
     ("hidden_layer_sizes", "Architecture of each MLP."), ("learning_rate / alpha", "Optimiser step size and L2 regularisation."),
     ("bootstrap", "Train each member on a bootstrap sample to increase diversity."), ("batch_size", "Mini-batch size.")],
    "Use when a neural network is appropriate and you can afford several members or want a simple uncertainty estimate.",
    "Avoid when training cost is tight, when data are tabular and tree ensembles already perform well, or when "
    "you need a single compact model.",
    "**Deep Ensemble vs Snapshot Ensemble:** independent networks vs snapshots along one cyclic training run. "
    "**Deep Ensemble vs bagging trees:** same variance-reduction principle, different base learner and "
    "diversity mechanism.",
)


def explanation_for(key: str) -> dict:
    """Return the explanation dictionary for a technique key."""
    if key not in EXPLANATIONS:
        raise KeyError(f"No explanation registered for '{key}'.")
    return EXPLANATIONS[key]


def explanation_markdown(key: str, include_comparison: bool = True) -> str:
    """Render a complete Markdown explanation for one technique."""
    e = explanation_for(key)
    lines = [
        f"### {e['title']}",
        "**What is it?** " + e["what"],
        "",
        "**Why do we need it?** " + e["why"],
        "",
        "**How it works — step by step**",
        "",
        e["how"],
        "",
        "**Mathematical intuition**",
        "",
        e["math"],
        "",
        "**Advantages**",
        "",
        *[f"- {a}" for a in e["advantages"]],
        "",
        "**Disadvantages / limitations**",
        "",
        *[f"- {d}" for d in e["disadvantages"]],
        "",
        "**Common use cases**",
        "",
        "- " + " · ".join(e["use_cases"]),
        "",
        "**Important hyperparameters**",
        "",
        *[f"- **{name}** — {effect}" for name, effect in e["hyperparameters"]],
        "",
        f"**When to use:** {e['when_use']}",
        "",
        f"**When to avoid:** {e['when_avoid']}",
    ]
    if include_comparison and e.get("comparison"):
        lines += ["", "**Related techniques**", "", e["comparison"]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Concept glossary and comparison tables
# ---------------------------------------------------------------------------

CONCEPTS: dict[str, str] = {
    "Ensemble learning": (
        "Ensemble learning combines several models (called base learners or weak learners) into one prediction. "
        "The combined model is usually more accurate, more stable or better calibrated than any single member. "
        "The main families are **voting/averaging** (fixed combination), **bagging** (independent models on random "
        "samples), **boosting** (sequential models correcting errors) and **stacking/blending** (a meta-model "
        "learns how to combine base predictions)."
    ),
    "Weak learner and strong learner": (
        "A **weak learner** is a simple model that is only slightly better than random guessing (for example a "
        "decision stump). A **strong learner** is a model with low error, such as a deep tree or a well-tuned "
        "boosting ensemble. Boosting builds a strong learner by adding many weak learners. In bagging the base "
        "learners can already be strong (deep trees); the ensemble reduces their variance."
    ),
    "Bootstrap sampling": (
        "A bootstrap sample of size $N$ is drawn from the training set **with replacement**: each draw is "
        "independent and can repeat. On average a bootstrap sample contains $1-(1-1/N)^N \\approx 63.2\\%$ of the "
        "distinct original rows; the missing rows are called **out-of-bag (OOB)** rows for that model."
    ),
    "Bootstrap aggregating (Bagging)": (
        "Train $B$ copies of a base model, each on its own bootstrap sample, and average their predictions "
        "(regression) or vote (classification). The variance of the average is $\\rho\\sigma^2+(1-\\rho)\\sigma^2/B$: "
        "more models reduce the second term; uncorrelated models (small $\\rho$) reduce the first."
    ),
    "Random feature selection": (
        "Instead of letting every model see every feature at every split, a random subset of features is "
        "considered. This makes models less correlated. Random Forest samples features **at each split**; Random "
        "Subspaces samples one feature subset per model; Random Patches samples both rows and features."
    ),
    "Majority voting": (
        "Each classifier votes for one class; the class with the most votes wins. It is the classification "
        "aggregation rule for bagging and hard voting, and ignores probability confidence."
    ),
    "Weighted voting": (
        "Each model's vote or probability vector is multiplied by a weight before summing. Larger weights give "
        "more influence. Weights may be user-defined (weighted voting page) or learned from out-of-fold data (stacking)."
    ),
    "Sequential learning": (
        "Models are trained one after another, and each new model depends on the current ensemble's performance. "
        "Boosting is sequential. It can reduce bias strongly but is harder to parallelise than bagging."
    ),
    "Adaptive boosting (AdaBoost)": (
        "An adaptive sequential ensemble: after each weak learner, misclassified training rows get larger weights "
        "so the next learner focuses on them. Learners are combined by weights derived from their weighted error."
    ),
    "Gradient boosting": (
        "Functional gradient descent in model space: each new tree is fitted to the negative gradient "
        "(pseudo-residual) of the loss at the current prediction, scaled by a learning rate. It generalises "
        "AdaBoost to arbitrary differentiable losses."
    ),
    "Stacking and meta-learning": (
        "Base models' out-of-fold predictions become input features for a meta-model. The meta-model learns how "
        "to combine base predictions. Cross-validation is essential so the meta-model never sees in-sample "
        "predictions from base models."
    ),
    "Blending": (
        "A simpler stacking variant: base models are trained on one part of the training data and their "
        "predictions on a held-out part are used as meta-features to train the meta-model. Faster than K-fold "
        "stacking but uses less data for base training and meta training."
    ),
    "Bias-variance trade-off": (
        "Expected squared error decomposes as bias$^2$ + variance + irreducible noise. High-bias models "
        "underfit (too simple); high-variance models overfit (unstable across samples). Bagging and averaging "
        "mainly reduce variance; boosting mainly reduces bias; regularisation and more data reduce variance."
    ),
}


COMPARISONS: dict[str, str] = {
    "Bagging vs Boosting": """
| Aspect | Bagging | Boosting |
|---|---|---|
| Training | Parallel, independent models | Sequential, each depends on previous ensemble |
| Data per model | Bootstrap/subsample | Reweighted full data, or subsamples of it |
| Main effect | Reduces **variance** | Reduces **bias** (then controls variance with shrinkage) |
| Base learners | Usually low-bias, high-variance (deep trees) | Weak learners (shallow trees) |
| Overfitting risk | Low; more models rarely hurt | Higher; too many rounds or noisy labels can overfit |
| Example | Bagging, Random Forest, Extra Trees | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost |
""",
    "Random Forest vs Extra Trees": """
| Aspect | Random Forest | Extra Trees |
|---|---|---|
| Split threshold | Best threshold among candidate features | Random threshold per candidate feature |
| Bias | Lower (more precise splits) | Slightly higher per tree |
| Variance / diversity | Lower than bagging, higher than Extra Trees | Usually more decorrelated |
| Bootstrap | Default on | Often off (configurable here) |
| Speed | Slower split search | Faster |
| When | Precise boundaries matter | Noisy/high-dimensional data, speed matters |
""",
    "AdaBoost vs Gradient Boosting": """
| Aspect | AdaBoost | Gradient Boosting |
|---|---|---|
| View | Exponential-loss / reweighting | Functional gradient descent on any differentiable loss |
| Data weights | Explicitly reweighted each round | Pseudo-residuals fitted by next tree (optionally subsampled) |
| Losses | Classification SAMME; regression R2 losses | log-loss, squared/absolute/Huber error, ... |
| Noise sensitivity | High (misclassified noisy rows get more weight) | Moderate; robust losses help |
| Shrinkage | Learning rate on learner votes | Learning rate on every tree output |
""",
    "Gradient Boosting vs XGBoost": """
| Aspect | scikit-learn Gradient Boosting | XGBoost |
|---|---|---|
| Approximation | First-order pseudo-residuals | Second-order (gradient + Hessian) |
| Regularisation | Shallow trees, shrinkage, subsampling | Explicit L1/L2 leaf penalties, gamma, min_child_weight, row/column subsampling |
| Systems | Exact split search; slower | Histogram tree method, optimised implementation |
| Missing values | Not native | Native |
| Tuning surface | Small | Larger |
""",
    "XGBoost vs LightGBM vs CatBoost": """
| Aspect | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Tree growth | Depth-wise by default | Leaf-wise | Symmetric (oblivious) |
| Speed on large numeric data | Fast | Usually fastest | Slower |
| Overfitting on small data | Moderate | Leaf-wise can overfit without limits | Strong regularisation, often robust |
| Categorical features | Limited native support | Good (in full library) | Best native support |
| Signature idea | Regularised second-order boosting | Histogram + leaf-wise growth | Ordered boosting + symmetric trees |
""",
    "Voting vs Stacking vs Blending": """
| Aspect | Voting / Averaging | Stacking | Blending |
|---|---|---|---|
| Combination | Fixed: vote or average (optionally weighted) | Meta-model trained on out-of-fold predictions | Meta-model trained on holdout predictions |
| Data use | All training rows for every base model | All rows via K-fold OOF; base models refit on all rows | Base models trained on part of train, meta-model on holdout |
| Extra training cost | None | High: base models trained K+1 times | Medium: one base fit + one meta fit |
| Leakage risk | None | High if in-sample predictions are used (avoided here) | None if holdout is respected |
| Typical accuracy | Good baseline | Often best | Slightly below stacking, still strong |
| Interpretability | High | Medium | Medium |
""",
    "Single model vs Ensemble": """
| Aspect | Single model | Ensemble |
|---|---|---|
| Variance | Higher for unstable learners | Reduced by averaging many models |
| Bias | Depends on model complexity | Reduced by boosting; similar for bagging |
| Compute / memory | Lowest | Higher; training and inference cost scale with ensemble size |
| Interpretability | Usually higher | Lower, though diagnostics (importance, member scores) help |
| When it wins | Tiny data, tight latency, simple linear truth | Noisy data, heterogeneous models, need for robustness |
| Caution | One unlucky model can be much worse | An ensemble of identical bad models is still bad |
""",
    "Hard vs Soft vs Weighted Voting": """
| Rule | Input used | Aggregation | Keeps confidence? |
|---|---|---|---|
| Hard / Max voting | Class labels | Count votes, take plurality | No |
| Soft voting | Class probabilities | Mean probability per class | Yes |
| Weighted voting | Probabilities × weights | Weighted mean probability | Yes, plus unequal trust |
| Averaging (regression) | Numeric predictions | Arithmetic mean | n/a |
| Weighted averaging | Numeric predictions × weights | Weighted mean | n/a |
""",
}


def concepts_markdown(keys=None) -> str:
    keys = list(keys) if keys is not None else list(CONCEPTS)
    return "\n\n".join(f"**{k}.** {CONCEPTS[k]}" for k in keys if k in CONCEPTS)


def comparisons_markdown() -> str:
    return "\n\n".join(f"### {title}\n{body.strip()}" for title, body in COMPARISONS.items())
