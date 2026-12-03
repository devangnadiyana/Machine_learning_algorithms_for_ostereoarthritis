# Comparison of classification algorithms for predicting knee osteoarthritis progression
# MSc Computer Science dissertation, Newcastle University, 2026. Devang Nadiyana.
#
# The analysis as run for the dissertation. Each "# %%" line starts a cell, so VS Code can run
# the file one cell at a time (Run Cell, or Shift+Enter), or run it all with
# `python OA_Dissertation_codes.py`. The IMI APPROACH data is not included: see data/README.md.


# %%
import pandas as pd, numpy as np, time, warnings
warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     cross_validate, cross_val_predict)
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV
import matplotlib.pyplot as plt

import sklearn
print("scikit-learn", sklearn.__version__)

import os

#folder with the data files (see data/README.md), set OA_DATA_DIR to read them from somewhere else
BASE = os.environ.get("OA_DATA_DIR", "data")
SEED = 42#seed is fixed so results are reproducible


# %%
def read_subset(name):#this method simply reads the attributes (those 5 files c, b, x, m, q)
    return pd.read_pickle(f"{BASE}/processed/{name}.pkl.bz2")

def get_samples(names):#all the attribute data gets joined here, we do a normal join so that biomarkers' 2 missing elements
    #should not cost losing two patients' data, as every dataset has 297 patients but biomarkers has 295
    subsets = [read_subset(n) for n in names]
    return subsets[0].join(subsets[1:])

prog = pd.read_csv(f"{BASE}/progression.csv.bz2").set_index("ID")#progression is the id

def load(sources):
    x = get_samples(sources)
    x.index = [int(str(s)[-3:]) for s in x.index]      # taking out the last 3 digits as they are the main patient id for merging, idea is simple
    #I am making the numbers (obviously they are int as seen in the tables) string cutting the last three digits making them back to integer, for loop is helping this to go through one by one

    common = x.index.intersection(prog.index)          # intersection is necessary here because progression is the result table
    #if a patient misses result it can't be taken in for supervised training models, so intersection helps keep only those
    #whose outcome is available in prog,


    #This is to guarantee that the returned attribute features of the patient (those 5 tables) and patient outcomes
    #that is progression are matched properly and returned, loc does that by matching the patient id from the attribute feature
    #tables to patient id in the progression table, so the right patient id is intersected(joined) with the right attribute feature of the patient
    return x.loc[common], prog.loc[common, "P"], prog.loc[common, "S"]


#this method simply returns the three different data types from the table, this has been
#discussed in methodology again just like rest of the steps. Assert is used intentionally to make sure 396 features are equal
#to the sum of all the three data types we separated before, and if something is wrong, say a column is missed
def column_types(x):
    nominal = x.columns[x.dtypes == "category"]
    ordinal = x.columns[x.dtypes == "Int64"]
    numeric = x.columns[(x.dtypes == "float64") | (x.dtypes == "int64")]
    assert len(nominal) + len(ordinal) + len(numeric) == x.shape[1], "column missed"
    return nominal, ordinal, numeric


# %%
import os
# this code has no relevance to the main pipeline, it is done only to demonstrate that one of the attributes had
#huge missing values avg both mean and median, so I didn't include it, as it would affect the model with a lot of missing values, leading to lots of imputations
#this is to back my methodology point in 3.1,

files = sorted(f for f in os.listdir(f"{BASE}/processed") if f.endswith(".pkl.bz2"))#as all attributes have the same file type
print (files)

#missingness score
print(f"{'source':18s} {'patients':>8s} {'attrs':>6s} {'mean miss':>10s} {'median miss':>12s}")
print("-" * 60)
for f in files:
    name = f.replace(".pkl.bz2", "")
    d = read_subset(name)
    m = d.isna().mean() * 100
    print(f"{name:18s} {d.shape[0]:8d} {d.shape[1]:6d} "
          f"{m.mean():9.1f}% {m.median():11.1f}%")


# %%
#VISUALISATION

x_all, yP_all, yS_all = load(["clinical", "biomarkers", "xray", "mri", "questionnaires"])#these are the five attribute sources
nom, ordn, num = column_types(x_all)
print(f"patients: {x_all.shape[0]}   features: {x_all.shape[1]}")#basic data checks to print patient and feature quantity
print(f"nominal {len(nom)}   ordinal {len(ordn)}   numeric {len(num)}")#data type counts
print(f"\npain progressors:       {int(yP_all.sum())} / {len(yP_all)}  ({100*yP_all.mean():.1f}%)")#pain prog count
print(f"structural progressors: {int(yS_all.sum())} / {len(yS_all)}  ({100*yS_all.mean():.1f}%)")#structure prog count
print(f"\nmajority-class accuracy — pain {100*(1-yP_all.mean()):.1f}%, structural {100*(1-yS_all.mean()):.1f}%")#just for methodology, to state if the model blindly takes the stance


# %%
#methodology = 'm'
#MAIN EXP

#This function takes the role of returning columntransformer, which simply means allows different preprocessing steps on different columns, different combinations (not all 223 patients together) from below need this transformation, combinations I will write in the next cell.

def make_preprocessor(x):

    #column_types is the function I described earlier to separate the data types, it is in the cell where progression file is read along with some more preparation, just the column names come back
    nominal, ordinal, numeric = column_types(x)

# This returns the columntransformer with the preprocessing commands
#PN standing for process numeric, same logic can be applied for other two
# The first two are simple both have minmax scaler to make it simple for algorithms like logistic regression where different numbers may confuse, minmaxscaler will put everything between 0-1
#I have described this in methodology properly
#median imputation for numeric and most frequent ordinal, again the reason is described in methodology, if I write all here it would become
#unnecessarily big

    return ColumnTransformer([
        ("PN",  Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())]), numeric),
        ("PCO", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("scale", MinMaxScaler())]), ordinal),

#Now this is worth writing here, most frequent is again the imputation strategy here, as median in such case won't provide any information, reason for onehotencoding is again explained in the methodology(m)
# but in a nutshell for data like nominal where say sex is male and female, this male and female has no ranking or relevance to each other so creating a separate column and using binary to denote is easy.
# drop binary is again useful because if there are only two categories like male and female, its easy to retain only one column and still have the full picture
# handle_unknown is ignore so that again taking for example it comes across some different category except male and female, it can treat it as unknown ie 0 over there rather than literally crashing
# The reason for sparse output false is only for the sake of simplicity, sparse does provide an informative matrix, but, in whatever research I have done, I have not found anything claiming that those
# sophisticated matrix provide any better results as compared to the numerical array, so array is better for simplicity

        ("PCN", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                                   sparse_output=False))]), nominal),
    ])

    # explanation and result numbers found in 'm', this is used later, below in algorithms, two options are provided median and knn, the one with the higher f1 is chosen by the code
    #median won all the time in pain it had a higher f1 and for structure the f1 scores for both were the same so the code chose median by itself
#k value was 5, it simply means 5 similar patients, similar to the patient with the missing value, takes the avg of that particular attribute and imputes for the missing val

IMPUTERS = [SimpleImputer(strategy="median"), KNNImputer(n_neighbors=5)]


#This is the dictionary 'algorithms', talked about briefly in 'm', maps the algo name to a pair: model object and grid of settings
# Analogy of what happened till now = variables are separated according to their data type, each got its preprocessing now;

    #Four classification algo compared


#In logistic first its name followed by pair, I make it have iterations up to 2000 times, but if it converges before that it may stop, seed is defined 42 in the first cell where imports are done
#keeping a fixed seed makes sure that f1 scores are identical every time, balanced class weight will help penalise the minority that is give importance to patients,
#imputers is selected on the basis of the best pipeline, I'll explain later in this cell how this happens. c value helps tune logistic reg regularisation strength
#since it's 1/c in the formula, 0.1 is the strongest whereas 10 is the weakest
#in inner cv c= 0.1,1,10 are each tested together with median and knn imputation and f1 is used to choose the best setup

#Random forest uses multiple trees and combines the predictions, it has some similar setting like balanced is explained above
#maxdepth limits decision path to how many levels, 3 and none are taken here, because 3 sounds ideal for a dataset like this while none has the possibility to overfit in regards to small data
#min sample leaf is the minimum number of patients per leaf (group) per decision tree/pattern

#gradient boosting builds trees one after another, each correcting mistakes of the previous one, learning rate controls how strongly each new tree changes the model
#0.05 is a small correction and 0.1 is big, rest are explained in regards to the data above

#MLP is a neural network classifier, hidden layer sizes test one hidden layer with 50 or 100 neurons, giving a small and a large network to compare
#this is an okayish number for this particular dataset, alpha tests 0.01 as the stronger regularisation and 0.001 as the weaker one


ALGORITHMS = {

  "LogisticRegression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
      {"preprocess__PN__impute": IMPUTERS, "classifier__C": [0.1, 1, 10]}),
  "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=SEED),
      {"preprocess__PN__impute": IMPUTERS, "classifier__max_depth": [3, None], "classifier__min_samples_leaf": [1, 5]}),
  "GradientBoosting": (GradientBoostingClassifier(random_state=SEED),
      {"preprocess__PN__impute": IMPUTERS, "classifier__max_depth": [2, 3], "classifier__learning_rate": [0.05, 0.1]}),
  "MLP": (MLPClassifier(max_iter=2000, random_state=SEED),
      {"preprocess__PN__impute": IMPUTERS, "classifier__hidden_layer_sizes": [(50,), (100,)], "classifier__alpha": [1e-3, 1e-2]}),
}

#we have a nested cv, inner loop has 9 stratified splits, stratified so it's not like most of the progressors are just thrown in one group, stratified helps balance out
#inner will choose the imputer and model hyperparameters
#shuffle mixes patients before splitting, outer loop has seed 43 so outer is different from inner, nothing complicated


INNER = StratifiedKFold(9, shuffle=True, random_state=SEED)
OUTER = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)

#evaluation metrics
SCORING = ["precision", "recall", "f1", "roc_auc", "average_precision", "balanced_accuracy", "matthews_corrcoef"]


# Below two methods need an explanation in a combined format because they connect everything
# Firstly halvinggridsearch just tries different options, and then removes the weak ones as it keeps going and tests the better ones, it is useful here because
#this experiment tests several imputer, hyperparameter combinations across four algorithms, with data source combinations, so removing the weaker ones and giving more computing to better performing ones will help this experiment

#evaluate here is controlling the outer loop here, which is 5 fold and calls make_search inside it in each fold
#make search then does its own 9 fold cv(cross validation) where it builds all the preprocessing, classifier chooses best imputer and hyperparameter using f1(why discussed in 'm')
#then the chosen setup is tested on unseen outer patients, after 5 folds mean and std dev of all 7 metrics are returned.
#visualisation is first the outer loop divides the full dataset in 5 groups keeps one group with it for testing and the rest groups go in the inner cv handled by the make_search function gets the 9 folds, all the steps explained above happen, gives the best setup/ model configuration that score is given and tested on the testing set kept by outer loop
#then in the second round a different group is held out for testing, like this every group is used as the test one
#and the metrics on this test data in outer loops are then averaged

def make_search(x, algorithm):
    classifier, grid = ALGORITHMS[algorithm]
    pipe = Pipeline([("preprocess", make_preprocessor(x)), ("classifier", classifier)])
    return HalvingGridSearchCV(pipe, grid, cv=INNER, scoring="f1", random_state=SEED, n_jobs=-1)


def evaluate(x, y, algorithm):
    cv = cross_validate(make_search(x, algorithm), x, y, cv=OUTER, scoring=SCORING)
    out = {}
    for m in SCORING:
        folds = cv["test_" + m]
        out[m] = folds.mean()
        out[m + "_sd"] = folds.std()
    return out


# %%
#MAIN EXP

#The main experiment runs here for the pipeline defined above
#combos is where the combinations of data sources are defined

COMBOS = [
    ["clinical", "biomarkers", "xray"],
    ["clinical", "questionnaires", "xray"],
    ["clinical", "biomarkers", "mri"],
    ["clinical", "biomarkers", "questionnaires"],
    ["clinical", "xray"],
    ["clinical", "biomarkers", "xray", "mri", "questionnaires"],
]

#Now, starting from the for loop, load was defined in the cell below the import cell. it brings patient attributes (x), yP(pain),yS(structure)
#so the story till now is load a combination, get the x, yP, yS then the four algorithms are run one by one, they are evaluated separately for pain and structure
#evaluate then runs the nested cv which was explained in the previous cell and returns mean and std dev of metrics
#each result is added to rows below with datasources, number of features, algorithms and outcome
#overall 6 combos 4 algo 2 outcomes so 48 evaluations total
#rows is converted into the result dataframe for later comparison and analysis
rows = []
for combo in COMBOS:
    x, yP, yS = load(combo)
    label = " + ".join(combo)# just turns combos with + signs for keeping the output sophisticated like clinical, xray turns clinical+xray
    for algorithm in ALGORITHMS:
        t0 = time.time()
        for outcome, yy in [("pain", yP), ("structural", yS)]:
            m = evaluate(x, yy, algorithm)
            rows.append({"sources": label, "combo": combo, "n_features": x.shape[1],
                         "algorithm": algorithm, "outcome": outcome, **m})
        print(f"  {label:52s} {algorithm:19s} ({time.time()-t0:.0f}s)")#prints the output seen with the plus sign

results = pd.DataFrame(rows)


# %%
#this for loop is only printing the f1 scores for all
for outcome in ["pain", "structural"]:
    print(f"\n=== {outcome.upper()} — F1 by source and algorithm ===")
    print(results[results.outcome == outcome].pivot_table(index="sources", columns="algorithm", values="f1").round(3))


# %%
#This for loop with "pain" and "structure" separately finds the best result using the highest f1 mean from the main experiment
#it's for visualisation, for each outcome sub keeps its rows, idxmax finds the row number with the highest f1 and loc retrieves that complete row
#best stores the winning data sources and algorithm for cell to later reuse them
#make search from the algorithm cell is fitted again on that winner and bestparams shows the selected imputer
#and hyperparameter

#p/s result->highest f1->save winner

BEST = {}
for outcome in ["pain", "structural"]:
    sub = results[results.outcome == outcome]
    row = sub.loc[sub.f1.idxmax()]
    BEST[outcome] = {"sources": row["combo"], "label": row["sources"], "algorithm": row["algorithm"]}
    print(f"{outcome:12s} -> {row['algorithm']} on {row['sources']}")
    for m in SCORING: print(f"      {m:20s} {row[m]:.3f}")
    x, yP, yS = load(row["combo"]); yy = yP if outcome == "pain" else yS
    s = make_search(x, row["algorithm"]); s.fit(x, yy)
    print(f"      chosen imputer      {s.best_params_['preprocess__PN__impute']}\n")


# %%
#FEATURE SELECTION

#This is where the feature selection happens and it tests whether feature selection helps the winning pain and structure
#classifier takes the classifier the algos(current algo) as its in the bracket small 'algorithm' but obviously will ignore
#hyperparameter grid as the winning model is only being tested, RFECV is explained in methodology simply removes the weak features and uses its own stratified 5 fold cv with f1
#to decide how many features to keep, then gradient boosting ranks the features, everything else is explained inside, but note in the next line seed has a different value


def selection_pipeline(x, algorithm):
    classifier, _ = ALGORITHMS[algorithm]
    step = 10 if x.shape[1] > 120 else 5
    selector = RFECV(GradientBoostingClassifier(random_state=SEED),
                     cv=StratifiedKFold(5, shuffle=True, random_state=SEED + 2),
                     scoring="f1", step=step, min_features_to_select=5, n_jobs=1)
    return Pipeline([("preprocess", make_preprocessor(x)), ("select", selector), ("classifier", classifier)])

#this has no feature selection while selection pipeline adds rfecv their f1 and recall can be compared using outer 5 fold cv

def plain_pipeline(x, algorithm):
    classifier, _ = ALGORITHMS[algorithm]
    return Pipeline([("preprocess", make_preprocessor(x)), ("classifier", classifier)])
#return_estimator is true so it keeps each fitted fold model, so n_features_ can show how many features were selected in each fold
#simple analogy is p/s winner with rfecv and without selection

for outcome in ["pain", "structural"]:
    cfg = BEST[outcome]
    x, yP, yS = load(cfg["sources"])
    yy = yP if outcome == "pain" else yS
    base = cross_validate(plain_pipeline(x, cfg["algorithm"]), x, yy, cv=OUTER, scoring=SCORING, n_jobs=1)
    sel  = cross_validate(selection_pipeline(x, cfg["algorithm"]), x, yy, cv=OUTER, scoring=SCORING, n_jobs=1, return_estimator=True)
    kept = [e.named_steps["select"].n_features_ for e in sel["estimator"]]
    print(f"{outcome:12s} without selection  F1 {base['test_f1'].mean():.3f}   recall {base['test_recall'].mean():.3f}")
    print(f"{outcome:12s} with selection     F1 {sel['test_f1'].mean():.3f}   recall {sel['test_recall'].mean():.3f}")
    print(f"{outcome:12s} kept {min(kept)}-{max(kept)} of {x.shape[1]} attributes (median {int(np.median(kept))})\n")


# %%
#MISSINGNESS THRESHOLD

#again explained in methodology simply just tests whether removing features with large amounts of missingness changes the performance or not
#isna mean calculates how much data is missing per feature 1.0 is no filtering, 0.25 removes features with more than 25% missing data, 0.15 does the same for 15%
#variables as taken from before yp pain ys structure evaluate runs the full nested cv again, output compares the number of remaining features and f1 of each threshold

def load_filtered(sources, threshold):
    x, yP, yS = load(sources)
    x = x.loc[:, x.isna().mean() <= threshold]
    return x, yP, yS

for outcome in ["pain", "structural"]:
    cfg = BEST[outcome]
    for thr in [1.0, 0.25, 0.15]:
        x, yP, yS = load_filtered(cfg["sources"], thr); yy = yP if outcome == "pain" else yS
        m = evaluate(x, yy, cfg["algorithm"])
        lbl = "none" if thr == 1.0 else f"{thr:.0%}"
        print(f"  {outcome:12s} threshold {lbl:5s}  {x.shape[1]:4d} features   F1 {m['f1']:.3f}")


# %%
#FINAL MODEL+FEATURE IMPORTANCE CELL

#this is where the winning pain and structure model is fit on all the data so it can be interpreted
#note only fitted not tested because obviously testing on the same data exactly would be extremely overwhelming in terms of results, and accuracy won't be trustworthy
#cfg takes the correct winner from best, yp for pain and ys for structure
#make search runs the search and best estimator gives the final fitted preprocessing plus classifier pipeline using selected settings, fitted stores the fitted model
#data and settings for pain and structural so shap and later analysis can reuse them named_steps accesses parts of the pipeline such as preprocess or classifier,while
#get feature names out gets the feature names after preprocessing
#tree models use feature importance logistic reg uses coef and absolute coef values are used here to rank strength regardless of direction
#top 15 features are printed and plotted


FITTED = {}
for outcome in ["pain", "structural"]:
    cfg = BEST[outcome]; x, yP, yS = load(cfg["sources"]); yy = yP if outcome == "pain" else yS
    search = make_search(x, cfg["algorithm"]); search.fit(x, yy)
    best_pipe = search.best_estimator_
    FITTED[outcome] = {"search": search, "pipe": best_pipe, "x": x, "y": yy, **cfg}
    names = best_pipe.named_steps["preprocess"].get_feature_names_out()
    model = best_pipe.named_steps["classifier"]
    print(f"\n=== {outcome.upper()}: {cfg['algorithm']} on {cfg['label']} ===")
    print("best parameters:", search.best_params_)
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=names); kind = "impurity importance"
    else:
        imp = pd.Series(np.abs(model.coef_[0]), index=names); kind = "absolute coefficient"
    imp = imp.sort_values(ascending=False); FITTED[outcome]["importance"] = imp
    print(f"\ntop 15 features ({kind}):"); print(imp.head(15).round(4))
    plt.figure(figsize=(7, 5.5)); imp.head(15).sort_values().plot(kind="barh", color="#3182bd")
    plt.xlabel(kind); plt.title(f"Top features — {outcome} progression")
    plt.tight_layout(); plt.savefig(f"fig_importance_{outcome}.png", dpi=150); plt.show()


# %%
#MEDIAN VS KNN FOR METHODOLOGY

#cv results contain the parameter combinations tested by halvinggridsearch and their inner cv scores, each tested imputer is labelled median/knn
#iter represents the stages of successive halving the code looks at the last stage reached by each imputer, mean_test_score is the mean inner cv f1 and the best val for median and knn is printed
#note these are inner search f1 scores, not the performance scores

for outcome in ["pain", "structural"]:
    search = FITTED[outcome]["search"]
    r = pd.DataFrame(search.cv_results_).copy()

    r["imputer"] = r["param_preprocess__PN__impute"].apply(
        lambda x: "Median" if isinstance(x, SimpleImputer) else "KNN"
    )

    print(f"\n{outcome.upper()}")

    for imp in ["Median", "KNN"]:
        x = r[r["imputer"] == imp]

        #using the last halving stage reached by imputer
        last_iter = x["iter"].max()
        score = x.loc[x["iter"] == last_iter, "mean_test_score"].max()

        print(f"{imp}: {score:.4f}")


# %%
#CONFIDENCE INTERVAL

#estimates uncertainty around f1 separately for the winning pain and structural models, cross val score first produces the five outer fold f1 scores
#resample randomly samples those fold scores with replacement 2000 times and calculates the mean each time, (bootstrap sampling)
#2.5 and 97.5 percentile of those means form an approximate 95% confidence interval this bootstrap uses five cv fold scores rather than individual patients

from sklearn.utils import resample
for outcome in ["pain", "structural"]:
    f = FITTED[outcome]
    folds = cross_val_score(make_search(f["x"], f["algorithm"]), f["x"], f["y"], cv=OUTER, scoring="f1")
    boot = [resample(folds, random_state=i).mean() for i in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{outcome:12s} folds {np.round(folds,3)}  mean {folds.mean():.3f}   95% CI [{lo:.3f}, {hi:.3f}]")


# %%
#STABILITY

#just checks whether the pain and structural results change when patients are divided into different outer cv folds
#five different seeds create five different but reproducible stratified 5-fold splits, for every split the complete make_search function
#is evaluated and its mean f1 is stored in sc
#final mean std dev and range show how sensitive performance is to the particular random patient split

# analogy same model does five diff patient splits then five f1 results takes mean , std dev ,range
print("stability across five random splits:\n")
for outcome in ["pain", "structural"]:
    f = FITTED[outcome]; sc = []
    for s in [0, 1, 42, 123, 2024]:
        sc.append(cross_val_score(make_search(f["x"], f["algorithm"]), f["x"], f["y"],
                  cv=StratifiedKFold(5, shuffle=True, random_state=s), scoring="f1").mean())
    print(f"  {outcome:12s} mean {np.mean(sc):.3f}   sd {np.std(sc):.3f}   range [{min(sc):.3f}, {max(sc):.3f}]")


# %%
#SHAP

#shap is done here, to explain how individual features have influenced predictions from tree based model
#loop checks pain first and structure next, named step classifier gets the classifier fitted for that outcome
#it applies treeshap only to a tree model, so the pain random forest is explained with shap and logistic reg is skipped which was for structure, but its coefficients are used instead
#transform converts the patient data into the exact processed form received by the classifier and xt keeps the transformed feature names
#tree explainer calculates shap value for every patient and feature positive val push the prediction towards progression
#negative push away, if/elif handles the different shap output shapes and keeps the progressor class val
#then comes the summary plot to show the strongest features and their direction of effect, mean abs shap ranks overall feature importance and prints the top 10


import shap
for outcome in ["pain", "structural"]:
    f = FITTED[outcome]
    model = f["pipe"].named_steps["classifier"]
    if not hasattr(model, "feature_importances_"):
        print(f"{outcome}: {f['algorithm']} is not tree-based — SHAP skipped, coefficients reported instead")
        continue
    names = f["pipe"].named_steps["preprocess"].get_feature_names_out()
    xt = pd.DataFrame(f["pipe"].named_steps["preprocess"].transform(f["x"]), columns=names, index=f["x"].index)
    sv = shap.TreeExplainer(model).shap_values(xt)
    if isinstance(sv, list): sv = sv[1]
    elif sv.ndim == 3: sv = sv[:, :, 1]

    shap.summary_plot(sv, xt, max_display=15, show=False)
    plt.title(f"SHAP — {outcome} progression"); plt.tight_layout()
    plt.savefig(f"fig_shap_{outcome}.png", dpi=150); plt.show()
    top = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    print(f"\ntop 10 by SHAP — {outcome}:"); print(top.head(10).round(4))


# %%
#PDP

#This cell investigates the heart rate which came out to be surprising in the structure model, during the full visualisation
#it states heart rate was seen as contributing in the structural progression so the pdp is done here to evaluate
#structural patients are first separated into progressors and non y=1&0 and dropna is for removing the missing heart rate values
#welch test explained in methodology compares the avg heart rate between the two groups, equal_var=False is so that equal variance is not assumed here
#pvalue shows evidence for a difference between the two groups' means but does not prove causation, pdp then shows how the structural model's prediction changes
#as heart rate changes while avg over the other features


from sklearn.inspection import PartialDependenceDisplay
from scipy import stats

f     = FITTED["structural"]
pre   = f["pipe"].named_steps["preprocess"]
names = list(pre.get_feature_names_out())
xt    = pd.DataFrame(pre.transform(f["x"]), columns=names, index=f["x"].index)

a = f["x"].loc[f["y"] == 1, "BP_HR_mean"].dropna()
b = f["x"].loc[f["y"] == 0, "BP_HR_mean"].dropna()
t, p = stats.ttest_ind(a, b, equal_var=False)
print(f"heart rate — progressors {a.mean():.2f} (n={len(a)}), "
      f"non-progressors {b.mean():.2f} (n={len(b)}), p = {p:.3f}")

PartialDependenceDisplay.from_estimator(
    f["pipe"].named_steps["classifier"], xt,
    [names.index("PN__BP_HR_mean")])
plt.tight_layout()
plt.savefig("fig_pdp_heart_rate.png", dpi=150, bbox_inches="tight")
plt.show()
