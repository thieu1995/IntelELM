
<p align="center">
<img style="max-width:100%;" src="https://thieu1995.github.io/post/2023-08/intelelm.png" alt="IntelELM"/>
</p>

---

[![GitHub release](https://img.shields.io/github/v/release/thieu1995/IntelELM.svg)](https://github.com/thieu1995/intelelm/releases)
[![Wheel](https://img.shields.io/pypi/wheel/intelelm.svg)](https://pypi.org/project/intelelm/)
[![PyPI version](https://badge.fury.io/py/intelelm.svg)](https://badge.fury.io/py/intelelm)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/intelelm.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/intelelm.svg)
[![Downloads](https://static.pepy.tech/badge/intelelm)](https://pepy.tech/projects/intelelm)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/intelelm/actions/workflows/publish-package.yml/badge.svg)](https://github.com/thieu1995/intelelm/actions/workflows/publish-package.yml)
[![Documentation Status](https://app.readthedocs.org/projects/intelelm/badge/?version=latest)](https://intelelm.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8249045.svg)](https://doi.org/10.5281/zenodo.8249045)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)


**IntelELM** is an open-source Python library providing a framework for training Extreme Learning Machines (ELM) using 
Metaheuristic Algorithms. It is compatible with Scikit-Learn, enabling easy integration into existing machine learning
pipelines such as hyperparameter tuning, feature selection,...


---

## 🚀 Features

* **Free software:** GNU General Public License (GPL) V3 license
* **Provided Estimator**: `ElmRegressor`, `ElmClassifier`, `MhaElmRegressor`, `MhaElmClassifier`, `AutomatedMhaElmTuner`, `AutomatedMhaElmComparator`
* **Deep ELM:** `DeepElmRegressor` and `DeepElmClassifier` learn hidden representations with stacked ELM autoencoders. [Model guide](./docs/source/pages/variants.rst)
* **Kernel ELM:** `KernelElmRegressor` and `KernelElmClassifier` use a kernel to model nonlinear relationships without sampling hidden weights. [Model guide](./docs/source/pages/variants.rst#kernel-elm)
* **A-ENR-ELM:** `EnrElmRegressor` learns a deterministic feature map from the eigendecomposition of a neural network kernel. [Model guide](./docs/source/pages/variants.rst#effective-non-random-elm)
* **Total Optimization-based ELM Regression**: > 200 Models 
* **Total Optimization-based ELM Classification**: > 200 Models
* **Supported datasets**: 54 (47 classifications and 7 regressions)
* **Supported performance metrics**: >= 67 (47 regressions and 20 classifications)
* **Supported objective functions (as fitness functions or loss functions)**: >= 67 (47 regressions and 20 classifications)
* **Documentation:** https://intelelm.readthedocs.io/
* **Python versions:** 3.8 and later
* **Dependencies:** numpy, scipy, scikit-learn, pandas, Mealpy 3.1+, permetrics


## 📄 Citation Request

If you want to understand how Metaheuristic is applied to Extreme Learning Machine, you need to read the paper 
titled "A new workload prediction model using extreme learning machine and enhanced tug of war optimization". 
The paper can be accessed at the following [this link](https://doi.org/10.1016/j.procs.2020.03.063)


Please include these citations if you plan to use this library:

```bibtex
@article{van2025intelelm,
  title={IntelELM: A python framework for intelligent metaheuristic-based extreme learning machine},
  author={Van Thieu, Nguyen and Houssein, Essam H and Oliva, Diego and Hung, Nguyen Duy},
  journal={Neurocomputing},
  volume={618},
  pages={129062},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.neucom.2024.129062}
}

@article{nguyen2020new,
  title={A new workload prediction model using extreme learning machine and enhanced tug of war optimization},
  author={Nguyen, Thieu and Hoang, Bao and Nguyen, Giang and Nguyen, Binh Minh},
  journal={Procedia Computer Science},
  volume={170},
  pages={362--369},
  year={2020},
  publisher={Elsevier},
  doi={10.1016/j.procs.2020.03.063}
}

@article{van2023mealpy,
  title={MEALPY: An open-source library for latest meta-heuristic algorithms in Python},
  author={Van Thieu, Nguyen and Mirjalili, Seyedali},
  journal={Journal of Systems Architecture},
  year={2023},
  publisher={Elsevier},
  doi={10.1016/j.sysarc.2023.102871}
}
```

## 📦 Installation

Install the latest version from PyPI:

```bash
$ pip install intelelm
```

Check installed version:

```bash
$ python
>>> import intelelm
>>> intelelm.__version__
```

## 📚 Documentation & Tutorials

- **Documentation:** [https://intelelm.readthedocs.io/en/latest/](https://intelelm.readthedocs.io/en/latest/)
- **Tutorials:**
  - [Handwritten Digits Classification](./tutorials/example_hand_written_digits.ipynb)
  - [California Housing Price Regression](./tutorials/example_california_housing.ipynb)
  - [Hazelnut Variety Classification](./tutorials/example_multiclass_classification.ipynb)


## 🧪 Example Usage

Train a classifier on the built-in Iris dataset. Fit feature scaling on the training split and reuse it for test data.

```python
from intelelm import ElmClassifier, MhaElmClassifier, get_dataset
from sklearn.preprocessing import StandardScaler

data = get_dataset("Iris")
X_train, X_test, y_train, y_test = data.split_train_test(
    test_size=0.2, stratify=data.y.ravel(), random_state=100, inplace=False,
)
y_train, y_test = y_train.ravel(), y_test.ravel()
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

classifier = ElmClassifier(layer_sizes=(16,), act_name="tanh", seed=42)
classifier.fit(X_train, y_train)
print(classifier.scores(X_test, y_test, ["AS", "F1S", "BSL"]))

mha = MhaElmClassifier(
    layer_sizes=(16,), obj_name="BSL", optim="BaseGA",
    optim_params={"epoch": 5, "pop_size": 20}, lb=-10, ub=10, seed=42,
)
mha.fit(X_train, y_train)
print(mha.predict(X_test[:3]))
print(mha.predict_proba(X_test[:3]))
```

[Regression examples and the reproducibility guide](./docs/source/pages/quick_start.rst) cover model seeds, search seeds and cross-validation.

---

## ❓ FAQ

### 1. How to list supported objective metrics?

Where do I find the supported metrics like above ["AS", "PS", "RS"]. What is that?
You can find it here: https://github.com/thieu1995/permetrics or use this

```python
from intelelm import MhaElmClassifier, MhaElmRegressor

print(MhaElmRegressor.SUPPORTED_REG_OBJECTIVES)
print(MhaElmClassifier.SUPPORTED_CLS_OBJECTIVES)
```

### 2. How do I keep rare classes in both splits?

Use a stratified split when each class has enough examples. Pass the original labels when training and evaluating a classifier.

```python
from intelelm import get_dataset

data = get_dataset("Zoo")
data.split_train_test(test_size=0.2, stratify=data.y.ravel(), random_state=42)
```

### 3. Why don't MHA-based ELM models improve results?

When testing several algorithms based on Extreme Learning Machines (ELM), they all produce the same results. 
   Even during the training process, the global best solution remains unchanged.

+ This issue was identified in version <= v1.0.2 when the default values for the lower bound (lb) and upper bound 
  (ub) were set in the narrow range of (-1, 1). This limited range proved to be too small, causing all algorithms to 
  converge to local optima. Fortunately, this problem has been addressed in versions > v1.0.3, where the default 
  range has been extended to (-10., 10.). You also can define your own lb and ub ranges depend on your problem.
+ In traditional neural network like MLP, they weights (weights + biases) are typically initialized within the range 
  of (-1., 1.). However, during training using gradient-based methods, these values are updated, and there are no 
  strict bounds on them.
+ Meanwhile, in metaheuristic optimization, it's necessary to set boundaries for decision variables (weights) each 
  time a new search agent is formed. Therefore, if you define a narrow range, your optimizer may converge more 
  quickly, but it's more likely to get stuck in local optima (which explains why the global best value remains 
  unchanged during training). Moreover, in some cases, there might not even be a global optimum within that narrow 
  range. Conversely, if you set a wider range, the optimization process may be slower, and the global best value may 
  change more gradually. In such cases, you might need to increase the number of epochs, perhaps up to 1000, for the 
  optimizer to explore the solution space thoroughly.

```python
from intelelm import MhaElmClassifier

opt_paras = {"name": "GA", "epoch": 30, "pop_size": 30}
model = MhaElmClassifier(layer_sizes=(10, ), act_name="elu", obj_name="KLDL", 
                         optim="BaseGA", optim_params=opt_paras, verbose=True, seed=42,
                         lb=-10., ub=10., mode='single', n_workers=None, termination=None)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

## 🔗 Useful Links

- 📦 [Source Code](https://github.com/thieu1995/intelelm)
- 📖 [Documentation](https://intelelm.readthedocs.io/)
- ⬇️ [PyPI Releases](https://pypi.org/project/intelelm/)
- ❗ [Report Issues](https://github.com/thieu1995/intelelm/issues)
- 📝 [Changelog](./ChangeLog.md)
- 💬 [Chat Group](https://t.me/+fRVCJGuGJg1mNDg1)


## 🤝 Related Projects

- [MEALPY](https://github.com/thieu1995/mealpy)
- [Metaheuristics](https://github.com/thieu1995/metaheuristics)
- [Opfunu](https://github.com/thieu1995/opfunu)
- [Enoppy](https://github.com/thieu1995/enoppy)
- [Permetrics](https://github.com/thieu1995/permetrics)
- [MetaCluster](https://github.com/thieu1995/MetaCluster)
- [Pfevaluator](https://github.com/thieu1995/pfevaluator)
- [AIIR Team](https://github.com/aiir-team)


---

Developed by: [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=IntelELM_QUESTIONS) @ 2023
